"""
Unified Resumable Experiment Runner (`python -m benchmarks.run_suite --config ...`).

Supports all pre-registered experiments:
  - `E1`       : Primary Multi-Domain Matrix (datasets x folds x budgets x methods x models)
  - `E2`       : Broad 27-dataset `imbalanced-learn` Suite (for Friedman/Nemenyi CD diagrams)
  - `E3`       : Model-Free Coreset Intrinsic Quality (Flip Rate, Coverage, MMD, Loss Error)
  - `E4`, `E8` : Dual-Mode Cost (Offline `.nawa` vs CSV/ZIP/NPY + `float32` vs `float16` + Online Break-Even)
  - `E5`       : Hyperparameter Optimization Proxy (20 configs: Kendall tau & Post-Retrain Regret)
  - `E6`       : Scalability Profiling across sample size `n`, dimension `d`, and OpenMP threads
  - `E7`       : Optional Held-Out Siena Scalp EEG Domain
  - `ablation` : Phase 2 Single-Factor Ablation & Sensitivity (locked to `dev_val` splits)

Every completed row is flushed immediately to CSV and keyed by `run_key`, so interrupted
multi-night runs on a GPU workstation resume cleanly without repeating finished work.
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

import numpy as np
import pandas as pd
from scipy.stats import kendalltau

import nawacoreset as nc
from benchmarks.baselines import run_selection_method
from benchmarks.datasets import (
    ROOT_DIR,
    DatasetFold,
    iter_dataset_folds,
    iter_imblearn_benchmark_datasets,
)
from benchmarks.metrics import (
    benchmark_nawa_archive_io,
    compute_classification_metrics,
    measure_raw_storage_baselines,
)
from benchmarks.models import fit_and_predict
from nawacoreset.diagnostics import evaluate_coreset_quality


def _parse_scalar(val: str) -> Any:
    v = val.strip()
    if v in ("null", "None", "~", ""):
        return None
    if v.lower() == "true":
        return True
    if v.lower() == "false":
        return False
    if v.startswith("[") and v.endswith("]"):
        inner = v[1:-1].strip()
        if not inner:
            return []
        return [_parse_scalar(tok) for tok in inner.split(",")]
    try:
        if "." in v or "e" in v.lower():
            return float(v)
        return int(v)
    except ValueError:
        return v.strip("'\"")


def load_yaml_config(path: Path) -> Dict[str, Any]:
    """Load YAML config via PyYAML if installed, or minimal built-in parser."""
    text = path.read_text(encoding="utf-8")
    try:
        import yaml  # type: ignore

        return dict(yaml.safe_load(text))
    except ImportError:
        pass

    # Lightweight indentation-aware fallback for simple 2-level YAML configs
    cfg: Dict[str, Any] = {}
    cur_section: Optional[str] = None
    for raw_line in text.splitlines():
        line = raw_line.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip(" "))
        stripped = line.strip()
        if indent == 0:
            if ":" in stripped:
                k, rest = stripped.split(":", 1)
                k = k.strip()
                rest = rest.strip()
                if rest == "":
                    cur_section = k
                    cfg[k] = {}
                else:
                    cur_section = None
                    cfg[k] = _parse_scalar(rest)
        elif cur_section is not None:
            if stripped.startswith("- "):
                if not isinstance(cfg[cur_section], list):
                    cfg[cur_section] = []
                cfg[cur_section].append(_parse_scalar(stripped[2:]))
            elif ":" in stripped:
                sk, srest = stripped.split(":", 1)
                cfg[cur_section][sk.strip()] = _parse_scalar(srest)
    return cfg


class CsvCheckpointer:
    """Append-only CSV writer with automatic resume via `run_key`."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.completed: Set[str] = set()
        self.fieldnames: Optional[List[str]] = None
        if self.path.is_file() and self.path.stat().st_size > 0:
            df_existing = pd.read_csv(self.path)
            self.fieldnames = list(df_existing.columns)
            if "run_key" in df_existing.columns:
                self.completed = set(df_existing["run_key"].astype(str).tolist())

    def is_done(self, key: str) -> bool:
        return key in self.completed

    def append(self, row: Dict[str, Any]) -> None:
        write_header = False
        if self.fieldnames is None:
            self.fieldnames = list(row.keys())
            write_header = True
        with self.path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=self.fieldnames, extrasaction="ignore")
            if write_header:
                writer.writeheader()
            writer.writerow(row)
        if "run_key" in row:
            self.completed.add(str(row["run_key"]))


def _evaluate_fold_matrix(
    ckpt: CsvCheckpointer,
    *,
    experiment_tag: str,
    fold: DatasetFold,
    budgets: List[float],
    methods: List[str],
    models: List[str],
    v21_params: Dict[str, Any],
    use_gpu: bool,
    smoke: bool,
    seed_base: int,
    variant_label: str = "default",
) -> None:
    """Run methods x budgets x models on a single `DatasetFold` with caching of Full baselines."""
    full_methods = [m for m in methods if m in ("full", "full_balanced")]
    sub_methods = [m for m in methods if m not in ("full", "full_balanced")]

    # Cache Full / Full-Balanced model results per model so we record them at budget=1.0
    # AND compute honest online break-even training counts for compressed methods!
    full_train_times: Dict[str, float] = {}

    for fm in full_methods:
        need_any = any(
            not ckpt.is_done(
                f"{experiment_tag}|{fold.dataset_name}|f{fold.fold_idx}|{fm}|1.000|{mdl}|{variant_label}"
            )
            for mdl in models
        )
        if not need_any:
            continue

        X_sel, y_sel, w_sel, info = run_selection_method(
            fm, fold.X_train, fold.y_train, 1.0, seed=seed_base + fold.fold_idx, nawa_v21_params=v21_params
        )
        for mdl in models:
            rkey = f"{experiment_tag}|{fold.dataset_name}|f{fold.fold_idx}|{fm}|1.000|{mdl}|{variant_label}"
            if ckpt.is_done(rkey):
                continue
            fit_res = fit_and_predict(
                mdl,
                X_sel,
                y_sel,
                fold.X_eval,
                sample_weight=w_sel,
                use_gpu=use_gpu,
                smoke=smoke,
                seed=seed_base,
            )
            if fit_res["skipped"]:
                metrics = {
                    k: float("nan")
                    for k in (
                        "macro_f1",
                        "pr_auc_target",
                        "balanced_accuracy",
                        "accuracy",
                        "mcc",
                        "g_mean",
                        "target_precision",
                        "target_recall",
                        "target_f1",
                        "worst_class_recall",
                    )
                }
            else:
                metrics = compute_classification_metrics(
                    fold.y_eval,
                    fit_res["y_pred"],
                    scores=fit_res["scores"],
                    score_classes=fit_res["classes"],
                    target_class=fold.target_class,
                )
                if fm == "full":
                    full_train_times[mdl] = fit_res["train_time_sec"]

            ckpt.append({
                "run_key": rkey,
                "experiment": experiment_tag,
                "dataset": fold.dataset_name,
                "split_kind": fold.eval_split_kind,
                "fold": fold.fold_idx,
                "method": fm,
                "variant": variant_label,
                "budget": 1.0,
                "model": mdl,
                "n_train_orig": len(fold.X_train),
                "n_coreset": info["n_coreset"],
                "compress_time_sec": info["compress_time_sec"],
                "train_time_sec": fit_res["train_time_sec"],
                "online_total_sec": info["compress_time_sec"] + fit_res["train_time_sec"],
                "breakeven_trains": 1.0,
                "skipped": bool(fit_res["skipped"]),
                **metrics,
            })

    # Evaluate budget-dependent methods
    for budget in budgets:
        b_str = f"{budget:.3f}"
        for sm in sub_methods:
            need_any = any(
                not ckpt.is_done(
                    f"{experiment_tag}|{fold.dataset_name}|f{fold.fold_idx}|{sm}|{b_str}|{mdl}|{variant_label}"
                )
                for mdl in models
            )
            if not need_any:
                continue

            X_sel, y_sel, w_sel, info = run_selection_method(
                sm,
                fold.X_train,
                fold.y_train,
                budget,
                seed=seed_base + fold.fold_idx * 31,
                nawa_v21_params=v21_params,
            )

            for mdl in models:
                rkey = f"{experiment_tag}|{fold.dataset_name}|f{fold.fold_idx}|{sm}|{b_str}|{mdl}|{variant_label}"
                if ckpt.is_done(rkey):
                    continue
                fit_res = fit_and_predict(
                    mdl,
                    X_sel,
                    y_sel,
                    fold.X_eval,
                    sample_weight=w_sel,
                    use_gpu=use_gpu,
                    smoke=smoke,
                    seed=seed_base,
                )
                if fit_res["skipped"]:
                    metrics = {
                        k: float("nan")
                        for k in (
                            "macro_f1",
                            "pr_auc_target",
                            "balanced_accuracy",
                            "accuracy",
                            "mcc",
                            "g_mean",
                            "target_precision",
                            "target_recall",
                            "target_f1",
                            "worst_class_recall",
                        )
                    }
                else:
                    metrics = compute_classification_metrics(
                        fold.y_eval,
                        fit_res["y_pred"],
                        scores=fit_res["scores"],
                        score_classes=fit_res["classes"],
                        target_class=fold.target_class,
                    )

                t_comp = float(info["compress_time_sec"])
                t_tr = float(fit_res["train_time_sec"])
                t_full = full_train_times.get(mdl, float("nan"))
                if np.isfinite(t_full) and (t_full - t_tr) > 1e-6:
                    breakeven = max(1.0, t_comp / (t_full - t_tr))
                else:
                    breakeven = float("inf") if np.isfinite(t_full) else float("nan")

                ckpt.append({
                    "run_key": rkey,
                    "experiment": experiment_tag,
                    "dataset": fold.dataset_name,
                    "split_kind": fold.eval_split_kind,
                    "fold": fold.fold_idx,
                    "method": sm,
                    "variant": variant_label,
                    "budget": float(budget),
                    "model": mdl,
                    "n_train_orig": len(fold.X_train),
                    "n_coreset": info["n_coreset"],
                    "compress_time_sec": t_comp,
                    "train_time_sec": t_tr,
                    "online_total_sec": t_comp + t_tr,
                    "breakeven_trains": breakeven,
                    "skipped": bool(fit_res["skipped"]),
                    **metrics,
                })


def run_e3_intrinsic(
    ckpt: CsvCheckpointer,
    folds: List[DatasetFold],
    budgets: List[float],
    methods: List[str],
    v21_params: Dict[str, Any],
    seed_base: int,
) -> None:
    """Experiment E3: Model-free intrinsic coreset quality metrics."""
    sub_methods = [m for m in methods if m not in ("full", "full_balanced")]
    for fold in folds:
        if fold.fold_idx > 1:
            # Evaluate E3 on first 2 folds per dataset to bound runtime while capturing variance
            continue
        for budget in budgets:
            b_str = f"{budget:.3f}"
            for sm in sub_methods:
                rkey = f"E3|{fold.dataset_name}|f{fold.fold_idx}|{sm}|{b_str}"
                if ckpt.is_done(rkey):
                    continue
                X_sel, y_sel, _, info = run_selection_method(
                    sm,
                    fold.X_train,
                    fold.y_train,
                    budget,
                    seed=seed_base + fold.fold_idx,
                    nawa_v21_params=v21_params,
                )
                qual = evaluate_coreset_quality(
                    fold.X_train,
                    fold.y_train,
                    X_sel,
                    y_sel,
                    weights_core=info["raw_counts"],
                    standardize=True,
                    seed=seed_base,
                )
                ckpt.append({
                    "run_key": rkey,
                    "dataset": fold.dataset_name,
                    "fold": fold.fold_idx,
                    "method": sm,
                    "budget": float(budget),
                    "n_coreset": info["n_coreset"],
                    "compress_time_sec": info["compress_time_sec"],
                    **qual,
                })


def run_e4_e8_portable_nawa(
    ckpt: CsvCheckpointer,
    folds: List[DatasetFold],
    budgets: List[float],
    models: List[str],
    v21_params: Dict[str, Any],
    use_gpu: bool,
    smoke: bool,
    seed_base: int,
) -> None:
    """
    Experiments E4 (Offline Distribution Cost) & E8 (Portable `.nawa` float32 vs float16
    and Online vs Offline equivalence). Also exports shareable `.nawa` files into `datasets_nawa/`.
    """
    nawa_dir = ROOT_DIR / "datasets_nawa"
    nawa_dir.mkdir(parents=True, exist_ok=True)

    for fold in folds:
        if fold.fold_idx > 0:
            # Archive export & storage benchmarking on canonical fold 0 of each dataset
            continue
        raw_sizes = measure_raw_storage_baselines(fold.X_train, fold.y_train)
        # Measure full training reference times
        full_times: Dict[str, float] = {}
        for mdl in models:
            res_f = fit_and_predict(
                mdl, fold.X_train, fold.y_train, fold.X_eval, use_gpu=use_gpu, smoke=smoke, seed=seed_base
            )
            if not res_f["skipped"]:
                full_times[mdl] = res_f["train_time_sec"]

        for budget in budgets:
            pct = int(round(budget * 100))
            t_c0 = time.perf_counter()
            sel = nc.NawaCoresetV2(
                target_ratio=budget,
                min_scale=float(v21_params.get("min_scale", 0.10)),
                scale_power=float(v21_params.get("scale_power", 2.0)),
                allocation_power=float(v21_params.get("allocation_power", 0.72)),
                weight_mode=str(v21_params.get("weight_mode", "adaptive_log")),
                gamma_0=float(v21_params.get("gamma_0", 0.50)),
                r_0=float(v21_params.get("r_0", 0.05)),
                output=str(v21_params.get("output", "centroid")),
                label_safe_radius=v21_params.get("label_safe_radius", 0.45),
                num_landmarks=int(v21_params.get("num_landmarks", 16)),
                random_state=seed_base,
            ).fit(fold.X_train, fold.y_train)
            t_compress = time.perf_counter() - t_c0

            for dtype in ("float32", "float16"):
                rkey = f"E4E8|{fold.dataset_name}|{budget:.3f}|{dtype}"
                if ckpt.is_done(rkey):
                    continue
                nawa_file = nawa_dir / f"{fold.dataset_name}_fold0_{pct}pct_{dtype}.nawa"
                io_stats = benchmark_nawa_archive_io(
                    sel,
                    nawa_file,
                    float_dtype=dtype,
                    source_name=f"{fold.dataset_name} (fold 0 train split)",
                )
                ds_loaded = nc.load(nawa_file, verify_checksums=True, upcast_float32=True)

                for mdl in models:
                    res_on = fit_and_predict(
                        mdl,
                        sel.X_,
                        sel.y_,
                        fold.X_eval,
                        sample_weight=sel.sample_weight_,
                        use_gpu=use_gpu,
                        smoke=smoke,
                        seed=seed_base,
                    )
                    res_off = fit_and_predict(
                        mdl,
                        ds_loaded.X,
                        ds_loaded.y,
                        fold.X_eval,
                        sample_weight=ds_loaded.sample_weight(),
                        use_gpu=use_gpu,
                        smoke=smoke,
                        seed=seed_base,
                    )
                    if res_on["skipped"] or res_off["skipped"]:
                        continue
                    m_on = compute_classification_metrics(
                        fold.y_eval, res_on["y_pred"], target_class=fold.target_class
                    )
                    m_off = compute_classification_metrics(
                        fold.y_eval, res_off["y_pred"], target_class=fold.target_class
                    )
                    t_full = full_times.get(mdl, float("nan"))
                    offline_user_sec = io_stats["nawa_load_sec"] + res_off["train_time_sec"]
                    speedup_offline = (
                        t_full / max(offline_user_sec, 1e-6) if np.isfinite(t_full) else float("nan")
                    )

                    ckpt.append({
                        "run_key": f"{rkey}|{mdl}",
                        "dataset": fold.dataset_name,
                        "budget": float(budget),
                        "float_dtype": dtype,
                        "model": mdl,
                        "n_orig": len(fold.X_train),
                        "n_coreset": len(ds_loaded.X),
                        **raw_sizes,
                        **io_stats,
                        "size_vs_csv_zip_ratio": io_stats["nawa_size_bytes"]
                        / max(1, raw_sizes["csv_zip_bytes"]),
                        "size_vs_npy_zip_ratio": io_stats["nawa_size_bytes"]
                        / max(1, raw_sizes["npy_zip_bytes"]),
                        "one_time_create_sec": t_compress + io_stats["nawa_write_sec"],
                        "offline_load_plus_train_sec": offline_user_sec,
                        "full_train_sec": t_full,
                        "offline_speedup_vs_full": speedup_offline,
                        "macro_f1_online": m_on["macro_f1"],
                        "macro_f1_offline": m_off["macro_f1"],
                        "abs_f1_diff_online_vs_offline": abs(
                            m_on["macro_f1"] - m_off["macro_f1"]
                        ),
                    })
                # Mark composite key done too
                ckpt.completed.add(rkey)


def run_e5_hpo_proxy(
    ckpt: CsvCheckpointer,
    folds: List[DatasetFold],
    v21_params: Dict[str, Any],
    use_gpu: bool,
    smoke: bool,
    seed_base: int,
) -> None:
    """
    Experiment E5: Rank 20 hyperparameter configs of RandomForest & XGBoost on NawaCoreset
    (5% & 10%) vs Full training data; report Kendall's tau and post-retrain Regret!
    """
    n_configs = 8 if smoke else 20
    rng = np.random.default_rng(seed_base)

    rf_grid = [
        {
            "n_estimators": int(rng.choice([30, 60, 100] if smoke else [50, 100, 200])),
            "max_depth": d_val,
            "min_samples_leaf": int(rng.choice([1, 2, 5, 10])),
            "max_features": mf,
        }
        for d_val, mf in zip(
            rng.choice([4, 8, 12, 20, None], size=n_configs),
            rng.choice(["sqrt", "log2", 0.5], size=n_configs),
        )
    ]
    xgb_grid = [
        {
            "n_estimators": int(rng.choice([30, 60] if smoke else [60, 120, 200])),
            "max_depth": int(rng.choice([3, 5, 7, 9])),
            "learning_rate": float(rng.choice([0.03, 0.07, 0.12, 0.20])),
            "subsample": float(rng.choice([0.7, 0.85, 1.0])),
        }
        for _ in range(n_configs)
    ]

    for fold in folds:
        if fold.fold_idx > 0:
            continue
        # Carve an internal HPO validation split from fold.X_train so test fold is only used for final regret!
        from benchmarks.datasets import _carve_dev_validation

        X_htr, y_htr, X_hval, y_hval = _carve_dev_validation(fold.X_train, fold.y_train, seed_base)

        for mdl_name, grid in (("random_forest", rf_grid), ("xgboost", xgb_grid)):
            for budget in (0.05, 0.10):
                rkey = f"E5|{fold.dataset_name}|{mdl_name}|{budget:.2f}"
                if ckpt.is_done(rkey):
                    continue

                t_f0 = time.perf_counter()
                full_val_scores = []
                for cfg in grid:
                    r = fit_and_predict(
                        mdl_name, X_htr, y_htr, X_hval, use_gpu=use_gpu, smoke=smoke, seed=seed_base, override_params=cfg
                    )
                    m = compute_classification_metrics(y_hval, r["y_pred"], target_class=fold.target_class)
                    full_val_scores.append(m["macro_f1"])
                t_full_hpo = time.perf_counter() - t_f0

                t_c0 = time.perf_counter()
                X_c, y_c, w_c, _ = run_selection_method(
                    "nawa_v21", X_htr, y_htr, budget, seed=seed_base, nawa_v21_params=v21_params
                )
                core_val_scores = []
                for cfg in grid:
                    r = fit_and_predict(
                        mdl_name,
                        X_c,
                        y_c,
                        X_hval,
                        sample_weight=w_c,
                        use_gpu=use_gpu,
                        smoke=smoke,
                        seed=seed_base,
                        override_params=cfg,
                    )
                    m = compute_classification_metrics(y_hval, r["y_pred"], target_class=fold.target_class)
                    core_val_scores.append(m["macro_f1"])
                t_core_hpo = time.perf_counter() - t_c0

                tau_res = kendalltau(full_val_scores, core_val_scores)
                tau_val = float(tau_res.statistic) if np.isfinite(tau_res.statistic) else 0.0

                best_full_idx = int(np.argmax(full_val_scores))
                best_core_idx = int(np.argmax(core_val_scores))

                # Evaluate true test regret after retraining selected config on full fold.X_train
                r_best_f = fit_and_predict(
                    mdl_name,
                    fold.X_train,
                    fold.y_train,
                    fold.X_eval,
                    use_gpu=use_gpu,
                    smoke=smoke,
                    seed=seed_base,
                    override_params=grid[best_full_idx],
                )
                r_best_c = fit_and_predict(
                    mdl_name,
                    fold.X_train,
                    fold.y_train,
                    fold.X_eval,
                    use_gpu=use_gpu,
                    smoke=smoke,
                    seed=seed_base,
                    override_params=grid[best_core_idx],
                )
                f1_oracle = compute_classification_metrics(
                    fold.y_eval, r_best_f["y_pred"], target_class=fold.target_class
                )["macro_f1"]
                f1_proxy = compute_classification_metrics(
                    fold.y_eval, r_best_c["y_pred"], target_class=fold.target_class
                )["macro_f1"]

                ckpt.append({
                    "run_key": rkey,
                    "dataset": fold.dataset_name,
                    "model": mdl_name,
                    "budget": budget,
                    "n_configs": n_configs,
                    "kendall_tau": tau_val,
                    "test_f1_full_hpo": f1_oracle,
                    "test_f1_coreset_hpo": f1_proxy,
                    "regret_macro_f1": max(0.0, f1_oracle - f1_proxy),
                    "full_hpo_sec": t_full_hpo,
                    "coreset_hpo_sec": t_core_hpo,
                    "hpo_speedup": t_full_hpo / max(t_core_hpo, 1e-6),
                })


def run_e6_scalability(ckpt: CsvCheckpointer, smoke: bool, seed_base: int) -> None:
    """Experiment E6: Wall-clock compression time across sample size `n` and dimensionality `d`."""
    n_list = [1000, 3000, 6000] if smoke else [10000, 50000, 100000, 250000, 500000]
    d_list = [8, 32, 64] if smoke else [8, 32, 64, 128, 256]
    rng = np.random.default_rng(seed_base)

    for n in n_list:
        rkey = f"E6|vary_n|{n}|d32"
        if not ckpt.is_done(rkey):
            X = rng.normal(size=(n, 32)).astype(np.float32)
            y = (X[:, 0] + 0.5 * X[:, 1] > 1.1).astype(np.int32)
            t0 = time.perf_counter()
            sel = nc.NawaCoresetV2(
                target_ratio=0.05, strategy="exact" if n <= 150000 else "fast", random_state=seed_base
            ).fit(X, y)
            dt = time.perf_counter() - t0
            ckpt.append({
                "run_key": rkey,
                "sweep": "vary_n",
                "n_samples": n,
                "n_features": 32,
                "n_coreset": len(sel.X_),
                "time_sec": dt,
            })

    n_fixed = 2000 if smoke else 30000
    for d in d_list:
        rkey = f"E6|vary_d|{n_fixed}|d{d}"
        if not ckpt.is_done(rkey):
            X = rng.normal(size=(n_fixed, d)).astype(np.float32)
            y = (X[:, 0] > 0.8).astype(np.int32)
            t0 = time.perf_counter()
            sel = nc.NawaCoresetV2(target_ratio=0.05, random_state=seed_base).fit(X, y)
            dt = time.perf_counter() - t0
            ckpt.append({
                "run_key": rkey,
                "sweep": "vary_d",
                "n_samples": n_fixed,
                "n_features": d,
                "n_coreset": len(sel.X_),
                "time_sec": dt,
            })


def run_ablation_suite(
    ckpt: CsvCheckpointer,
    cfg: Dict[str, Any],
    use_gpu: bool,
    smoke: bool,
    seed_base: int,
) -> None:
    """Phase 2 Single-Factor Ablation strictly on `dev_val` splits."""
    assert cfg.get("evaluation_mode") == "dev_val", (
        "Ablation MUST run with evaluation_mode='dev_val' (Phase 2 Golden Rule)!"
    )
    base_v21 = dict(cfg.get("nawa_v21", {}))
    factors: Dict[str, List[Any]] = dict(cfg.get("ablation_factors", {}))
    budgets = [float(b) for b in cfg.get("budgets", [0.02, 0.10])]
    models = [str(m) for m in cfg.get("models", ["logreg", "random_forest", "xgboost"])]
    reps = int(cfg.get("repetitions", 3))

    for ds_name in cfg.get("datasets", []):
        for fold in iter_dataset_folds(
            ds_name, n_splits=max(2, reps), evaluation_mode="dev_val", seed=seed_base
        ):
            if fold.fold_idx >= reps:
                break
            # 1. Baseline reference (`random_rebalanced`, `nawa_v20`, default `nawa_v21`)
            _evaluate_fold_matrix(
                ckpt,
                experiment_tag="ablation_base",
                fold=fold,
                budgets=budgets,
                methods=["random_rebalanced", "nawa_v20", "nawa_v21"],
                models=models,
                v21_params=base_v21,
                use_gpu=use_gpu,
                smoke=smoke,
                seed_base=seed_base,
                variant_label="base_v21",
            )
            # 2. Toggle one factor at a time around `base_v21`
            for factor_name, values in factors.items():
                for val in values:
                    mod_params = dict(base_v21)
                    mod_params[factor_name] = val
                    v_label = f"{factor_name}={val}"
                    _evaluate_fold_matrix(
                        ckpt,
                        experiment_tag="ablation_factor",
                        fold=fold,
                        budgets=budgets,
                        methods=["nawa_v21"],
                        models=models,
                        v21_params=mod_params,
                        use_gpu=use_gpu,
                        smoke=smoke,
                        seed_base=seed_base,
                        variant_label=v_label,
                    )


def main(argv: Optional[List[str]] = None) -> int:
    if sys.stdout and hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    parser = argparse.ArgumentParser(description="NawaCoreset V2.1 Pre-Registered Benchmark Suite")
    parser.add_argument("--config", required=True, help="Path to YAML config (smoke.yaml / dev.yaml / protocol_final.yaml)")
    parser.add_argument("--experiments", default=None, help="Optional comma-separated subset e.g. E1,E3,E4")
    parser.add_argument("--use-gpu", action="store_true", help="Enable CUDA GPU for XGBoost")
    parser.add_argument("--chb-path", default=None, help="Optional path to CHB-MIT zip/folder")
    parser.add_argument("--siena-path", default=None, help="Optional path to Siena EEG .npz")
    args = parser.parse_args(argv)

    cfg_path = Path(args.config)
    cfg = load_yaml_config(cfg_path)
    suite_name = str(cfg.get("suite_name", cfg_path.stem))
    out_csv = ROOT_DIR / str(cfg.get("output_csv", f"results/V07/{suite_name}.csv"))
    eval_mode = str(cfg.get("evaluation_mode", "final_test"))
    reps = int(cfg.get("repetitions", 5))
    budgets = [float(b) for b in cfg.get("budgets", [0.01, 0.02, 0.05, 0.10])]
    methods = [str(m) for m in cfg.get("methods", [])]
    models = [str(m) for m in cfg.get("models", [])]
    v21_params = dict(cfg.get("nawa_v21", {}))
    smoke = bool(cfg.get("smoke", False))
    seed_base = 42

    exps = (
        [e.strip() for e in args.experiments.split(",") if e.strip()]
        if args.experiments
        else [str(e) for e in cfg.get("experiments", ["E1"])]
    )

    print("=" * 70)
    print(f"🚀 NawaCoreset V2.1 Benchmark Runner | Suite: {suite_name}")
    print(f"   • Mode:        {eval_mode} | Smoke: {smoke} | GPU: {args.use_gpu}")
    print(f"   • Experiments: {exps}")
    print(f"   • Output CSV:  {out_csv}")
    print("=" * 70)

    main_ckpt = CsvCheckpointer(out_csv)

    if "ablation" in exps:
        print("🧪 Running Phase 2 Single-Factor Ablation (dev_val splits ONLY)...")
        run_ablation_suite(main_ckpt, cfg, use_gpu=args.use_gpu, smoke=smoke, seed_base=seed_base)

    # Materialize folds for primary datasets when E1/E3/E4/E5/E8 requested
    need_primary = any(x in exps for x in ("E1", "E3", "E4", "E5", "E8"))
    all_folds: List[DatasetFold] = []
    if need_primary:
        for ds_name in cfg.get("datasets", []):
            print(f"📂 Preparing leak-free folds for dataset: {ds_name}...")
            for fold in iter_dataset_folds(
                ds_name,
                n_splits=max(2, reps),
                evaluation_mode=eval_mode,
                chb_path=args.chb_path,
                siena_path=args.siena_path,
                seed=seed_base,
            ):
                if fold.fold_idx < reps:
                    all_folds.append(fold)

    if "E1" in exps:
        print(f"📊 Running E1 Primary Matrix across {len(all_folds)} folds...")
        for fold in all_folds:
            print(f"   -> {fold.dataset_name} [fold {fold.fold_idx + 1}/{reps}] ({len(fold.X_train)} train rows)")
            _evaluate_fold_matrix(
                main_ckpt,
                experiment_tag="E1",
                fold=fold,
                budgets=budgets,
                methods=methods,
                models=models,
                v21_params=v21_params,
                use_gpu=args.use_gpu,
                smoke=smoke,
                seed_base=seed_base,
            )

    if "E2" in exps:
        print("🌍 Running E2 Broad Held-Out `imbalanced-learn` 27-Dataset Suite...")
        e2_ckpt = CsvCheckpointer(out_csv.with_name(f"{suite_name}_e2_imblearn.csv"))
        e2_budgets = [float(b) for b in cfg.get("e2_budgets", [0.10, 0.20, 0.30])]
        e2_models = [m for m in models if m in ("logreg", "random_forest", "xgboost")]
        for fold in iter_imblearn_benchmark_datasets(
            max_datasets=3 if smoke else None, n_splits=3 if smoke else 5, n_repeats=1 if smoke else 2
        ):
            _evaluate_fold_matrix(
                e2_ckpt,
                experiment_tag="E2",
                fold=fold,
                budgets=e2_budgets,
                methods=methods,
                models=e2_models,
                v21_params=v21_params,
                use_gpu=args.use_gpu,
                smoke=smoke,
                seed_base=seed_base,
            )

    if "E3" in exps:
        print("🔬 Running E3 Intrinsic Coreset Quality Diagnostics...")
        e3_ckpt = CsvCheckpointer(out_csv.with_name(f"{suite_name}_e3_intrinsic.csv"))
        run_e3_intrinsic(e3_ckpt, all_folds, budgets, methods, v21_params, seed_base)

    if "E4" in exps or "E8" in exps:
        print("📦 Running E4/E8 Dual-Mode Cost & Portable .nawa Verification...")
        e4_ckpt = CsvCheckpointer(out_csv.with_name(f"{suite_name}_e4_e8_storage.csv"))
        run_e4_e8_portable_nawa(
            e4_ckpt, all_folds, budgets, models, v21_params, args.use_gpu, smoke, seed_base
        )

    if "E5" in exps:
        print("🎯 Running E5 Hyperparameter Optimization Proxy (Kendall tau & Regret)...")
        e5_ckpt = CsvCheckpointer(out_csv.with_name(f"{suite_name}_e5_hpo.csv"))
        run_e5_hpo_proxy(e5_ckpt, all_folds, v21_params, args.use_gpu, smoke, seed_base)

    if "E6" in exps:
        print("⚡ Running E6 Scalability Sweep (n & d)...")
        e6_ckpt = CsvCheckpointer(out_csv.with_name(f"{suite_name}_e6_scalability.csv"))
        run_e6_scalability(e6_ckpt, smoke=smoke, seed_base=seed_base)

    if "E7" in exps and args.siena_path:
        print("🧠 Running E7 Held-Out Siena Scalp EEG Validation...")
        siena_folds = list(
            iter_dataset_folds("siena_eeg", n_splits=reps, siena_path=args.siena_path, seed=seed_base)
        )
        for fold in siena_folds:
            _evaluate_fold_matrix(
                main_ckpt,
                experiment_tag="E7",
                fold=fold,
                budgets=budgets,
                methods=methods,
                models=models,
                v21_params=v21_params,
                use_gpu=args.use_gpu,
                smoke=smoke,
                seed_base=seed_base,
            )

    print("=" * 70)
    print(f"✅ Suite '{suite_name}' completed! Results saved under {out_csv.parent}")
    print("=" * 70)
    return 0


if __name__ == "__main__":
    sys.exit(main())
