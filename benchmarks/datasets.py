"""
Leak-Free Dataset Loaders & Pre-Registered Fold Generators (Phase 0-a).

Enforces two strict scientific guarantees:
  1. **Zero Data Leakage**:
     - `chb_mit` and `siena_eeg` use patient-wise `StratifiedGroupKFold` / `GroupKFold` on `patient_ids`.
     - `fashion_cnn` trains its 64-D CNN feature extractor strictly on each fold's training split.
     - Raw unscaled features are yielded per fold; `StandardScaler` is fit strictly inside training.
  2. **Golden Rule Lock (`evaluation_mode == "dev_val"`)**:
     - Phase 2 tuning/ablation can ONLY access internal validation splits carved out of the
       training folds of `creditcard` and `fashion_cnn` (plus synthetic smoke datasets).
       Held-out test splits and held-out datasets (`chb_mit`, `covertype`, `imblearn_suite`, `siena_eeg`)
       raise an explicit `RuntimeError` if requested in `dev_val` mode.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, List, Optional, Tuple

import numpy as np
from sklearn.datasets import fetch_covtype, make_classification, make_moons
from sklearn.model_selection import (
    GroupKFold,
    RepeatedStratifiedKFold,
    StratifiedGroupKFold,
    StratifiedKFold,
    StratifiedShuffleSplit,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
V21_CACHE_DIR = ROOT_DIR / "experiments" / "cache" / "v21"

DEV_ALLOWED_DATASETS = {"synthetic_smoke", "synthetic_rings", "creditcard", "fashion_cnn"}


@dataclass
class DatasetFold:
    dataset_name: str
    fold_idx: int
    X_train: np.ndarray
    y_train: np.ndarray
    X_eval: np.ndarray
    y_eval: np.ndarray
    target_class: Any
    eval_split_kind: str  # "heldout_test" or "dev_validation"


def _carve_dev_validation(
    X_tr: np.ndarray, y_tr: np.ndarray, seed: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Carve an 80/20 stratified validation split strictly from `X_tr, y_tr`."""
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=seed)
    sub_tr, sub_val = next(sss.split(X_tr, y_tr))
    return X_tr[sub_tr], y_tr[sub_tr], X_tr[sub_val], y_tr[sub_val]


def iter_dataset_folds(
    dataset_name: str,
    *,
    n_splits: int = 5,
    evaluation_mode: str = "final_test",
    chb_path: Optional[str] = None,
    siena_path: Optional[str] = None,
    seed: int = 42,
) -> Iterator[DatasetFold]:
    """
    Yield `DatasetFold` objects for `dataset_name`.

    Parameters
    ----------
    evaluation_mode : {"final_test", "dev_val"}
        `"dev_val"` enforces the Phase 2 Golden Rule (validation splits of dev datasets ONLY).
        `"final_test"` yields the pre-registered held-out evaluation folds (Phase 3).
    """
    if evaluation_mode not in ("final_test", "dev_val"):
        raise ValueError(f"evaluation_mode must be 'final_test' or 'dev_val', got {evaluation_mode!r}")

    if evaluation_mode == "dev_val" and dataset_name not in DEV_ALLOWED_DATASETS:
        raise RuntimeError(
            f"Protocol Lock Violation: Dataset {dataset_name!r} is strictly held-out for Phase 3 "
            f"and cannot be accessed in Phase 2 ('dev_val') tuning/ablation!"
        )

    split_label = "dev_validation" if evaluation_mode == "dev_val" else "heldout_test"

    # ── 1. Fast Synthetic Smoke Datasets (for local pipeline verification) ──────
    if dataset_name == "synthetic_smoke":
        X, y = make_classification(
            n_samples=1500,
            n_features=16,
            n_informative=10,
            n_classes=3,
            weights=[0.82, 0.13, 0.05],
            class_sep=0.95,
            random_state=seed,
        )
        X = X.astype(np.float32)
        y = y.astype(np.int32)
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        for f_idx, (tr, te) in enumerate(skf.split(X, y)):
            X_tr, y_tr, X_ev, y_ev = X[tr], y[tr], X[te], y[te]
            if evaluation_mode == "dev_val":
                X_tr, y_tr, X_ev, y_ev = _carve_dev_validation(X_tr, y_tr, seed + f_idx)
            yield DatasetFold(dataset_name, f_idx, X_tr, y_tr, X_ev, y_ev, 2, split_label)
        return

    if dataset_name == "synthetic_rings":
        rng = np.random.default_rng(seed)
        X_m, y_m = make_moons(n_samples=1200, noise=0.14, random_state=seed)
        ang = rng.uniform(0, 2 * np.pi, 240)
        ring0 = np.column_stack([2.4 + 0.65 * np.cos(ang), 0.4 + 0.65 * np.sin(ang)])
        core1 = rng.normal(loc=[2.4, 0.4], scale=0.13, size=(80, 2))
        X = np.vstack([X_m, ring0, core1]).astype(np.float32)
        y = np.concatenate([y_m, np.zeros(240, dtype=np.int32), np.ones(80, dtype=np.int32)])
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        for f_idx, (tr, te) in enumerate(skf.split(X, y)):
            X_tr, y_tr, X_ev, y_ev = X[tr], y[tr], X[te], y[te]
            if evaluation_mode == "dev_val":
                X_tr, y_tr, X_ev, y_ev = _carve_dev_validation(X_tr, y_tr, seed + f_idx)
            yield DatasetFold(dataset_name, f_idx, X_tr, y_tr, X_ev, y_ev, 1, split_label)
        return

    # ── 2. CHB-MIT Scalp EEG (28D, 3 classes, Patient-Wise GroupKFold) ──────────
    if dataset_name == "chb_mit":
        V21_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        cache_npz = V21_CACHE_DIR / "chb_mit_raw28_unscaled_pids.npz"
        if cache_npz.is_file():
            z = np.load(cache_npz, allow_pickle=False)
            X_all = z["X"].astype(np.float32)
            y_all = z["y"].astype(np.int32)
            pids = z["pids"].astype(np.int32)
        else:
            from experiments.chb_raw_loader import load_chb_mit_raw

            candidates = [
                chb_path,
                str(ROOT_DIR / "chb-mit-scalp-eeg-database-1.0.0.zip"),
                str(ROOT_DIR / "dataset" / "chb-mit-scalp-eeg-database-1.0.0.zip"),
                r"D:\datasets\chb-mit-scalp-eeg-database-1.0.0.zip",
                r"C:\datasets\chb-mit-scalp-eeg-database-1.0.0.zip",
                str(ROOT_DIR / "dataset"),
            ]
            src = next((p for p in candidates if p and os.path.exists(p)), None)
            if src is None:
                raise FileNotFoundError(
                    "CHB-MIT dataset not found! Place chb-mit-scalp-eeg-database-1.0.0.zip in "
                    "project root or D:\\datasets\\ or pass --chb-path."
                )
            X_raw, y_raw, pids_raw, _ = load_chb_mit_raw(src, smoke_test=False)
            X_all = np.nan_to_num(X_raw.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
            y_all = y_raw.astype(np.int32)
            pids = pids_raw.astype(np.int32)
            np.savez_compressed(cache_npz, X=X_all, y=y_all, pids=pids)

        n_patients = len(np.unique(pids))
        eff_splits = min(n_splits, n_patients)
        try:
            sgkf = StratifiedGroupKFold(n_splits=eff_splits, shuffle=True, random_state=seed)
            splits = list(sgkf.split(X_all, y_all, groups=pids))
        except Exception:
            gkf = GroupKFold(n_splits=eff_splits)
            splits = list(gkf.split(X_all, y_all, groups=pids))

        for f_idx, (tr, te) in enumerate(splits):
            # Verify strict patient disjointness
            assert set(pids[tr]).isdisjoint(set(pids[te])), "Patient leakage detected in CHB-MIT!"
            yield DatasetFold(
                dataset_name, f_idx, X_all[tr], y_all[tr], X_all[te], y_all[te], 2, split_label
            )
        return

    # ── 3. Kaggle Credit Card Fraud (29D, 5 Stratified Folds) ───────────────────
    if dataset_name == "creditcard":
        V21_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        cache_npz = V21_CACHE_DIR / "creditcard_29d_unscaled.npz"
        if cache_npz.is_file():
            z = np.load(cache_npz, allow_pickle=False)
            X_all = z["X"].astype(np.float32)
            y_all = z["y"].astype(np.int32)
        else:
            from experiments.multi_domain_generalization import _load_creditcard_df

            df = _load_creditcard_df()
            feat_cols = [c for c in df.columns if c.lower() not in ("class", "time")]
            y_col = [c for c in df.columns if c.lower() == "class"][0]
            X_all = np.nan_to_num(df[feat_cols].to_numpy(dtype=np.float32), nan=0.0)
            y_all = df[y_col].to_numpy(dtype=np.int32)
            np.savez_compressed(cache_npz, X=X_all, y=y_all)

        rskf = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=1, random_state=seed)
        for f_idx, (tr, te) in enumerate(rskf.split(X_all, y_all)):
            X_tr, y_tr, X_ev, y_ev = X_all[tr], y_all[tr], X_all[te], y_all[te]
            if evaluation_mode == "dev_val":
                X_tr, y_tr, X_ev, y_ev = _carve_dev_validation(X_tr, y_tr, seed + f_idx)
            yield DatasetFold(dataset_name, f_idx, X_tr, y_tr, X_ev, y_ev, 1, split_label)
        return

    # ── 4. Fashion-MNIST CNN-64D (Per-Fold Leak-Free CNN Embedding Training) ────
    if dataset_name == "fashion_cnn":
        V21_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        from experiments.cnn_feature_extractor import extract_cnn_embeddings
        from experiments.multi_domain_generalization import _load_fashion_mnist_binary

        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        # Check if all fold caches already exist before loading raw IDX images
        fold_files = [
            V21_CACHE_DIR / f"fashion_cnn64_{evaluation_mode}_fold{f}.npz"
            for f in range(n_splits)
        ]
        if not all(p.is_file() for p in fold_files):
            X_raw_all, y_raw_all = _load_fashion_mnist_binary()
            split_indices = list(skf.split(X_raw_all, y_raw_all))
        else:
            X_raw_all, y_raw_all, split_indices = None, None, list(range(n_splits))

        for f_idx in range(n_splits):
            f_cache = fold_files[f_idx]
            if f_cache.is_file():
                z = np.load(f_cache, allow_pickle=False)
                X_tr, y_tr = z["X_tr"].astype(np.float32), z["y_tr"].astype(np.int32)
                X_ev, y_ev = z["X_ev"].astype(np.float32), z["y_ev"].astype(np.int32)
            else:
                assert X_raw_all is not None and y_raw_all is not None
                tr, te = split_indices[f_idx]  # type: ignore[misc]
                if evaluation_mode == "dev_val":
                    X_tr_img, y_tr, X_ev_img, y_ev = _carve_dev_validation(
                        X_raw_all[tr], y_raw_all[tr], seed + f_idx
                    )
                else:
                    X_tr_img, y_tr = X_raw_all[tr], y_raw_all[tr]
                    X_ev_img, y_ev = X_raw_all[te], y_raw_all[te]
                # Train CNN strictly on X_tr_img, y_tr!
                X_tr, X_ev = extract_cnn_embeddings(X_tr_img, y_tr, X_ev_img, embed_dim=64)
                np.savez_compressed(f_cache, X_tr=X_tr, y_tr=y_tr, X_ev=X_ev, y_ev=y_ev)
            # Class 6 (Shirt) is historically the hardest boundary class in Fashion-MNIST
            yield DatasetFold(dataset_name, f_idx, X_tr, y_tr, X_ev, y_ev, 6, split_label)
        return

    # ── 5. Forest Covertype (54D, 7 imbalanced classes, 581,012 rows) ───────────
    if dataset_name == "covertype":
        V21_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        cov = fetch_covtype(data_home=str(V21_CACHE_DIR / "sklearn_data"))
        X_all = np.ascontiguousarray(cov.data, dtype=np.float32)
        y_all = np.ascontiguousarray(cov.target - 1, dtype=np.int32)  # 0..6
        # Rarest class in Covertype is Class 4 (Cottonwood/Willow, label 3 after -1, ~2,747 rows vs 283k)
        _, cnts = np.unique(y_all, return_counts=True)
        rarest = int(np.argmin(cnts))
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        for f_idx, (tr, te) in enumerate(skf.split(X_all, y_all)):
            yield DatasetFold(
                dataset_name, f_idx, X_all[tr], y_all[tr], X_all[te], y_all[te], rarest, split_label
            )
        return

    # ── 6. Optional Siena Scalp EEG (Patient-Wise GroupKFold) ───────────────────
    if dataset_name == "siena_eeg":
        if not siena_path or not os.path.exists(siena_path):
            raise FileNotFoundError(
                "Siena EEG path not provided or missing. Pass --siena-path pointing to an .npz "
                "with keys (X, y, pids) or Siena dataset folder."
            )
        z = np.load(siena_path, allow_pickle=False)
        X_all = z["X"].astype(np.float32)
        y_all = z["y"].astype(np.int32)
        pids = z["pids"].astype(np.int32)
        eff_splits = min(n_splits, len(np.unique(pids)))
        gkf = GroupKFold(n_splits=eff_splits)
        for f_idx, (tr, te) in enumerate(gkf.split(X_all, y_all, groups=pids)):
            yield DatasetFold(
                dataset_name, f_idx, X_all[tr], y_all[tr], X_all[te], y_all[te], 1, split_label
            )
        return

    raise ValueError(f"Unknown dataset_name={dataset_name!r}")


def iter_imblearn_benchmark_datasets(
    *,
    max_datasets: Optional[int] = None,
    n_splits: int = 5,
    n_repeats: int = 2,
    seed: int = 42,
) -> Iterator[DatasetFold]:
    """
    Yield 5x2 RepeatedStratifiedKFold splits across the standard 27 `imbalanced-learn`
    benchmark datasets (`imblearn.datasets.fetch_datasets`, imbalance ratios 8.6x to 130x)
    for Experiment E2 (Friedman / Nemenyi global critical-difference test).
    """
    from imblearn.datasets import fetch_datasets

    V21_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    collection = fetch_datasets(data_home=str(V21_CACHE_DIR / "imblearn_data"))
    names: List[str] = list(collection.keys())
    if max_datasets is not None:
        names = names[: int(max_datasets)]

    for name in names:
        bunch = collection[name]
        X = np.nan_to_num(np.asarray(bunch.data, dtype=np.float32), nan=0.0)
        # Convert {-1, +1} labels to {0, 1} where 1 is minority
        y_raw = np.asarray(bunch.target)
        classes, counts = np.unique(y_raw, return_counts=True)
        min_cls = classes[int(np.argmin(counts))]
        y = (y_raw == min_cls).astype(np.int32)

        min_count = int(y.sum())
        eff_splits = min(n_splits, max(2, min_count))
        rskf = RepeatedStratifiedKFold(n_splits=eff_splits, n_repeats=n_repeats, random_state=seed)
        for f_idx, (tr, te) in enumerate(rskf.split(X, y)):
            yield DatasetFold(
                f"imblearn_{name}", f_idx, X[tr], y[tr], X[te], y[te], 1, "heldout_test"
            )
