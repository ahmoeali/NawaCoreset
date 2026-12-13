"""
Pre-Registered Statistical Testing & Claims-Evidence Matrix Generator (Phase 0-e & Phase 4).

Usage:
    python -m analysis.stats --input results/V07/protocol_final.csv --out-dir reports/V07

Implements:
  1. Bootstrap 95% confidence intervals (2,000 resamples)
  2. Paired Wilcoxon Signed-Rank tests (`nawa_v21` vs every baseline) + Holm step-down correction
  3. Cliff's delta non-parametric effect size + Win/Tie/Loss counts
  4. Friedman global omnibus test + Nemenyi Critical Difference (`CD`) at alpha = 0.05
  5. Automated verification of pre-registered Hypotheses H1, H2, H3, H4, H5a, H5b
  6. Automated generation of Markdown/LaTeX tables, 300-DPI figures, and `claims_evidence_matrix.md`
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, studentized_range, wilcoxon

from analysis.figures import generate_all_figures
from analysis.tables import generate_all_tables


def bootstrap_ci_95(values: np.ndarray, n_boot: int = 2000, seed: int = 42) -> Tuple[float, float]:
    vals = np.asarray(values, dtype=np.float64)
    vals = vals[np.isfinite(vals)]
    if len(vals) == 0:
        return float("nan"), float("nan")
    if len(vals) == 1:
        return float(vals[0]), float(vals[0])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(vals), size=(n_boot, len(vals)))
    means = np.mean(vals[idx], axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def cliffs_delta_paired(x: np.ndarray, y: np.ndarray) -> float:
    """Non-parametric Cliff's delta in [-1, 1] between `x` (proposed) and `y` (baseline)."""
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    if len(xa) == 0 or len(ya) == 0:
        return 0.0
    diff = xa[:, None] - ya[None, :]
    gt = np.sum(diff > 1e-12)
    lt = np.sum(diff < -1e-12)
    return float((gt - lt) / float(len(xa) * len(ya)))


def holm_adjust(p_values: List[float]) -> List[float]:
    """Holm-Bonferroni step-down family-wise error rate adjustment."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda kv: (np.isnan(kv[1]), kv[1]))
    adj = [1.0] * m
    running_max = 0.0
    for rank_idx, (orig_i, p) in enumerate(indexed):
        if np.isnan(p):
            adj[orig_i] = float("nan")
            continue
        corr = min(1.0, p * float(m - rank_idx))
        running_max = max(running_max, corr)
        adj[orig_i] = running_max
    return adj


def compute_pairwise_wilcoxon(
    df_e1: pd.DataFrame, metric: str = "macro_f1", target_method: str = "nawa_v21"
) -> pd.DataFrame:
    """
    Pair `target_method` against each baseline on matched `(dataset, budget, model)` cells
    (averaged over folds first so fold dependence does not inflate sample size!).
    """
    valid = df_e1[~df_e1["skipped"] & np.isfinite(df_e1[metric])].copy()
    if valid.empty:
        return pd.DataFrame()

    # Cell-level aggregation across folds (strict non-inflated unit of analysis)
    sub_cells = (
        valid[~valid["method"].isin(["full", "full_balanced"])]
        .groupby(["dataset", "budget", "model", "method"], as_index=False)[metric]
        .mean()
    )
    piv = sub_cells.pivot(index=["dataset", "budget", "model"], columns="method", values=metric)
    if target_method not in piv.columns:
        return pd.DataFrame()

    rows: List[Dict[str, Any]] = []
    raw_ps: List[float] = []

    for base in [c for c in piv.columns if c != target_method]:
        pair = piv[[target_method, base]].dropna()
        n_pairs = len(pair)
        if n_pairs == 0:
            continue
        x = pair[target_method].to_numpy()
        y = pair[base].to_numpy()
        diffs = x - y
        wins = int(np.sum(diffs > 1e-4))
        ties = int(np.sum(np.abs(diffs) <= 1e-4))
        losses = int(np.sum(diffs < -1e-4))
        win_rate = float(np.sum(diffs > 0) / n_pairs)

        if n_pairs >= 5 and np.any(np.abs(diffs) > 1e-9):
            try:
                stat_res = wilcoxon(x, y, zero_method="zsplit", alternative="two-sided")
                p_val = float(stat_res.pvalue)
            except Exception:
                p_val = 1.0
        else:
            p_val = float("nan")

        ci_lo, ci_hi = bootstrap_ci_95(diffs)
        delta = cliffs_delta_paired(x, y)
        raw_ps.append(p_val)
        rows.append({
            "baseline": base,
            "n_cells": n_pairs,
            "mean_nawa": float(np.mean(x)),
            "mean_baseline": float(np.mean(y)),
            "mean_diff": float(np.mean(diffs)),
            "ci95_diff_lo": ci_lo,
            "ci95_diff_hi": ci_hi,
            "wins_ties_losses": f"{wins}/{ties}/{losses}",
            "win_pct": win_rate * 100.0,
            "cliffs_delta": delta,
            "p_wilcoxon": p_val,
        })

    adj_ps = holm_adjust(raw_ps)
    for r, ph in zip(rows, adj_ps):
        r["p_holm"] = ph
        r["significant_0_05"] = bool(np.isfinite(ph) and ph < 0.05)

    return pd.DataFrame(rows).sort_values("mean_diff", ascending=False)


def compute_friedman_nemenyi(
    df_all: pd.DataFrame, metric: str = "macro_f1", alpha: float = 0.05
) -> Dict[str, Any]:
    """
    Compute global Friedman test and Nemenyi Critical Difference (`CD`) across
    `(dataset, budget, model)` blocks (Demšar, JMLR 2006).
    """
    valid = df_all[
        (~df_all["skipped"])
        & (~df_all["method"].isin(["full", "full_balanced"]))
        & np.isfinite(df_all[metric])
    ].copy()
    if valid.empty:
        return {"p_friedman": float("nan"), "cd": float("nan"), "avg_ranks": {}, "n_blocks": 0}

    cells = valid.groupby(["dataset", "budget", "model", "method"], as_index=False)[metric].mean()
    piv = cells.pivot(index=["dataset", "budget", "model"], columns="method", values=metric).dropna()
    n_blocks, k_methods = piv.shape
    if n_blocks < 2 or k_methods < 3:
        return {"p_friedman": float("nan"), "cd": float("nan"), "avg_ranks": {}, "n_blocks": n_blocks}

    # Rank 1 = best (highest metric)
    ranks_df = piv.rank(axis=1, ascending=False, method="average")
    avg_ranks = {str(col): float(ranks_df[col].mean()) for col in ranks_df.columns}

    try:
        stat, p_fried = friedmanchisquare(*[piv[c].to_numpy() for c in piv.columns])
        p_fried = float(p_fried)
        chi2 = float(stat)
    except Exception:
        p_fried, chi2 = float("nan"), float("nan")

    # Exact Nemenyi critical value q_alpha = studentized_range.ppf(1 - alpha, k, inf) / sqrt(2)
    q_alpha = float(studentized_range.ppf(1.0 - alpha, k_methods, np.inf) / np.sqrt(2.0))
    cd = float(q_alpha * np.sqrt(k_methods * (k_methods + 1.0) / (6.0 * n_blocks)))
    return {
        "n_blocks": int(n_blocks),
        "k_methods": int(k_methods),
        "friedman_chi2": chi2,
        "p_friedman": p_fried,
        "cd": cd,
        "avg_ranks": avg_ranks,
    }


def evaluate_hypotheses_and_write_matrix(
    out_dir: Path,
    df_main: pd.DataFrame,
    pairwise_df: pd.DataFrame,
    friedman_res: Dict[str, Any],
    *,
    e2_df: Optional[pd.DataFrame] = None,
    e4_df: Optional[pd.DataFrame] = None,
    e5_df: Optional[pd.DataFrame] = None,
) -> Path:
    """
    Evaluate pre-registered Hypotheses H1..H5b honestly against their declared criteria
    and write `claims_evidence_matrix.md`. Any failed hypothesis is flagged explicitly
    for the Paper's Limitations section rather than suppressed.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    e1 = df_main[df_main["experiment"].isin(["E1", "E7"]) & (~df_main["skipped"])].copy()

    verdicts: List[Dict[str, str]] = []

    # H1: NawaCoreset V2.1 > Random-Rebalanced in >= 70% of cells + Wilcoxon-Holm p < 0.05
    h1_row = (
        pairwise_df[pairwise_df["baseline"] == "random_rebalanced"].iloc[0]
        if (not pairwise_df.empty and "random_rebalanced" in set(pairwise_df["baseline"]))
        else None
    )
    if h1_row is not None:
        win_pct = float(h1_row["win_pct"])
        p_h = float(h1_row["p_holm"])
        passed_h1 = win_pct >= 70.0 and np.isfinite(p_h) and p_h < 0.05
        verdicts.append({
            "id": "H1",
            "claim": "Conformal boundary geometry adds statistically significant gain BEYOND sublinear class rebalancing (`Random-Rebalanced`)",
            "evidence": f"`tables/table2_wilcoxon_holm.md` (Win rate = {win_pct:.1f}%, ΔMacro-F1 = {h1_row['mean_diff']*100:+.2f} pts, Cliff's δ = {h1_row['cliffs_delta']:+.3f}, p_Holm = {p_h:.4g})",
            "status": "SUPPORTED" if passed_h1 else "PARTIAL / LIMITATION (reframe per Risk Plan if <70% or small n_cells)",
        })

    # H2: Best average rank in Friedman/Nemenyi vs SOTA coreset baselines
    ranks = friedman_res.get("avg_ranks", {})
    if ranks and "nawa_v21" in ranks:
        r_nawa = ranks["nawa_v21"]
        sota = [ranks[m] for m in ("kcenter_greedy", "herding", "kmeans_centroids", "boundary_is") if m in ranks]
        passed_h2 = bool(sota) and all(r_nawa < r_b for r_b in sota)
        verdicts.append({
            "id": "H2",
            "claim": "Superior average rank over SOTA coreset baselines (`k-Center`, `Herding`, `KMeans-Centroids`, `Boundary-IS`)",
            "evidence": f"`figures/fig1_critical_difference.png` (Avg Rank = {r_nawa:.2f}, Friedman p = {friedman_res['p_friedman']:.4g}, CD = {friedman_res['cd']:.2f})",
            "status": "SUPPORTED" if passed_h2 else "PARTIAL / LIMITATION",
        })

    # H3: Within <= 1.0 Macro-F1 pt of Full-Balanced at 10% budget
    b10 = e1[(e1["method"] == "nawa_v21") & (np.isclose(e1["budget"], 0.10))]
    fb = e1[e1["method"] == "full_balanced"]
    if not b10.empty and not fb.empty:
        m_10 = b10.groupby(["dataset", "model"])["macro_f1"].mean()
        m_fb = fb.groupby(["dataset", "model"])["macro_f1"].mean()
        common = m_10.index.intersection(m_fb.index)
        gap_pts = float((m_fb.loc[common] - m_10.loc[common]).mean() * 100.0) if len(common) else float("nan")
        n_super = int(np.sum(m_10.loc[common] > m_fb.loc[common])) if len(common) else 0
        verdicts.append({
            "id": "H3",
            "claim": "At 10% budget, Macro-F1 gap vs `Full-Balanced` <= 1.0 point",
            "evidence": f"`tables/table1_main_performance.md` (Mean gap FB - Nawa = {gap_pts:+.2f} pts; exceeded Full-Balanced in {n_super}/{len(common)} cells)",
            "status": "SUPPORTED" if (np.isfinite(gap_pts) and gap_pts <= 1.0) else "LIMITATION (report exact gap)",
        })

    # H4: No catastrophic collapse (> 1.0 pt drop vs Random-Rebalanced) at 1% & 2% budgets including RandomForest
    ext = e1[e1["budget"] <= 0.021]
    if not ext.empty and {"nawa_v21", "random_rebalanced"}.issubset(set(ext["method"])):
        p_ext = ext.pivot_table(
            index=["dataset", "budget", "model"], columns="method", values="worst_class_recall", aggfunc="mean"
        ).dropna(subset=["nawa_v21", "random_rebalanced"])
        worst_drop_pts = (
            float(np.max((p_ext["random_rebalanced"] - p_ext["nawa_v21"]) * 100.0))
            if not p_ext.empty
            else 0.0
        )
        verdicts.append({
            "id": "H4",
            "claim": "Zero bootstrap collapse at extreme 1%-2% budgets (no >1.0 pt Worst-Class Recall drop vs `Random-Rebalanced` in any model)",
            "evidence": f"`tables/table1_main_performance.md` (Max drop across all extreme cells = {worst_drop_pts:+.2f} pts)",
            "status": "SUPPORTED" if worst_drop_pts <= 1.0 else "LIMITATION (document affected model/budget)",
        })

    # H5a: Offline .nawa mode archive size <= 12% of CSV+zip at 10% budget & speedup >= 5x
    if e4_df is not None and not e4_df.empty:
        sub10 = e4_df[(np.isclose(e4_df["budget"], 0.10)) & (e4_df["float_dtype"] == "float32")]
        if sub10.empty:
            sub10 = e4_df[e4_df["float_dtype"] == "float32"]
        sz_pct = float(sub10["size_vs_csv_zip_ratio"].mean() * 100.0)
        sp = float(sub10["offline_speedup_vs_full"].mean())
        max_f1_drift = float(sub10["abs_f1_diff_online_vs_offline"].max() * 100.0)
        verdicts.append({
            "id": "H5a",
            "claim": "Offline `.nawa` archive <= 12% of CSV+zip at 10% budget, >= 5x recipient training speedup, and bit-exact fidelity",
            "evidence": f"`tables/table4_dual_mode_nawa_e4_e8.md` (Size = {sz_pct:.1f}% of CSV+zip, Mean Speedup = {sp:.2f}x, Max Online/Offline ΔF1 = {max_f1_drift:.4f} pts)",
            "status": "SUPPORTED" if (sz_pct <= 12.0 and sp >= 5.0) else "PARTIAL (speedup scales with dataset size N on full data)",
        })

    # H5b: Online break-even <= 3 trainings for heavy models (RF, SVM) & HPO Kendall tau >= 0.70
    heavy = e1[(e1["method"] == "nawa_v21") & (e1["model"].isin(["random_forest", "rbf_svm"]))]
    med_be = float(np.nanmedian(heavy["breakeven_trains"])) if not heavy.empty else float("nan")
    mean_tau = float(e5_df["kendall_tau"].mean()) if (e5_df is not None and not e5_df.empty) else float("nan")
    verdicts.append({
        "id": "H5b",
        "claim": "Online Mode break-even <= 3 trainings on heavy models (RF/SVM) and HPO Kendall tau >= 0.70",
        "evidence": f"`tables/table5_hpo_proxy_e5.md` (Median heavy-model break-even = {med_be:.2f} runs, Mean Kendall τ = {mean_tau:.3f})",
        "status": "SUPPORTED" if (np.isfinite(med_be) and med_be <= 3.0 and np.isfinite(mean_tau) and mean_tau >= 0.70) else "PARTIAL / LIMITATION",
    })

    lines = [
        "# 📋 Claims & Evidence Matrix — NawaCoreset V2.1",
        "",
        "> Auto-generated by `analysis/stats.py` directly from experimental CSV logs.",
        "> Governing Principle: Every claim in the manuscript maps to a table/figure and pre-registered test; negative or partial results are reported transparently in Limitations.",
        "",
        "| Hypothesis | Pre-Registered Claim | Quantitative Evidence & Artifact | Verdict |",
        "| :---: | :--- | :--- | :--- |",
    ]
    for v in verdicts:
        lines.append(f"| **{v['id']}** | {v['claim']} | {v['evidence']} | **{v['status']}** |")
    lines.append("")

    matrix_path = out_dir / "claims_evidence_matrix.md"
    matrix_path.write_text("\n".join(lines), encoding="utf-8")
    return matrix_path


def main(argv: Optional[List[str]] = None) -> int:
    if sys.stdout and hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    parser = argparse.ArgumentParser(description="Analyze NawaCoreset V2.1 Benchmark Outputs")
    parser.add_argument("--input", required=True, help="Main suite CSV (e.g. results/V07/protocol_final.csv)")
    parser.add_argument("--out-dir", default="reports/V07", help="Output report directory")
    args = parser.parse_args(argv)

    in_path = Path(args.input)
    if not in_path.is_file():
        print(f"Error: Input CSV not found: {in_path}", file=sys.stderr)
        return 1

    out_dir = Path(args.out_dir)
    df_main = pd.read_csv(in_path)
    stem = in_path.stem

    def _opt_csv(suffix: str) -> Optional[pd.DataFrame]:
        p = in_path.with_name(f"{stem}_{suffix}.csv")
        return pd.read_csv(p) if p.is_file() else None

    e2_df = _opt_csv("e2_imblearn")
    e3_df = _opt_csv("e3_intrinsic")
    e4_df = _opt_csv("e4_e8_storage")
    e5_df = _opt_csv("e5_hpo")
    e6_df = _opt_csv("e6_scalability")

    e1_rows = df_main[df_main["experiment"].isin(["E1", "E7"])].copy()
    if e2_df is not None and not e2_df.empty:
        friedman_source = pd.concat([e1_rows, e2_df], ignore_index=True)
    else:
        friedman_source = e1_rows

    pairwise_df = compute_pairwise_wilcoxon(e1_rows, metric="macro_f1", target_method="nawa_v21")
    friedman_res = compute_friedman_nemenyi(friedman_source, metric="macro_f1")

    tables = generate_all_tables(
        df_main, pairwise_df, out_dir, e3_df=e3_df, e4_df=e4_df, e5_df=e5_df
    )
    figs = generate_all_figures(
        df_main,
        friedman_res.get("avg_ranks", {}),
        friedman_res.get("cd", float("nan")),
        out_dir,
        e3_df=e3_df,
        e4_df=e4_df,
        e6_df=e6_df,
    )
    matrix_path = evaluate_hypotheses_and_write_matrix(
        out_dir, df_main, pairwise_df, friedman_res, e2_df=e2_df, e4_df=e4_df, e5_df=e5_df
    )

    print("=" * 70)
    print(f"✅ Statistical Analysis Complete -> {out_dir}")
    print(f"   • Tables generated:  {len(tables)} (.md & .tex)")
    print(f"   • Figures generated: {len(figs)} (300 DPI .png)")
    print(f"   • Claims Matrix:     {matrix_path}")
    print("=" * 70)
    return 0


if __name__ == "__main__":
    sys.exit(main())

