"""
Automated Markdown & LaTeX (`booktabs`) Table Generators (Phase 4).
Every number is computed directly from raw CSV outputs — zero manual transcription.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd


def _df_to_markdown(df: pd.DataFrame) -> str:
    if df.empty:
        return "_No data available._\n"
    cols = list(df.columns)
    header = "| " + " | ".join(str(c) for c in cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    rows = []
    for _, r in df.iterrows():
        vals = []
        for c in cols:
            v = r[c]
            if isinstance(v, float):
                vals.append("—" if np.isnan(v) else f"{v:.4f}")
            else:
                vals.append(str(v))
        rows.append("| " + " | ".join(vals) + " |")
    return "\n".join([header, sep, *rows]) + "\n"


def _df_to_latex_booktabs(df: pd.DataFrame, caption: str, label: str) -> str:
    if df.empty:
        return f"% Empty table {label}\n"
    cols = list(df.columns)
    align = "l" * min(2, len(cols)) + "r" * max(0, len(cols) - 2)
    esc = lambda s: str(s).replace("_", r"\_").replace("%", r"\%")
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        f"\\caption{{{esc(caption)}}}",
        f"\\label{{{label}}}",
        f"\\begin{{tabular}}{{{align}}}",
        r"\toprule",
        " & ".join(esc(c) for c in cols) + r" \\",
        r"\midrule",
    ]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, float):
                cells.append("--" if np.isnan(v) else f"{v:.4f}")
            else:
                cells.append(esc(v))
        lines.append(" & ".join(cells) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])
    return "\n".join(lines)


def write_dual_table(
    df: pd.DataFrame, out_dir: Path, stem: str, caption: str, label: str
) -> Dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    md_path = out_dir / f"{stem}.md"
    tex_path = out_dir / f"{stem}.tex"
    md_path.write_text(f"### {caption}\n\n" + _df_to_markdown(df), encoding="utf-8")
    tex_path.write_text(_df_to_latex_booktabs(df, caption, label), encoding="utf-8")
    return {"md": md_path, "tex": tex_path}


def generate_all_tables(
    df_main: pd.DataFrame,
    pairwise_df: pd.DataFrame,
    out_dir: Path,
    *,
    e3_df: Optional[pd.DataFrame] = None,
    e4_df: Optional[pd.DataFrame] = None,
    e5_df: Optional[pd.DataFrame] = None,
) -> List[Path]:
    """Generate all Markdown & LaTeX tables from suite outputs."""
    written: List[Path] = []
    tables_dir = out_dir / "tables"

    # 1. Main Performance Summary (Mean +/- Std across folds, averaged across models per dataset & budget)
    e1 = df_main[df_main["experiment"].isin(["E1", "E7"]) & (~df_main["skipped"])].copy()
    if not e1.empty:
        grp = (
            e1.groupby(["dataset", "budget", "method"], as_index=False)
            .agg(
                macro_f1_mean=("macro_f1", "mean"),
                macro_f1_std=("macro_f1", "std"),
                pr_auc_mean=("pr_auc_target", "mean"),
                bal_acc_mean=("balanced_accuracy", "mean"),
                worst_rec_mean=("worst_class_recall", "mean"),
                train_sec=("train_time_sec", "mean"),
            )
            .sort_values(["dataset", "budget", "macro_f1_mean"], ascending=[True, True, False])
        )
        grp["macro_f1_std"] = grp["macro_f1_std"].fillna(0.0)
        grp["Macro-F1"] = grp.apply(
            lambda r: f"{r['macro_f1_mean'] * 100:.2f} ± {r['macro_f1_std'] * 100:.2f}", axis=1
        )
        t1 = grp[
            ["dataset", "budget", "method", "Macro-F1", "pr_auc_mean", "bal_acc_mean", "worst_rec_mean", "train_sec"]
        ]
        paths = write_dual_table(
            t1,
            tables_dir,
            "table1_main_performance",
            "Primary Multi-Domain Performance Summary (Mean ± Std across folds & models)",
            "tab:main_perf",
        )
        written.extend(paths.values())

    # 2. Pairwise Wilcoxon + Holm + Cliff's delta Table
    if not pairwise_df.empty:
        paths = write_dual_table(
            pairwise_df,
            tables_dir,
            "table2_wilcoxon_holm",
            "Paired Wilcoxon Signed-Rank Tests with Holm Correction and Cliff's Delta (NawaCoreset V2.1 vs Baselines)",
            "tab:wilcoxon",
        )
        written.extend(paths.values())

    # 3. E3 Intrinsic Quality Table
    if e3_df is not None and not e3_df.empty:
        g3 = (
            e3_df.groupby(["budget", "method"], as_index=False)
            .agg(
                label_flip_rate=("label_flip_rate", "mean"),
                boundary_coverage=("boundary_coverage", "mean"),
                per_class_mmd=("per_class_mmd", "mean"),
                loss_rel_error_sup=("loss_rel_error_sup", "mean"),
            )
            .sort_values(["budget", "loss_rel_error_sup"])
        )
        paths = write_dual_table(
            g3,
            tables_dir,
            "table3_intrinsic_coreset_e3",
            "Model-Free Intrinsic Coreset Quality Metrics (E3)",
            "tab:e3_intrinsic",
        )
        written.extend(paths.values())

    # 4. E4 / E8 Dual-Mode Portable `.nawa` Table
    if e4_df is not None and not e4_df.empty:
        g4 = (
            e4_df.groupby(["dataset", "budget", "float_dtype"], as_index=False)
            .agg(
                nawa_kb=("nawa_size_bytes", lambda s: float(np.mean(s)) / 1024.0),
                ratio_vs_csv_zip=("size_vs_csv_zip_ratio", "mean"),
                one_time_create_s=("one_time_create_sec", "mean"),
                offline_load_train_s=("offline_load_plus_train_sec", "mean"),
                offline_speedup=("offline_speedup_vs_full", "mean"),
                f1_diff_on_off=("abs_f1_diff_online_vs_offline", "max"),
            )
            .sort_values(["dataset", "budget", "float_dtype"])
        )
        paths = write_dual_table(
            g4,
            tables_dir,
            "table4_dual_mode_nawa_e4_e8",
            "Offline Distribution Mode (.nawa) Archive Size, Speedup, and Fidelity (E4 & E8)",
            "tab:e4_e8_nawa",
        )
        written.extend(paths.values())

    # 5. E5 Hyperparameter Optimization Proxy Table
    if e5_df is not None and not e5_df.empty:
        paths = write_dual_table(
            e5_df[
                [
                    "dataset",
                    "model",
                    "budget",
                    "kendall_tau",
                    "regret_macro_f1",
                    "hpo_speedup",
                ]
            ],
            tables_dir,
            "table5_hpo_proxy_e5",
            "Hyperparameter Optimization Proxy Ranking Correlation (Kendall tau) & Regret (E5)",
            "tab:e5_hpo",
        )
        written.extend(paths.values())

    # 6. Phase 2 Ablation Summary & Gate 2 Selection
    abl = df_main[df_main["experiment"].str.startswith("ablation", na=False) & (~df_main["skipped"])].copy()
    if not abl.empty:
        ga = (
            abl.groupby(["variant", "method"], as_index=False)
            .agg(
                val_macro_f1=("macro_f1", "mean"),
                val_pr_auc=("pr_auc_target", "mean"),
                val_worst_recall=("worst_class_recall", "mean"),
            )
            .sort_values("val_macro_f1", ascending=False)
        )
        paths = write_dual_table(
            ga,
            tables_dir,
            "table_phase2_ablation",
            "Phase 2 Single-Factor Validation Ablation Summary (dev_val splits only)",
            "tab:ablation",
        )
        written.extend(paths.values())

    return written

