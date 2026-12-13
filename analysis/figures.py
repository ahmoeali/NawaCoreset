"""
Automated 300-DPI Publication Figure Generator (Phase 4).

Generates:
  1. `fig1_critical_difference.png`     : Demšar (2006) Friedman/Nemenyi Critical Difference diagram
  2. `fig2_budget_curves.png`           : Macro-F1 vs Retention Budget across datasets
  3. `fig3_pareto_dual_mode.png`        : Offline (.nawa) & Online Time vs Macro-F1 Pareto frontier
  4. `fig4_intrinsic_quality_e3.png`    : Label-Flip Rate, Boundary Coverage, MMD & Loss Error
  5. `fig5_scalability_e6.png`          : Compression time scaling with `n` and `d`
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_critical_difference(
    avg_ranks: Dict[str, float],
    cd_value: float,
    out_path: Path,
    title: str = "Critical Difference Diagram (Friedman + Nemenyi, alpha=0.05)",
) -> Optional[Path]:
    if not avg_ranks:
        return None
    out_path.parent.mkdir(parents=True, exist_ok=True)
    items = sorted(avg_ranks.items(), key=lambda kv: kv[1])
    k = len(items)

    fig, ax = plt.subplots(figsize=(9.5, max(3.4, 0.42 * k + 1.6)), dpi=300)
    ax.set_xlim(0.5, k + 0.5)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    # Axis line at y = 0.72
    y_axis = 0.72
    ax.plot([1, k], [y_axis, y_axis], color="#222222", lw=1.6)
    for tick in range(1, k + 1):
        ax.plot([tick, tick], [y_axis, y_axis + 0.04], color="#222222", lw=1.3)
        ax.text(tick, y_axis + 0.06, str(tick), ha="center", va="bottom", fontsize=10, fontweight="bold")

    # CD bar at top-left
    if np.isfinite(cd_value) and cd_value > 0:
        cd_end = min(float(k), 1.0 + cd_value)
        ax.plot([1.0, cd_end], [0.91, 0.91], color="#C62828", lw=2.5)
        ax.plot([1.0, 1.0], [0.89, 0.93], color="#C62828", lw=2.0)
        ax.plot([cd_end, cd_end], [0.89, 0.93], color="#C62828", lw=2.0)
        ax.text(
            0.5 * (1.0 + cd_end),
            0.94,
            f"Critical Difference CD = {cd_value:.2f}",
            ha="center",
            va="bottom",
            fontsize=9.5,
            color="#C62828",
            fontweight="bold",
        )

    left_half = (k + 1) // 2
    for idx, (name, rnk) in enumerate(items):
        is_nawa = "nawa_v21" in name
        col = "#0D47A1" if is_nawa else "#37474F"
        fw = "bold" if is_nawa else "normal"
        if idx < left_half:
            y_lbl = 0.54 - idx * (0.44 / max(1, left_half))
            ax.plot([rnk, rnk, 0.85], [y_axis, y_lbl, y_lbl], color=col, lw=1.3)
            ax.scatter([rnk], [y_axis], color=col, s=36, zorder=4)
            ax.text(0.80, y_lbl, f"{name} ({rnk:.2f})", ha="right", va="center", fontsize=9.5, color=col, fontweight=fw)
        else:
            r_idx = idx - left_half
            rem = k - left_half
            y_lbl = 0.54 - r_idx * (0.44 / max(1, rem))
            ax.plot([rnk, rnk, k + 0.15], [y_axis, y_lbl, y_lbl], color=col, lw=1.3)
            ax.scatter([rnk], [y_axis], color=col, s=36, zorder=4)
            ax.text(
                k + 0.20,
                y_lbl,
                f"({rnk:.2f}) {name}",
                ha="left",
                va="center",
                fontsize=9.5,
                color=col,
                fontweight=fw,
            )

    ax.set_title(title, fontsize=11.5, fontweight="bold", pad=12)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_all_figures(
    df_main: pd.DataFrame,
    avg_ranks: Dict[str, float],
    cd_value: float,
    out_dir: Path,
    *,
    e3_df: Optional[pd.DataFrame] = None,
    e4_df: Optional[pd.DataFrame] = None,
    e6_df: Optional[pd.DataFrame] = None,
) -> List[Path]:
    figs_dir = out_dir / "figures"
    figs_dir.mkdir(parents=True, exist_ok=True)
    generated: List[Path] = []

    # 1. Critical Difference Diagram
    p_cd = plot_critical_difference(avg_ranks, cd_value, figs_dir / "fig1_critical_difference.png")
    if p_cd is not None:
        generated.append(p_cd)

    # 2. Budget vs Macro-F1 Curves per Dataset
    e1 = df_main[df_main["experiment"].isin(["E1", "E7"]) & (~df_main["skipped"])].copy()
    if not e1.empty:
        datasets = list(e1["dataset"].unique())
        fig, axes = plt.subplots(1, len(datasets), figsize=(5.2 * len(datasets), 4.4), dpi=300, squeeze=False)
        palette = {
            "nawa_v21": ("#0D47A1", "-", "o", 2.4),
            "nawa_v20": ("#42A5F5", "--", "s", 1.6),
            "random_rebalanced": ("#E65100", "-.", "^", 1.8),
            "random_uniform": ("#9E9E9E", ":", "v", 1.5),
            "boundary_is": ("#8E24AA", "--", "d", 1.5),
            "kcenter_greedy": ("#2E7D32", ":", "P", 1.5),
            "kmeans_centroids": ("#6D4C41", "-.", "X", 1.5),
            "herding": ("#00838F", ":", "*", 1.5),
        }
        for ax, ds in zip(axes[0], datasets):
            sub_ds = e1[e1["dataset"] == ds]
            for full_m, ls_f, col_f in (("full_balanced", "--", "#1B5E20"), ("full", ":", "#455A64")):
                fm_rows = sub_ds[sub_ds["method"] == full_m]
                if not fm_rows.empty:
                    ax.axhline(
                        float(fm_rows["macro_f1"].mean()) * 100.0,
                        linestyle=ls_f,
                        color=col_f,
                        lw=1.3,
                        label=f"{full_m} (100%)",
                    )
            sub_b = sub_ds[~sub_ds["method"].isin(["full", "full_balanced"])]
            grp = sub_b.groupby(["method", "budget"], as_index=False)["macro_f1"].mean()
            for m_name, m_df in grp.groupby("method"):
                m_df = m_df.sort_values("budget")
                col, ls, mk, lw = palette.get(str(m_name), ("#555555", "-", "o", 1.4))
                ax.plot(
                    m_df["budget"] * 100.0,
                    m_df["macro_f1"] * 100.0,
                    label=str(m_name),
                    color=col,
                    linestyle=ls,
                    marker=mk,
                    lw=lw,
                    markersize=5,
                )
            ax.set_title(ds, fontsize=11, fontweight="bold")
            ax.set_xlabel("Coreset Retention Budget (%)")
            ax.set_ylabel("Macro-F1 (%)")
            ax.grid(True, alpha=0.25)
        axes[0][-1].legend(bbox_to_anchor=(1.02, 1.0), loc="upper left", fontsize=8)
        fig.tight_layout()
        p_b = figs_dir / "fig2_budget_curves.png"
        fig.savefig(p_b, bbox_inches="tight")
        plt.close(fig)
        generated.append(p_b)

        # 3. Pareto Frontier: Online Time & Offline (.nawa) Time vs Macro-F1
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.4), dpi=300)
        p_online = e1.groupby("method", as_index=False).agg(
            time_s=("online_total_sec", "mean"), f1=("macro_f1", "mean")
        )
        for _, r in p_online.iterrows():
            c = "#0D47A1" if r["method"] == "nawa_v21" else "#546E7A"
            ax1.scatter(r["time_s"], r["f1"] * 100.0, s=75 if r["method"] == "nawa_v21" else 45, color=c)
            ax1.annotate(str(r["method"]), (r["time_s"], r["f1"] * 100.0), fontsize=8, xytext=(4, 3), textcoords="offset points")
        ax1.set_title("Online In-Pipeline Mode (Compress + Train)")
        ax1.set_xlabel("Mean End-to-End Time (s)")
        ax1.set_ylabel("Mean Macro-F1 (%)")
        ax1.grid(True, alpha=0.25)

        if e4_df is not None and not e4_df.empty:
            f32 = e4_df[e4_df["float_dtype"] == "float32"]
            p_off = f32.groupby("budget", as_index=False).agg(
                off_s=("offline_load_plus_train_sec", "mean"),
                full_s=("full_train_sec", "mean"),
                f1_off=("macro_f1_offline", "mean"),
            )
            for _, r in p_off.iterrows():
                ax2.scatter(r["off_s"], r["f1_off"] * 100.0, s=70, color="#0D47A1")
                ax2.annotate(
                    f".nawa {int(round(r['budget'] * 100))}%",
                    (r["off_s"], r["f1_off"] * 100.0),
                    fontsize=8.5,
                    xytext=(4, 3),
                    textcoords="offset points",
                )
            if not p_off.empty and np.isfinite(p_off["full_s"].mean()):
                full_f1 = float(e1[e1["method"] == "full"]["macro_f1"].mean()) * 100.0
                ax2.scatter(float(p_off["full_s"].mean()), full_f1, s=70, color="#B71C1C", marker="D")
                ax2.annotate("Full Train (100%)", (float(p_off["full_s"].mean()), full_f1), fontsize=8.5, xytext=(4, -8), textcoords="offset points")
            ax2.set_title("Offline Distribution Mode (.nawa Load + Train)")
            ax2.set_xlabel("Recipient Load + Train Time (s)")
            ax2.set_ylabel("Mean Macro-F1 (%)")
            ax2.grid(True, alpha=0.25)
        else:
            ax2.axis("off")

        fig.tight_layout()
        p_par = figs_dir / "fig3_pareto_dual_mode.png"
        fig.savefig(p_par, bbox_inches="tight")
        plt.close(fig)
        generated.append(p_par)

    # 4. E3 Intrinsic Quality Bar/Line Plot
    if e3_df is not None and not e3_df.empty:
        fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.8), dpi=300)
        g3 = e3_df.groupby("method", as_index=False).agg(
            flip=("label_flip_rate", "mean"),
            cov=("boundary_coverage", "mean"),
            loss=("loss_rel_error_sup", "mean"),
        )
        for ax, col_k, ttl in zip(
            axes,
            ("flip", "cov", "loss"),
            ("Label-Flip Rate (Lower=Better)", "Boundary Coverage (Higher=Better)", "Sup Logistic Loss Error (Lower=Better)"),
        ):
            colors = ["#0D47A1" if m == "nawa_v21" else "#78909C" for m in g3["method"]]
            ax.barh(g3["method"], g3[col_k], color=colors)
            ax.set_title(ttl, fontsize=9.5, fontweight="bold")
            ax.grid(True, axis="x", alpha=0.25)
        fig.tight_layout()
        p_e3 = figs_dir / "fig4_intrinsic_quality_e3.png"
        fig.savefig(p_e3, bbox_inches="tight")
        plt.close(fig)
        generated.append(p_e3)

    # 5. E6 Scalability Plot
    if e6_df is not None and not e6_df.empty:
        fig, (axn, axd) = plt.subplots(1, 2, figsize=(9.5, 3.8), dpi=300)
        sn = e6_df[e6_df["sweep"] == "vary_n"].sort_values("n_samples")
        sd = e6_df[e6_df["sweep"] == "vary_d"].sort_values("n_features")
        if not sn.empty:
            axn.plot(sn["n_samples"], sn["time_sec"], marker="o", lw=2.0, color="#0D47A1")
            axn.set_title("Compression Time vs Sample Size N")
            axn.set_xlabel("Samples (N)")
            axn.set_ylabel("Time (s)")
            axn.grid(True, alpha=0.25)
        if not sd.empty:
            axd.plot(sd["n_features"], sd["time_sec"], marker="s", lw=2.0, color="#2E7D32")
            axd.set_title("Compression Time vs Dimensionality d")
            axd.set_xlabel("Features (d)")
            axd.set_ylabel("Time (s)")
            axd.grid(True, alpha=0.25)
        fig.tight_layout()
        p_e6 = figs_dir / "fig5_scalability_e6.png"
        fig.savefig(p_e6, bbox_inches="tight")
        plt.close(fig)
        generated.append(p_e6)

    return generated

