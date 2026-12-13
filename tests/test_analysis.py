"""Unit tests for the Phase 4 statistical analysis pipeline (`analysis/stats.py`)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from analysis.stats import (
    bootstrap_ci_95,
    cliffs_delta_paired,
    compute_friedman_nemenyi,
    compute_pairwise_wilcoxon,
    holm_adjust,
)


def test_holm_step_down_monotonicity_and_bounds():
    raw = [0.001, 0.02, 0.015, 0.40]
    adj = holm_adjust(raw)
    assert len(adj) == 4
    assert all(0.0 <= p <= 1.0 for p in adj)
    # Smallest p (0.001) multiplied by 4 = 0.004
    assert np.isclose(adj[0], 0.004)
    # 0.015 * 3 = 0.045; 0.02 * 2 = 0.04 -> step-down max enforces >= 0.045
    assert np.isclose(adj[2], 0.045)
    assert np.isclose(adj[1], 0.045)


def test_cliffs_delta_and_bootstrap_ci():
    x = np.array([0.90, 0.92, 0.91, 0.93, 0.94])
    y = np.array([0.80, 0.82, 0.81, 0.83, 0.84])
    assert np.isclose(cliffs_delta_paired(x, y), 1.0)
    assert np.isclose(cliffs_delta_paired(y, x), -1.0)
    assert np.isclose(cliffs_delta_paired(x, x), 0.0)

    lo, hi = bootstrap_ci_95(x - y, n_boot=500, seed=42)
    assert 0.08 <= lo <= hi <= 0.12


def test_wilcoxon_and_friedman_nemenyi_on_synthetic_table():
    rows = []
    rng = np.random.default_rng(42)
    for ds in ("d1", "d2", "d3"):
        for b in (0.05, 0.10):
            for mdl in ("logreg", "rf"):
                base = rng.uniform(0.70, 0.80)
                rows.append({"dataset": ds, "budget": b, "model": mdl, "fold": 0, "method": "nawa_v21", "macro_f1": base + 0.06, "skipped": False})
                rows.append({"dataset": ds, "budget": b, "model": mdl, "fold": 0, "method": "random_rebalanced", "macro_f1": base + 0.01, "skipped": False})
                rows.append({"dataset": ds, "budget": b, "model": mdl, "fold": 0, "method": "random_uniform", "macro_f1": base - 0.03, "skipped": False})
    df = pd.DataFrame(rows)

    pw = compute_pairwise_wilcoxon(df, metric="macro_f1", target_method="nawa_v21")
    assert len(pw) == 2
    assert bool(pw["significant_0_05"].all())

    fr = compute_friedman_nemenyi(df, metric="macro_f1")
    assert fr["n_blocks"] == 12
    assert fr["p_friedman"] < 0.01
    assert fr["avg_ranks"]["nawa_v21"] == 1.0

