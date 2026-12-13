"""Mathematical property, theoretical bound (Theorems 1 & 2), and edge-case tests."""
from __future__ import annotations

import numpy as np
import pytest
from sklearn.datasets import make_classification, make_moons

from nawacoreset import (
    NawaCoresetV2,
    compute_label_flip_rate,
    compute_logistic_loss_approx_error,
)


@pytest.mark.parametrize("ratio", [0.02, 0.05, 0.10, 0.25])
def test_budget_accuracy_and_mass_conservation(ratio: float):
    X, y = make_classification(
        n_samples=2500,
        n_features=20,
        n_informative=12,
        n_classes=3,
        weights=[0.75, 0.20, 0.05],
        random_state=42,
    )
    sel = NawaCoresetV2(target_ratio=ratio, random_state=42).fit(X, y)
    expected_n = round(len(X) * ratio)
    # Coreset size matches target budget within +/- 1% of dataset size
    assert abs(len(sel.X_) - expected_n) <= max(5, int(0.01 * len(X)))

    # Exact raw statistical mass conservation per class
    for cls in np.unique(y):
        orig_cnt = int(np.sum(y == cls))
        raw_sum = float(np.sum(sel.raw_counts_[sel.y_ == cls]))
        assert np.isclose(raw_sum, orig_cnt, atol=1e-3)


def test_theorem_1_zero_label_flip_on_nonconvex_geometry():
    """
    Empirical verification of Theorem 1:
    On noisy interleaving moons + concentric ring, `label_safe_radius=0.45` guarantees
    1-NN Label-Flip Rate == 0.0 even under aggressive compression (3% budget).
    """
    rng = np.random.default_rng(2026)
    X_moons, y_moons = make_moons(n_samples=1600, noise=0.14, random_state=2026)
    # Add an inner island of class 1 surrounded by class 0 to stress non-convex centroid drift
    ang = rng.uniform(0, 2 * np.pi, 400)
    ring0 = np.column_stack([2.5 + 0.6 * np.cos(ang), 0.5 + 0.6 * np.sin(ang)])
    island1 = rng.normal(loc=[2.5, 0.5], scale=0.12, size=(120, 2))

    X = np.vstack([X_moons, ring0, island1]).astype(np.float32)
    y = np.concatenate([y_moons, np.zeros(400, dtype=int), np.ones(120, dtype=int)])

    for ratio in (0.02, 0.05, 0.10):
        sel = NawaCoresetV2(
            target_ratio=ratio,
            label_safe_radius=0.45,
            standardize=True,
            random_state=42,
        ).fit(X, y)
        flip_rate = compute_label_flip_rate(X, y, sel.X_, sel.y_, standardize=True)
        assert flip_rate == 0.0, f"Expected 0.0 label flip rate at ratio={ratio}, got {flip_rate}"


def test_theorem_2_linear_loss_bound_holds_empirically():
    """
    Empirical verification of Theorem 2:
    With proportional class quotas (`allocation_power=1.0`) and exact raw counts (`weight_mode="raw"`),
    for logistic loss (1-Lipschitz in margin), |L_full(w) - L_core(w)| <= ||w|| * q_bar
    for every parameter vector w (with zero bias or standardized features).
    """
    rng = np.random.default_rng(11)
    X = rng.normal(0.0, 1.0, size=(1000, 8)).astype(np.float64)
    # Pre-standardize so geometry space == evaluation space
    X = (X - X.mean(axis=0)) / X.std(axis=0)
    y = (X[:, 0] - 0.8 * X[:, 1] + rng.normal(0, 0.3, 1000) > 0.5).astype(np.int32)

    sel = NawaCoresetV2(
        target_ratio=0.15,
        allocation_power=1.0,
        weight_mode="raw",
        standardize=False,
        random_state=11,
    ).fit(X, y)

    q_bar = sel.diagnostics_["mean_quantization_error_std"]
    assert q_bar > 0.0

    # Probe 100 random weight vectors theta in R^d (no bias term so ||x_j - mu_k|| applies directly)
    y_f_pm = np.where(y == 1, 1.0, -1.0)
    y_c_pm = np.where(sel.y_ == 1, 1.0, -1.0)
    w_c = sel.raw_counts_.astype(np.float64) / float(len(X))

    thetas = rng.normal(0.0, 1.0, size=(8, 100))
    for k in range(thetas.shape[1]):
        th = thetas[:, k]
        th_norm = float(np.linalg.norm(th))
        lf = float(np.mean(np.logaddexp(0.0, -y_f_pm * (X @ th))))
        lc = float(np.sum(w_c * np.logaddexp(0.0, -y_c_pm * (sel.X_.astype(np.float64) @ th))))
        assert abs(lf - lc) <= th_norm * q_bar + 1e-4

    # Also check diagnostic helper runs cleanly
    err_stats = compute_logistic_loss_approx_error(X, y, sel.X_, sel.y_, sel.raw_counts_, n_probes=50)
    assert err_stats["loss_rel_error_sup"] < 0.25


def test_original_feature_scale_preserved_under_internal_standardization():
    rng = np.random.default_rng(55)
    f0 = rng.uniform(1000.0, 5000.0, size=600)
    f1 = rng.uniform(-0.004, 0.004, size=600)
    X = np.column_stack([f0, f1]).astype(np.float32)
    y = ((f0 > 3000.0) ^ (f1 > 0.0)).astype(np.int32)

    sel = NawaCoresetV2(target_ratio=0.10, standardize=True, output="centroid").fit(X, y)
    assert float(sel.X_[:, 0].min()) >= 1000.0 - 1e-2
    assert float(sel.X_[:, 0].max()) <= 5000.0 + 1e-2
    assert float(sel.X_[:, 1].min()) >= -0.004 - 1e-5
    assert float(sel.X_[:, 1].max()) <= 0.004 + 1e-5

    sel_med = NawaCoresetV2(target_ratio=0.10, standardize=True, output="medoid").fit(X, y)
    assert np.array_equal(sel_med.X_, X[sel_med.anchor_indices_])


def test_edge_cases_singleton_duplicates_outliers_dims_strings():
    rng = np.random.default_rng(77)

    # 1. Singleton minority class (n=1) + string labels
    X_s = rng.normal(size=(200, 6)).astype(np.float32)
    y_s = np.array(["majority"] * 199 + ["singleton_rare"])
    sel_s = NawaCoresetV2(target_ratio=0.10).fit(X_s, y_s)
    assert np.sum(sel_s.y_ == "singleton_rare") == 1
    assert np.isclose(float(sel_s.raw_counts_[sel_s.y_ == "singleton_rare"][0]), 1.0)

    # 2. Exact duplicate points + extreme outlier
    X_dup = np.vstack([
        np.zeros((150, 4), dtype=np.float32),
        np.ones((150, 4), dtype=np.float32),
        np.array([[1e5, -1e5, 1e5, -1e5]], dtype=np.float32),
    ])
    y_dup = np.array([0] * 150 + [1] * 151, dtype=np.int32)
    sel_dup = NawaCoresetV2(target_ratio=0.10, label_safe_radius=0.45).fit(X_dup, y_dup)
    assert np.all(np.isfinite(sel_dup.X_))
    assert np.isclose(float(np.sum(sel_dup.raw_counts_)), len(X_dup))

    # 3. 1D features (d=1)
    X_1d = rng.normal(size=(300, 1)).astype(np.float32)
    y_1d = (X_1d[:, 0] > 0.5).astype(np.int32)
    sel_1d = NawaCoresetV2(target_ratio=0.10).fit(X_1d, y_1d)
    assert sel_1d.X_.shape[1] == 1

    # 4. High dimensionality (d=512)
    X_hd = rng.normal(size=(240, 512)).astype(np.float32)
    y_hd = (X_hd[:, 0] > 0.0).astype(np.int32)
    sel_hd = NawaCoresetV2(target_ratio=0.15).fit(X_hd, y_hd)
    assert sel_hd.X_.shape[1] == 512
    assert np.isclose(float(np.sum(sel_hd.raw_counts_)), 240.0)

