"""Unit tests for the C++/OpenMP NawaCoreset V2.1 engine (`fast_compressor_core`)."""
from __future__ import annotations

import numpy as np

from nawacoreset._engine import (
    HAS_CPP_ENGINE,
    compress_class_subset,
    compute_boundary_scales_and_margins,
    get_cpp_module,
)


def test_cpp_engine_loaded_and_v21_symbols_present():
    assert HAS_CPP_ENGINE is True
    fcc = get_cpp_module()
    assert hasattr(fcc.FastCompressor, "compute_boundary_scales")
    assert hasattr(fcc.FastCompressor, "compute_boundary_scales_ex")
    assert hasattr(fcc.FastCompressor, "compress")
    assert hasattr(fcc.FastCompressor, "compress_detailed")


def test_concentric_rings_multi_landmark_boundary_detection():
    """
    Gap 3 Regression Test:
    Class 1 is an inner ring at radius ~ 1.0 (centroid ~ 0,0).
    Class 0 has a nearby boundary ring at radius ~ 1.25 AND a distant shell at radius ~ 6.0
    (overall centroid of Class 0 is ALSO ~ 0,0!).
    Multi-landmark sampling (M=16) must detect that the r=1.25 ring is near the boundary
    (median s_i < 0.30) whereas the r=6.0 shell is deep interior (s_i == 1.0).
    """
    rng = np.random.default_rng(123)
    n_inner = 400
    n_near_outer = 300
    n_far_outer = 500

    ang1 = rng.uniform(0, 2 * np.pi, n_inner)
    r1 = 1.0 + rng.normal(0, 0.03, n_inner)
    X_c1 = np.column_stack([r1 * np.cos(ang1), r1 * np.sin(ang1)])

    ang0_near = rng.uniform(0, 2 * np.pi, n_near_outer)
    r0_near = 1.22 + rng.normal(0, 0.03, n_near_outer)
    X_c0_near = np.column_stack([r0_near * np.cos(ang0_near), r0_near * np.sin(ang0_near)])

    ang0_far = rng.uniform(0, 2 * np.pi, n_far_outer)
    r0_far = 6.0 + rng.normal(0, 0.10, n_far_outer)
    X_c0_far = np.column_stack([r0_far * np.cos(ang0_far), r0_far * np.sin(ang0_far)])

    X = np.vstack([X_c1, X_c0_near, X_c0_far]).astype(np.float32)
    y = np.concatenate([
        np.ones(n_inner, dtype=np.int32),
        np.zeros(n_near_outer + n_far_outer, dtype=np.int32),
    ])

    scales, margins = compute_boundary_scales_and_margins(
        X, y, min_scale=0.10, max_ref_points=500, num_landmarks=16, scale_power=2.0, seed=42
    )
    near_outer_scales = scales[n_inner : n_inner + n_near_outer]
    far_outer_scales = scales[n_inner + n_near_outer :]

    assert float(np.median(near_outer_scales)) < 0.30
    assert float(np.median(far_outer_scales)) > 0.90
    assert np.all(margins > 0.0)


def test_large_block_principal_projection_and_consolidation():
    """
    Gap 2 Regression Test:
    When rows > 7500, spatial blocking engages. Verify `principal_projection=True`
    and `post_block_merge=True` hit target_k accurately and conserve 100% of raw weight mass.
    """
    rng = np.random.default_rng(7)
    n = 9000
    d = 12
    X = rng.normal(0.0, 1.0, size=(n, d)).astype(np.float32)
    X[:, 3] *= 10.0  # Dominant variance along non-first axis
    scales = rng.uniform(0.15, 1.0, size=n).astype(np.float32)

    target_k = 900
    res = compress_class_subset(
        X,
        target_k=target_k,
        scales=scales,
        principal_projection=True,
        post_block_merge=True,
        seed=42,
    )
    k_out = len(res["centroids"])
    assert abs(k_out - target_k) <= max(5, int(0.01 * n))
    assert np.isclose(float(np.sum(res["weights"])), float(n), rtol=1e-5)
    assert np.all((res["anchor_indices"] >= 0) & (res["anchor_indices"] < n))


def test_engine_determinism():
    rng = np.random.default_rng(99)
    X = rng.normal(size=(1200, 16)).astype(np.float32)
    y = (X[:, 0] + 0.5 * X[:, 1] > 0.8).astype(np.int32)

    s1, m1 = compute_boundary_scales_and_margins(X, y, num_landmarks=16, seed=17)
    s2, m2 = compute_boundary_scales_and_margins(X, y, num_landmarks=16, seed=17)
    assert np.array_equal(s1, s2)
    assert np.array_equal(m1, m2)

    r1 = compress_class_subset(X[y == 0], 120, scales=s1[y == 0], margins=m1[y == 0], seed=17)
    r2 = compress_class_subset(X[y == 0], 120, scales=s2[y == 0], margins=m2[y == 0], seed=17)
    assert np.array_equal(r1["centroids"], r2["centroids"])
    assert np.array_equal(r1["weights"], r2["weights"])
    assert np.array_equal(r1["anchor_indices"], r2["anchor_indices"])

