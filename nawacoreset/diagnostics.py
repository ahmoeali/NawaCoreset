"""
Intrinsic Coreset Quality & Theoretical Bound Diagnostics (Model-Free).

Implements the four intrinsic E3 metrics plus Theorem 2 empirical verification:
  1. Label-Flip Rate (1-NN in full dataset vs representative's assigned label)
  2. Boundary Coverage (fraction of true top-10% boundary points covered within their enemy margin)
  3. Per-class Weighted RBF-MMD (Maximum Mean Discrepancy)
  4. Logistic Loss Approximation Error: sup_theta |L_full(theta) - L_core(theta)| / L_full(theta)
  5. Mean Quantization Error q_bar (Theorem 2 bound parameter)
"""
from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
from scipy.special import logsumexp
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from ._engine import compute_boundary_scales_and_margins


def compute_label_flip_rate(
    X_full: np.ndarray,
    y_full: np.ndarray,
    X_core: np.ndarray,
    y_core: np.ndarray,
    *,
    standardize: bool = True,
) -> float:
    """
    Fraction of coreset representatives whose 1-NN in `X_full` has a label != `y_core`.
    By Theorem 1, when `label_safe_radius < 0.5` (with exact margins), this equals 0.0.
    """
    if len(X_core) == 0 or len(X_full) == 0:
        return 0.0
    if standardize:
        scaler = StandardScaler()
        Xf = scaler.fit_transform(np.asarray(X_full, dtype=np.float64))
        Xc = scaler.transform(np.asarray(X_core, dtype=np.float64))
    else:
        Xf = np.asarray(X_full, dtype=np.float64)
        Xc = np.asarray(X_core, dtype=np.float64)

    nn = NearestNeighbors(n_neighbors=1, algorithm="auto", n_jobs=-1)
    nn.fit(Xf)
    idx = nn.kneighbors(Xc, return_distance=False)[:, 0]
    nn_labels = np.asarray(y_full)[idx]
    flips = np.mean(nn_labels != np.asarray(y_core))
    return float(flips)


def compute_boundary_coverage(
    X_full: np.ndarray,
    y_full: np.ndarray,
    X_core: np.ndarray,
    y_core: np.ndarray,
    *,
    margins_full: Optional[np.ndarray] = None,
    boundary_quantile: float = 0.10,
    standardize: bool = True,
    seed: int = 42,
) -> Dict[str, float]:
    """
    Evaluate how well `X_core` covers the hardest boundary points of `X_full`
    (bottom `boundary_quantile` of nearest-enemy margin `m_i`).

    A boundary point `x_b` with enemy margin `m_b` is covered if there exists a
    same-class representative `c` in `X_core` with `||x_b - c|| <= m_b` (meaning `x_b`
    is closer to a same-class coreset representative than to any enemy point).
    """
    if len(X_core) == 0 or len(X_full) == 0:
        return {"boundary_coverage": 0.0, "boundary_dist_ratio": float("inf")}

    if standardize:
        scaler = StandardScaler()
        Xf = np.ascontiguousarray(scaler.fit_transform(np.asarray(X_full, dtype=np.float64)), dtype=np.float32)
        Xc = np.ascontiguousarray(scaler.transform(np.asarray(X_core, dtype=np.float64)), dtype=np.float32)
    else:
        Xf = np.ascontiguousarray(X_full, dtype=np.float32)
        Xc = np.ascontiguousarray(X_core, dtype=np.float32)

    classes, y_int = np.unique(y_full, return_inverse=True)
    if len(classes) <= 1:
        return {"boundary_coverage": 1.0, "boundary_dist_ratio": 0.0}

    if margins_full is None:
        _, margins = compute_boundary_scales_and_margins(
            Xf, y_int.astype(np.int32), num_landmarks=16, max_ref_points=6000, seed=seed
        )
    else:
        margins = np.asarray(margins_full, dtype=np.float32)

    # Identify top-10% closest-to-boundary points per class so minority boundaries are represented
    b_indices = []
    for cls_idx in range(len(classes)):
        cls_pos = np.flatnonzero(y_int == cls_idx)
        if len(cls_pos) == 0:
            continue
        k_b = max(1, int(np.ceil(len(cls_pos) * boundary_quantile)))
        cls_m = margins[cls_pos]
        chosen = cls_pos[np.argsort(cls_m)[:k_b]]
        b_indices.append(chosen)
    b_idx = np.concatenate(b_indices)

    covered_flags = []
    ratios = []
    y_core_arr = np.asarray(y_core)
    y_full_arr = np.asarray(y_full)

    for cls in classes:
        sub_b = b_idx[y_full_arr[b_idx] == cls]
        if len(sub_b) == 0:
            continue
        Xc_cls = Xc[y_core_arr == cls]
        if len(Xc_cls) == 0:
            covered_flags.append(np.zeros(len(sub_b), dtype=bool))
            ratios.append(np.full(len(sub_b), 10.0, dtype=np.float64))
            continue
        nn = NearestNeighbors(n_neighbors=1, algorithm="auto", n_jobs=-1)
        nn.fit(Xc_cls)
        dists = nn.kneighbors(Xf[sub_b], return_distance=True)[0][:, 0]
        mb = np.maximum(margins[sub_b], 1e-6)
        covered_flags.append(dists <= mb * 1.0001)
        ratios.append(dists / mb)

    all_cov = np.concatenate(covered_flags) if covered_flags else np.array([1.0])
    all_rat = np.concatenate(ratios) if ratios else np.array([0.0])
    return {
        "boundary_coverage": float(np.mean(all_cov)),
        "boundary_dist_ratio": float(np.median(all_rat)),
    }


def compute_per_class_mmd(
    X_full: np.ndarray,
    y_full: np.ndarray,
    X_core: np.ndarray,
    y_core: np.ndarray,
    weights_core: Optional[np.ndarray] = None,
    *,
    max_samples_per_class: int = 1500,
    standardize: bool = True,
    seed: int = 42,
) -> float:
    """
    Compute macro-averaged per-class RBF-kernel Maximum Mean Discrepancy (MMD)
    between `(X_full, uniform)` and `(X_core, weights_core)`.
    """
    if len(X_core) == 0 or len(X_full) == 0:
        return float("nan")

    rng = np.random.default_rng(seed)
    if standardize:
        scaler = StandardScaler()
        Xf = scaler.fit_transform(np.asarray(X_full, dtype=np.float64))
        Xc = scaler.transform(np.asarray(X_core, dtype=np.float64))
    else:
        Xf = np.asarray(X_full, dtype=np.float64)
        Xc = np.asarray(X_core, dtype=np.float64)

    yf = np.asarray(y_full)
    yc = np.asarray(y_core)
    wc = (
        np.ones(len(Xc), dtype=np.float64)
        if weights_core is None
        else np.asarray(weights_core, dtype=np.float64)
    )

    mmds = []
    for cls in np.unique(yf):
        idx_f = np.flatnonzero(yf == cls)
        idx_c = np.flatnonzero(yc == cls)
        if len(idx_f) == 0 or len(idx_c) == 0:
            continue
        if len(idx_f) > max_samples_per_class:
            idx_f = rng.choice(idx_f, size=max_samples_per_class, replace=False)
        if len(idx_c) > max_samples_per_class:
            idx_c = rng.choice(idx_c, size=max_samples_per_class, replace=False)

        A = Xf[idx_f]
        B = Xc[idx_c]
        w_b = wc[idx_c]
        w_b = w_b / max(float(w_b.sum()), 1e-12)

        # Median heuristic bandwidth on a small subsample
        sub_a = A[: min(256, len(A))]
        d2_sub = np.sum((sub_a[:, None, :] - sub_a[None, :, :]) ** 2, axis=-1)
        pos_d2 = d2_sub[d2_sub > 0]
        gamma = 1.0 / max(float(np.median(pos_d2)) if len(pos_d2) > 0 else float(A.shape[1]), 1e-6)

        aa_sq = np.sum(A * A, axis=1)
        bb_sq = np.sum(B * B, axis=1)
        K_aa = np.exp(-gamma * np.maximum(0.0, aa_sq[:, None] + aa_sq[None, :] - 2.0 * (A @ A.T)))
        K_bb = np.exp(-gamma * np.maximum(0.0, bb_sq[:, None] + bb_sq[None, :] - 2.0 * (B @ B.T)))
        K_ab = np.exp(-gamma * np.maximum(0.0, aa_sq[:, None] + bb_sq[None, :] - 2.0 * (A @ B.T)))

        mmd2 = float(np.mean(K_aa)) + float(w_b @ K_bb @ w_b) - 2.0 * float(np.mean(K_ab @ w_b))
        mmds.append(float(np.sqrt(max(0.0, mmd2))))

    return float(np.mean(mmds)) if mmds else float("nan")


def compute_logistic_loss_approx_error(
    X_full: np.ndarray,
    y_full: np.ndarray,
    X_core: np.ndarray,
    y_core: np.ndarray,
    weights_core: Optional[np.ndarray] = None,
    *,
    n_probes: int = 200,
    max_full_eval: int = 25000,
    standardize: bool = True,
    class_balanced_objective: bool = False,
    seed: int = 42,
) -> Dict[str, float]:
    """
    Evaluate standard coreset relative loss approximation error:
        sup_{theta in Probes} |L_full(theta) - L_core(theta)| / L_full(theta)
    over `n_probes` random parameter vectors `theta`.
    """
    if len(X_core) == 0 or len(X_full) == 0:
        return {"loss_rel_error_sup": float("nan"), "loss_rel_error_mean": float("nan")}

    rng = np.random.default_rng(seed)
    if standardize:
        scaler = StandardScaler()
        Xf = scaler.fit_transform(np.asarray(X_full, dtype=np.float64))
        Xc = scaler.transform(np.asarray(X_core, dtype=np.float64))
    else:
        Xf = np.asarray(X_full, dtype=np.float64)
        Xc = np.asarray(X_core, dtype=np.float64)

    classes, yf_int = np.unique(y_full, return_inverse=True)
    cls_to_i = {c: i for i, c in enumerate(classes)}
    yc_int = np.array([cls_to_i[c] for c in y_core], dtype=np.int64)

    if len(Xf) > max_full_eval:
        sub = rng.choice(len(Xf), size=max_full_eval, replace=False)
        Xf = Xf[sub]
        yf_int = yf_int[sub]

    wc = (
        np.ones(len(Xc), dtype=np.float64)
        if weights_core is None
        else np.asarray(weights_core, dtype=np.float64).copy()
    )
    wf = np.ones(len(Xf), dtype=np.float64)

    if class_balanced_objective:
        for c_i in range(len(classes)):
            mf = yf_int == c_i
            mc = yc_int == c_i
            if np.any(mf):
                wf[mf] = 1.0 / float(np.sum(mf))
            if np.any(mc) and np.sum(wc[mc]) > 0:
                wc[mc] = wc[mc] / float(np.sum(wc[mc]))

    wf /= max(float(wf.sum()), 1e-12)
    wc /= max(float(wc.sum()), 1e-12)

    # Append bias column = 1
    Xf_b = np.hstack([Xf, np.ones((len(Xf), 1), dtype=np.float64)])
    Xc_b = np.hstack([Xc, np.ones((len(Xc), 1), dtype=np.float64)])
    d1 = Xf_b.shape[1]
    n_cls = len(classes)

    rel_errs = np.empty(n_probes, dtype=np.float64)
    abs_errs = np.empty(n_probes, dtype=np.float64)

    if n_cls <= 2:
        # Binary logistic loss: log(1 + exp(-y_pm * (X @ theta)))
        yf_pm = np.where(yf_int == 1, 1.0, -1.0)
        yc_pm = np.where(yc_int == 1, 1.0, -1.0)
        thetas = rng.normal(0.0, 1.0 / np.sqrt(d1), size=(d1, n_probes))
        margins_f = -yf_pm[:, None] * (Xf_b @ thetas)
        margins_c = -yc_pm[:, None] * (Xc_b @ thetas)
        loss_f = wf @ np.logaddexp(0.0, margins_f)
        loss_c = wc @ np.logaddexp(0.0, margins_c)
        abs_errs = np.abs(loss_f - loss_c)
        rel_errs = abs_errs / np.maximum(loss_f, 1e-12)
    else:
        for p in range(n_probes):
            W = rng.normal(0.0, 1.0 / np.sqrt(d1), size=(d1, n_cls))
            logits_f = Xf_b @ W
            logits_c = Xc_b @ W
            nll_f = logsumexp(logits_f, axis=1) - logits_f[np.arange(len(Xf_b)), yf_int]
            nll_c = logsumexp(logits_c, axis=1) - logits_c[np.arange(len(Xc_b)), yc_int]
            lf = float(wf @ nll_f)
            lc = float(wc @ nll_c)
            abs_errs[p] = abs(lf - lc)
            rel_errs[p] = abs_errs[p] / max(lf, 1e-12)

    return {
        "loss_rel_error_sup": float(np.max(rel_errs)),
        "loss_rel_error_mean": float(np.mean(rel_errs)),
        "loss_abs_error_sup": float(np.max(abs_errs)),
    }


def evaluate_coreset_quality(
    X_full: np.ndarray,
    y_full: np.ndarray,
    X_core: np.ndarray,
    y_core: np.ndarray,
    weights_core: Optional[np.ndarray] = None,
    *,
    margins_full: Optional[np.ndarray] = None,
    standardize: bool = True,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Compute the complete E3 suite of model-free coreset intrinsic quality metrics.
    """
    flip = compute_label_flip_rate(X_full, y_full, X_core, y_core, standardize=standardize)
    cov = compute_boundary_coverage(
        X_full, y_full, X_core, y_core, margins_full=margins_full, standardize=standardize, seed=seed
    )
    mmd = compute_per_class_mmd(
        X_full, y_full, X_core, y_core, weights_core=weights_core, standardize=standardize, seed=seed
    )
    loss_err = compute_logistic_loss_approx_error(
        X_full, y_full, X_core, y_core, weights_core=weights_core, standardize=standardize, seed=seed
    )
    return {
        "label_flip_rate": flip,
        **cov,
        "per_class_mmd": mmd,
        **loss_err,
    }

