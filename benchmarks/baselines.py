"""
All 10 Pre-Registered Coreset & Control Baselines (Phase 0-c).

Every selection method shares the exact same per-class budget allocator (`allocate_class_budgets`)
when applicable so comparisons isolate geometric representation quality from class-ratio shifts:
  1. `full`              : Unmodified training split (unit weights)
  2. `full_balanced`     : Full training split with balanced class weights
  3. `random_uniform`    : Uniform random subset (at least 1 per class, unit weights)
  4. `random_rebalanced` : CRITICAL CONTROL — random subset with identical N_c^alpha quotas & weight mode
  5. `boundary_is`       : CRITICAL CONTROL — importance sampling proportional to 1 / s_i
  6. `kmeans_centroids`  : Per-class KMeans / MiniBatchKMeans centroids + cluster-size weights
  7. `kcenter_greedy`    : Per-class Farthest-First k-Center Greedy (Sener & Savarese, ICLR 2018)
  8. `herding`           : Per-class RBF Kernel Herding (Chen et al., 2010)
  9. `nawa_v20`          : Archived NawaCoreset V2.0 prototype preset
  10. `nawa_v21`         : Proposed NawaCoreset V2.1
"""
from __future__ import annotations

import time
from typing import Any, Dict, Optional, Tuple

import numpy as np
from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

from nawacoreset import NawaCoresetV2, allocate_class_budgets, compute_sample_weights
from nawacoreset._engine import compute_boundary_scales_and_margins

ALL_METHODS = (
    "full",
    "full_balanced",
    "random_uniform",
    "random_rebalanced",
    "boundary_is",
    "kmeans_centroids",
    "kcenter_greedy",
    "herding",
    "nawa_v20",
    "nawa_v21",
)


def _voronoi_counts(X_cls: np.ndarray, centers: np.ndarray) -> np.ndarray:
    """Assign each row of `X_cls` to its nearest row in `centers` and return cluster counts."""
    if len(centers) <= 1:
        return np.array([float(len(X_cls))], dtype=np.float32)
    nn = NearestNeighbors(n_neighbors=1, algorithm="auto", n_jobs=-1)
    nn.fit(centers)
    assign = nn.kneighbors(X_cls, return_distance=False)[:, 0]
    counts = np.bincount(assign, minlength=len(centers)).astype(np.float32)
    # Guarantee positive weight for every selected representative
    counts = np.maximum(counts, 1.0)
    counts *= float(len(X_cls)) / float(counts.sum())
    return counts


def _kcenter_greedy_indices(
    X_cls_std: np.ndarray, k: int, rng: np.random.Generator, timeout_sec: float = 90.0
) -> np.ndarray:
    """
    Vectorized O(n * k * d) Farthest-First k-Center Greedy selection within one class.
    For very large classes (n > 40,000), uses a stratified pool cap of 40,000 if needed
    to stay within timeout while preserving spatial support.
    """
    n = len(X_cls_std)
    if k >= n:
        return np.arange(n, dtype=np.int64)

    pool_idx = np.arange(n, dtype=np.int64)
    if n > 40000:
        pool_idx = np.sort(rng.choice(n, size=40000, replace=False))
    Xp = X_cls_std[pool_idx]
    m = len(Xp)
    k_eff = min(k, m)

    selected = np.empty(k_eff, dtype=np.int64)
    first = int(rng.integers(0, m))
    selected[0] = first

    min_sq_dist = np.sum((Xp - Xp[first]) ** 2, axis=1)
    t0 = time.perf_counter()

    for step in range(1, k_eff):
        if (step & 63) == 0 and (time.perf_counter() - t0) > timeout_sec:
            # Fill remaining slots cleanly via farthest current candidates without further updates
            rem_needed = k_eff - step
            min_sq_dist[selected[:step]] = -1.0
            rest = np.argpartition(-min_sq_dist, rem_needed - 1)[:rem_needed]
            selected[step:] = rest
            break
        nxt = int(np.argmax(min_sq_dist))
        selected[step] = nxt
        min_sq_dist[nxt] = 0.0
        sq_d = np.sum((Xp - Xp[nxt]) ** 2, axis=1)
        np.minimum(min_sq_dist, sq_d, out=min_sq_dist)

    return pool_idx[selected]


def _kernel_herding_indices(
    X_cls_std: np.ndarray, k: int, rng: np.random.Generator, timeout_sec: float = 90.0
) -> np.ndarray:
    """
    RBF Kernel Herding (Chen et al., 2010) in RKHS:
      x_{t+1} = argmax_{x in Pool} [ mu_K(x) - (1 / (t + 1)) sum_{j=1}^t K(x, x_j) ]
    Uses chunked mean-embedding computation so memory stays O(n) even for large classes.
    """
    n, d = X_cls_std.shape
    if k >= n:
        return np.arange(n, dtype=np.int64)

    pool_idx = np.arange(n, dtype=np.int64)
    if n > 20000:
        pool_idx = np.sort(rng.choice(n, size=20000, replace=False))
    Xp = X_cls_std[pool_idx].astype(np.float32)
    m = len(Xp)
    k_eff = min(k, m)

    # Median heuristic RBF bandwidth on up to 512 points
    sub = Xp[rng.choice(m, size=min(512, m), replace=False)]
    d2_sub = np.sum((sub[:, None, :] - sub[None, :, :]) ** 2, axis=-1)
    pos = d2_sub[d2_sub > 0]
    gamma = 1.0 / max(float(np.median(pos)) if len(pos) > 0 else float(d), 1e-5)

    # Compute mean kernel similarity mu_K(x_i) = (1 / ref_m) sum_r K(x_i, x_r) in chunks
    ref = Xp if m <= 4000 else Xp[rng.choice(m, size=4000, replace=False)]
    xp_sq = np.sum(Xp * Xp, axis=1)
    ref_sq = np.sum(ref * ref, axis=1)
    mu_k = np.zeros(m, dtype=np.float32)
    chunk = 1024
    for s in range(0, m, chunk):
        e = min(m, s + chunk)
        d2 = np.maximum(0.0, xp_sq[s:e, None] + ref_sq[None, :] - 2.0 * (Xp[s:e] @ ref.T))
        mu_k[s:e] = np.mean(np.exp(-gamma * d2), axis=1)

    running_k_sum = np.zeros(m, dtype=np.float32)
    chosen_mask = np.zeros(m, dtype=bool)
    selected = np.empty(k_eff, dtype=np.int64)
    t0 = time.perf_counter()

    for t in range(k_eff):
        if (t & 63) == 0 and t > 0 and (time.perf_counter() - t0) > timeout_sec:
            rem = k_eff - t
            scores = mu_k - running_k_sum / float(t + 1)
            scores[chosen_mask] = -1e30
            rest = np.argpartition(-scores, rem - 1)[:rem]
            selected[t:] = rest
            break
        scores = mu_k - running_k_sum / float(t + 1)
        scores[chosen_mask] = -1e30
        pick = int(np.argmax(scores))
        selected[t] = pick
        chosen_mask[pick] = True
        d2_pick = np.maximum(0.0, xp_sq + xp_sq[pick] - 2.0 * (Xp @ Xp[pick]))
        running_k_sum += np.exp(-gamma * d2_pick)

    return pool_idx[selected]


def run_selection_method(
    method: str,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    budget: float,
    *,
    seed: int = 42,
    nawa_v21_params: Optional[Dict[str, Any]] = None,
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], Dict[str, Any]]:
    """
    Execute coreset/baseline `method` on `(X_tr, y_tr)` at retention ratio `budget`.

    Returns
    -------
    X_out : ndarray (K, d) float32 in original `X_tr` scale
    y_out : ndarray (K,)
    sample_weight : ndarray (K,) float32 or None
    info : dict with `compress_time_sec`, `raw_counts`, `n_coreset`, etc.
    """
    if method not in ALL_METHODS:
        raise ValueError(f"Unknown method={method!r}. Expected one of {ALL_METHODS}")

    X_orig = np.ascontiguousarray(X_tr, dtype=np.float32)
    y_orig = np.asarray(y_tr)
    n_samples = len(X_orig)
    v21_cfg = dict(nawa_v21_params or {})
    alloc_power = float(v21_cfg.get("allocation_power", 0.72))
    weight_mode = str(v21_cfg.get("weight_mode", "adaptive_log"))
    gamma_0 = float(v21_cfg.get("gamma_0", 0.50))
    r_0 = float(v21_cfg.get("r_0", 0.05))
    min_scale = float(v21_cfg.get("min_scale", 0.10))

    t0 = time.perf_counter()

    # 1. Full Unweighted
    if method == "full":
        dt = time.perf_counter() - t0
        return (
            X_orig,
            y_orig,
            None,
            {
                "compress_time_sec": dt,
                "n_coreset": n_samples,
                "raw_counts": np.ones(n_samples, dtype=np.float32),
            },
        )

    # 2. Full Balanced (class_weight='balanced' equivalent across all models)
    if method == "full_balanced":
        w_bal = compute_sample_weight("balanced", y_orig).astype(np.float32)
        dt = time.perf_counter() - t0
        return (
            X_orig,
            y_orig,
            w_bal,
            {
                "compress_time_sec": dt,
                "n_coreset": n_samples,
                "raw_counts": np.ones(n_samples, dtype=np.float32),
            },
        )

    # 9. Archived NawaCoreset V2.0
    if method == "nawa_v20":
        sel = NawaCoresetV2.v20_preset(
            target_ratio=budget, standardize=True, random_state=seed
        ).fit(X_orig, y_orig)
        dt = time.perf_counter() - t0
        return (
            sel.X_,
            sel.y_,
            sel.sample_weight_,
            {
                "compress_time_sec": dt,
                "n_coreset": int(len(sel.X_)),
                "raw_counts": sel.raw_counts_,
                "selector": sel,
            },
        )

    # 10. Proposed NawaCoreset V2.1
    if method == "nawa_v21":
        cfg = dict(
            target_ratio=budget,
            min_scale=min_scale,
            scale_power=float(v21_cfg.get("scale_power", 2.0)),
            allocation_power=alloc_power,
            weight_mode=weight_mode,
            gamma_0=gamma_0,
            r_0=r_0,
            output=str(v21_cfg.get("output", "centroid")),
            label_safe_radius=v21_cfg.get("label_safe_radius", 0.45),
            num_landmarks=int(v21_cfg.get("num_landmarks", 16)),
            principal_projection=bool(v21_cfg.get("principal_projection", True)),
            post_block_merge=bool(v21_cfg.get("post_block_merge", True)),
            anchor_only_scale=bool(v21_cfg.get("anchor_only_scale", False)),
            boundary_aware=bool(v21_cfg.get("boundary_aware", True)),
            standardize=True,
            random_state=seed,
        )
        sel = NawaCoresetV2(**cfg).fit(X_orig, y_orig)
        dt = time.perf_counter() - t0
        return (
            sel.X_,
            sel.y_,
            sel.sample_weight_,
            {
                "compress_time_sec": dt,
                "n_coreset": int(len(sel.X_)),
                "raw_counts": sel.raw_counts_,
                "selector": sel,
            },
        )

    rng = np.random.default_rng(seed)
    classes, y_int = np.unique(y_orig, return_inverse=True)
    total_k = max(len(classes), int(round(n_samples * float(budget))))
    total_k = min(n_samples, total_k)

    # 3. Random-Uniform (matched total_k, at least 1 per class, unit weights)
    if method == "random_uniform":
        chosen = []
        for c_i in range(len(classes)):
            idx_c = np.flatnonzero(y_int == c_i)
            if len(idx_c) > 0:
                chosen.append(int(rng.choice(idx_c)))
        chosen_arr = np.array(chosen, dtype=np.int64)
        mask_rem = np.ones(n_samples, dtype=bool)
        mask_rem[chosen_arr] = False
        rem_pool = np.flatnonzero(mask_rem)
        need = max(0, min(len(rem_pool), total_k - len(chosen_arr)))
        if need > 0:
            extra = rng.choice(rem_pool, size=need, replace=False)
            sel_idx = np.concatenate([chosen_arr, extra])
        else:
            sel_idx = chosen_arr
        sel_idx = rng.permutation(sel_idx)
        dt = time.perf_counter() - t0
        raw_c = np.full(len(sel_idx), float(n_samples) / max(1, len(sel_idx)), dtype=np.float32)
        return (
            X_orig[sel_idx],
            y_orig[sel_idx],
            None,
            {
                "compress_time_sec": dt,
                "n_coreset": int(len(sel_idx)),
                "raw_counts": raw_c,
            },
        )

    # All remaining methods share the exact sublinear per-class budget `alloc`
    alloc_cls, orig_counts, target_alloc = allocate_class_budgets(
        y_int, budget, allocation_power=alloc_power
    )

    scaler = StandardScaler()
    X_std = np.ascontiguousarray(scaler.fit_transform(X_orig.astype(np.float64)), dtype=np.float32)

    # Precompute boundary scales s_i only if needed (boundary_is)
    if method == "boundary_is":
        s_all, _ = compute_boundary_scales_and_margins(
            X_std, y_int.astype(np.int32), min_scale=min_scale, num_landmarks=16, seed=seed
        )
    else:
        s_all = None

    X_list, y_list, raw_w_list = [], [], []

    for c_int, k_c, n_c in zip(alloc_cls, target_alloc, orig_counts):
        idx_c = np.flatnonzero(y_int == c_int)
        cls_label = classes[int(c_int)]
        k_eff = min(int(k_c), int(n_c))

        if k_eff >= n_c:
            X_sub = X_orig[idx_c]
            raw_w = np.ones(n_c, dtype=np.float32)
        elif method == "random_rebalanced":
            pick = rng.choice(idx_c, size=k_eff, replace=False)
            X_sub = X_orig[pick]
            # Voronoi counts in standardized space so weight distribution is realistic, or uniform N_c / k_eff
            raw_w = np.full(k_eff, float(n_c) / float(k_eff), dtype=np.float32)
        elif method == "boundary_is":
            assert s_all is not None
            sc = np.maximum(s_all[idx_c], 1e-4).astype(np.float64)
            probs = (1.0 / sc)
            probs /= probs.sum()
            pick_local = rng.choice(len(idx_c), size=k_eff, replace=False, p=probs)
            X_sub = X_orig[idx_c[pick_local]]
            # Self-normalized Horvitz-Thompson / importance weights summing to n_c
            iw = 1.0 / np.maximum(probs[pick_local], 1e-12)
            iw = iw * (float(n_c) / float(iw.sum()))
            raw_w = iw.astype(np.float32)
        elif method == "kmeans_centroids":
            Xc_std = X_std[idx_c]
            if n_c > 4000 or k_eff > 250:
                km = MiniBatchKMeans(
                    n_clusters=k_eff,
                    batch_size=min(2048, max(256, k_eff * 4)),
                    n_init=3,
                    max_iter=100,
                    random_state=seed,
                )
            else:
                km = KMeans(n_clusters=k_eff, n_init=3, max_iter=100, random_state=seed)
            labels_km = km.fit_predict(Xc_std)
            cnts = np.bincount(labels_km, minlength=k_eff).astype(np.float32)
            non_empty = cnts > 0
            centers_std = km.cluster_centers_[non_empty]
            X_sub = scaler.inverse_transform(centers_std.astype(np.float64)).astype(np.float32)
            raw_w = cnts[non_empty]
        elif method == "kcenter_greedy":
            Xc_std = X_std[idx_c]
            sel_local = _kcenter_greedy_indices(Xc_std, k_eff, rng)
            X_sub = X_orig[idx_c[sel_local]]
            raw_w = _voronoi_counts(Xc_std, Xc_std[sel_local])
        elif method == "herding":
            Xc_std = X_std[idx_c]
            sel_local = _kernel_herding_indices(Xc_std, k_eff, rng)
            X_sub = X_orig[idx_c[sel_local]]
            raw_w = _voronoi_counts(Xc_std, Xc_std[sel_local])
        else:
            raise AssertionError(f"Unhandled method {method}")

        X_list.append(X_sub.astype(np.float32))
        y_list.append(np.full(len(X_sub), cls_label, dtype=y_orig.dtype))
        raw_w_list.append(raw_w.astype(np.float32))

    X_cat = np.vstack(X_list).astype(np.float32)
    y_cat = np.concatenate(y_list)
    raw_cat = np.concatenate(raw_w_list).astype(np.float32)

    perm = rng.permutation(len(X_cat))
    X_out = X_cat[perm]
    y_out = y_cat[perm]
    raw_out = raw_cat[perm]

    w_out = compute_sample_weights(
        raw_out,
        y_out,
        weight_mode=weight_mode,
        target_ratio=budget,
        gamma_0=gamma_0,
        r_0=r_0,
    )
    dt = time.perf_counter() - t0
    return (
        X_out,
        y_out,
        w_out,
        {
            "compress_time_sec": dt,
            "n_coreset": int(len(X_out)),
            "raw_counts": raw_out,
        },
    )

