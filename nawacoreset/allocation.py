"""
Sublinear Per-Class Budget Allocation for Imbalanced Datasets.
"""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np


def allocate_class_budgets(
    y: np.ndarray,
    target_ratio: float,
    *,
    allocation_power: float = 0.72,
    min_per_class: int = 12,
    max_class_retention: float = 0.70,
    v20_compat: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute exact per-class representative quotas `alloc` summing to `total_target`.

    Parameters
    ----------
    y : array-like of shape (N,)
        Class labels (arbitrary integer or string/categorical values).
    target_ratio : float in (0, 1]
        Target overall coreset retention ratio.
    allocation_power : float in [0, 1]
        Exponent `p` in `N_c^p`:
          - `p = 0.0`: balanced equal quota across classes
          - `p = 0.72`: sublinear effective-sample allocation (default)
          - `p = 1.0`: strictly proportional to class frequency
    min_per_class : int
        Minimum representatives for minority classes (capped by `N_c` and `total_target`).
    max_class_retention : float
        Soft upper retention cap per class when `target_ratio < max_class_retention`
        in V2.0 compatibility mode; relaxed automatically via water-filling if needed
        to hit `total_target`.
    v20_compat : bool
        If True, mirrors V2.0 `compress_v2_stratified` allocation formula verbatim
        whenever feasible.

    Returns
    -------
    classes : ndarray of unique class labels
    counts : ndarray of int64 original class counts
    alloc : ndarray of int64 target coreset counts per class
    """
    if not (0.0 < target_ratio <= 1.0):
        raise ValueError(f"target_ratio must be in (0, 1], got {target_ratio}")
    if not (0.0 <= allocation_power <= 1.0):
        raise ValueError(f"allocation_power must be in [0, 1], got {allocation_power}")

    classes, counts = np.unique(y, return_counts=True)
    n_total = int(counts.sum())
    n_classes = len(classes)

    if n_total == 0 or n_classes == 0:
        return classes, counts, np.zeros(0, dtype=np.int64)

    if target_ratio >= 1.0:
        return classes, counts.astype(np.int64), counts.astype(np.int64).copy()

    total_target = max(n_classes, int(round(n_total * float(target_ratio))))
    total_target = min(n_total, total_target)

    if v20_compat:
        raw_alloc = np.power(counts.astype(np.float64), float(allocation_power))
        alloc = np.round(raw_alloc / raw_alloc.sum() * total_target).astype(np.int64)
        max_per_cls = np.maximum(min_per_class, (counts * max_class_retention).astype(np.int64))
        max_per_cls = np.minimum(counts, max_per_cls)
        alloc = np.minimum(alloc, max_per_cls)
        eff_min = min(min_per_class, max(1, total_target // n_classes))
        alloc = np.maximum(alloc, np.minimum(counts, eff_min))
        diff = total_target - int(alloc.sum())
        maj = int(np.argmax(counts))
        if 1 <= alloc[maj] + diff <= counts[maj]:
            alloc[maj] += diff
            return classes, counts.astype(np.int64), alloc

    # Exact water-filling sublinear allocation guaranteeing:
    #   1 <= alloc[c] <= counts[c]  AND  alloc.sum() == total_target
    eff_min = min(int(min_per_class), max(1, total_target // n_classes))
    floors = np.minimum(counts, eff_min).astype(np.int64)

    # If floors exceed total_target (e.g. tiny budget), scale down to 1 per class first
    if floors.sum() > total_target:
        floors = np.ones(n_classes, dtype=np.int64)

    # Soft cap as in V2.0 when budget is small, else full class count
    if target_ratio < max_class_retention:
        caps = np.minimum(
            counts,
            np.maximum(floors, np.ceil(counts * max(target_ratio, max_class_retention)).astype(np.int64)),
        )
        if caps.sum() < total_target:
            caps = counts.astype(np.int64).copy()
    else:
        caps = counts.astype(np.int64).copy()

    weights = np.power(counts.astype(np.float64), float(allocation_power))
    alloc = floors.copy()
    fixed = alloc >= caps

    # Water-filling loop
    for _ in range(n_classes + 4):
        rem = total_target - int(alloc.sum())
        if rem <= 0:
            break
        free = ~fixed
        if not np.any(free):
            # Relax soft caps to hard counts if needed
            caps = counts.astype(np.int64).copy()
            fixed = alloc >= caps
            free = ~fixed
            if not np.any(free):
                break
        w_free = weights[free]
        w_sum = float(w_free.sum())
        if w_sum <= 0.0:
            share = np.full(int(free.sum()), rem / float(free.sum()), dtype=np.float64)
        else:
            share = (w_free / w_sum) * rem

        proposed = alloc[free] + np.floor(share).astype(np.int64)
        over = proposed >= caps[free]
        if np.any(over):
            free_idx = np.flatnonzero(free)
            for idx_local, is_over in enumerate(over):
                if is_over:
                    g_idx = free_idx[idx_local]
                    alloc[g_idx] = caps[g_idx]
                    fixed[g_idx] = True
            continue

        # Distribute integer remainder via largest fractional parts
        frac = share - np.floor(share)
        alloc[free] = proposed
        leftover = total_target - int(alloc.sum())
        if leftover > 0:
            free_idx = np.flatnonzero(free)
            order = np.argsort(-frac, kind="mergesort")
            for ord_i in order:
                if leftover <= 0:
                    break
                g_idx = free_idx[ord_i]
                if alloc[g_idx] < caps[g_idx]:
                    alloc[g_idx] += 1
                    leftover -= 1
        break

    # Final safety adjustment if rounding overshot
    while int(alloc.sum()) > total_target:
        elig = np.flatnonzero(alloc > 1)
        if len(elig) == 0:
            break
        pick = elig[int(np.argmax(alloc[elig]))]
        alloc[pick] -= 1

    return classes, counts.astype(np.int64), alloc


def allocation_summary_dict(
    classes: np.ndarray, counts: np.ndarray, alloc: np.ndarray
) -> Dict[str, Dict[str, int]]:
    return {
        str(cls): {"original": int(cnt), "coreset": int(al)}
        for cls, cnt, al in zip(classes, counts, alloc)
    }

