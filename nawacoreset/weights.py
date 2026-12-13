"""
Sample Weight Transformations for Coreset Training.

Supports:
  - "none": uniform unit weights (w = 1.0)
  - "raw": exact cardinality counts (sum_k w_k = N_c; satisfies Theorem 2)
  - "log": V2.0 within-class logarithmic normalization:
        w_k' = 1 + gamma_0 * ln(1 + w_k / mean(w_c))
  - "adaptive_log": V2.1 budget-adaptive logarithmic tempering (solves Gap 1 / RF bootstrap collapse):
        w_k' = 1 + gamma(r) * ln(1 + w_k / median(w_c))
        gamma(r) = gamma_0 * min(1, r / r_0)
"""
from __future__ import annotations

import numpy as np

VALID_WEIGHT_MODES = ("none", "raw", "log", "adaptive_log")


def compute_sample_weights(
    raw_counts: np.ndarray,
    y_core: np.ndarray,
    *,
    weight_mode: str = "adaptive_log",
    target_ratio: float = 0.10,
    gamma_0: float = 0.50,
    r_0: float = 0.05,
) -> np.ndarray:
    """
    Transform raw cluster counts `raw_counts` into downstream training `sample_weight`.
    """
    if weight_mode not in VALID_WEIGHT_MODES:
        raise ValueError(
            f"Unknown weight_mode={weight_mode!r}. Expected one of {VALID_WEIGHT_MODES}."
        )

    counts = np.asarray(raw_counts, dtype=np.float64)
    n_out = len(counts)
    if n_out == 0:
        return np.empty(0, dtype=np.float32)

    if weight_mode == "none":
        return np.ones(n_out, dtype=np.float32)

    if weight_mode == "raw":
        return counts.astype(np.float32)

    y_arr = np.asarray(y_core)
    out = np.ones(n_out, dtype=np.float64)

    if weight_mode == "log":
        for cls in np.unique(y_arr):
            mask = y_arr == cls
            wc = counts[mask]
            denom = max(float(np.mean(wc)), 1e-6)
            out[mask] = 1.0 + float(gamma_0) * np.log1p(wc / denom)
        return out.astype(np.float32)

    # weight_mode == "adaptive_log"
    eff_r0 = max(float(r_0), 1e-6)
    gamma_r = float(gamma_0) * min(1.0, max(0.0, float(target_ratio)) / eff_r0)
    for cls in np.unique(y_arr):
        mask = y_arr == cls
        wc = counts[mask]
        med = max(float(np.median(wc)), 1e-6)
        out[mask] = 1.0 + gamma_r * np.log1p(wc / med)
    return out.astype(np.float32)

