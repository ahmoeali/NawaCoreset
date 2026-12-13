"""
Low-level bridge to the C++/OpenMP `fast_compressor_core` extension.
Handles Windows MinGW/DLL path resolution cleanly and provides a pure-NumPy
fallback if the compiled extension has not been built yet.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

_PKG_DIR = Path(__file__).resolve().parent
_ROOT_DIR = _PKG_DIR.parent


def _prepare_dll_paths() -> None:
    if str(_ROOT_DIR) not in sys.path:
        sys.path.insert(0, str(_ROOT_DIR))
    if os.name == "nt":
        candidates = [
            str(_ROOT_DIR),
            str(_PKG_DIR),
            r"C:\msys64\mingw64\bin",
        ]
        for dll_dir in candidates:
            if os.path.isdir(dll_dir):
                try:
                    os.add_dll_directory(dll_dir)
                except Exception:
                    pass


_prepare_dll_paths()

try:
    import fast_compressor_core as _fcc  # type: ignore

    HAS_CPP_ENGINE: bool = True
except ImportError:
    _fcc = None
    HAS_CPP_ENGINE = False


def get_cpp_module():
    """Return the compiled `fast_compressor_core` module, or raise ImportError."""
    global _fcc, HAS_CPP_ENGINE
    if _fcc is None:
        _prepare_dll_paths()
        import fast_compressor_core as mod  # type: ignore

        _fcc = mod
        HAS_CPP_ENGINE = True
    return _fcc


def compute_boundary_scales_and_margins(
    X: np.ndarray,
    y_int: np.ndarray,
    *,
    min_scale: float = 0.10,
    max_ref_points: int = 6000,
    num_landmarks: int = 16,
    scale_power: float = 2.0,
    seed: int = 42,
    v20_compat: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute per-point boundary protection scales `s_i` in `[min_scale, 1.0]`
    and approximate nearest-enemy margins `m_i`.
    """
    X_c = np.ascontiguousarray(X, dtype=np.float32)
    y_c = np.ascontiguousarray(y_int, dtype=np.int32)
    n = len(X_c)
    if n == 0:
        return np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float32)
    classes = np.unique(y_c)
    if len(classes) <= 1:
        return np.ones(n, dtype=np.float32), np.zeros(n, dtype=np.float32)

    fcc = get_cpp_module()
    if v20_compat and num_landmarks == 1 and abs(scale_power - 2.0) < 1e-6:
        # Call exact V2.0 entry point for Scales, plus ex for Margins
        scales, margins = fcc.FastCompressor.compute_boundary_scales_ex(
            X_c,
            y_c,
            min_scale=float(min_scale),
            max_ref_points=int(max_ref_points),
            num_landmarks=1,
            scale_power=2.0,
            seed=int(seed),
        )
        return scales, margins

    scales, margins = fcc.FastCompressor.compute_boundary_scales_ex(
        X_c,
        y_c,
        min_scale=float(min_scale),
        max_ref_points=int(max_ref_points),
        num_landmarks=max(1, int(num_landmarks)),
        scale_power=float(scale_power),
        seed=int(seed),
    )
    return scales, margins


def compress_class_subset(
    X_cls: np.ndarray,
    target_k: int,
    *,
    scales: Optional[np.ndarray] = None,
    margins: Optional[np.ndarray] = None,
    strategy: str = "exact",
    target_bucket_size: int = 64,
    label_safe_radius: float = 0.0,
    principal_projection: bool = True,
    post_block_merge: bool = True,
    anchor_only_scale: bool = False,
    v20_compat: bool = False,
    seed: int = 42,
) -> Dict[str, np.ndarray]:
    """
    Compress a single-class feature matrix `X_cls` toward `target_k` representatives.
    Returns dictionary with keys:
      - centroids (K, d) float32
      - anchors (K, d) float32
      - weights (K,) float32 (exact raw count, sum == len(X_cls))
      - scales (K,) float32
      - anchor_indices (K,) int64
      - quant_error_sums (K,) float32
    """
    X_c = np.ascontiguousarray(X_cls, dtype=np.float32)
    n, d = X_c.shape
    if n == 0:
        return {
            "centroids": np.empty((0, d), dtype=np.float32),
            "anchors": np.empty((0, d), dtype=np.float32),
            "weights": np.empty(0, dtype=np.float32),
            "scales": np.empty(0, dtype=np.float32),
            "anchor_indices": np.empty(0, dtype=np.int64),
            "quant_error_sums": np.empty(0, dtype=np.float32),
        }

    if target_k >= n:
        sc = (
            np.ascontiguousarray(scales, dtype=np.float32)
            if scales is not None
            else np.ones(n, dtype=np.float32)
        )
        return {
            "centroids": X_c.copy(),
            "anchors": X_c.copy(),
            "weights": np.ones(n, dtype=np.float32),
            "scales": sc.copy(),
            "anchor_indices": np.arange(n, dtype=np.int64),
            "quant_error_sums": np.zeros(n, dtype=np.float32),
        }

    alpha_cls = min(0.95 if v20_compat else 0.995, max(1e-5, float(target_k) / float(n)))
    fcc = get_cpp_module()
    comp = fcc.FastCompressor.auto_tune(
        alpha=alpha_cls,
        target_bucket_size=int(target_bucket_size),
        strategy=strategy,
    )
    sc_arg = np.ascontiguousarray(scales, dtype=np.float32) if scales is not None else None
    mg_arg = np.ascontiguousarray(margins, dtype=np.float32) if margins is not None else None

    res = comp.compress_detailed(
        X_c,
        scales=sc_arg,
        margins=mg_arg,
        label_safe_radius=float(label_safe_radius),
        principal_projection=bool(principal_projection),
        post_block_merge=bool(post_block_merge),
        anchor_only_scale=bool(anchor_only_scale),
        target_k=0 if v20_compat else int(target_k),
        seed=int(seed),
    )
    return dict(res)
