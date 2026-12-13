"""
Unified NawaCoreset V2.1 Estimator (`NawaCoresetV2`) and Pipeline Classifier Wrapper.
"""
from __future__ import annotations

import hashlib
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.preprocessing import StandardScaler

from ._engine import compress_class_subset, compute_boundary_scales_and_margins
from .allocation import allocate_class_budgets, allocation_summary_dict
from .weights import VALID_WEIGHT_MODES, compute_sample_weights

__version__ = "2.1.0"


def _hash_array_fast(arr: np.ndarray) -> str:
    """Compute SHA-256 hex digest of a contiguous array representation."""
    c_arr = np.ascontiguousarray(arr)
    h = hashlib.sha256()
    h.update(str(c_arr.shape).encode("utf-8"))
    h.update(str(c_arr.dtype).encode("utf-8"))
    h.update(c_arr.tobytes())
    return h.hexdigest()


class NawaCoresetV2(BaseEstimator):
    """
    Boundary-Aware Weighted Coreset Compressor (NawaCoreset V2.1).

    Supports both:
      1. **Online / In-Pipeline Mode**: `X_c, y_c = sel.fit_resample(X, y)` with
         `w_c = sel.sample_weight_`
      2. **Offline / Distribution Mode**: `sel.fit(X, y).save("dataset.nawa")`
         producing a compact, checksum-verified portable `.nawa` archive.

    Parameters
    ----------
    target_ratio : float, default=0.10
        Fraction of dataset to retain in `(0, 1]`.
    min_scale : float, default=0.10
        Minimum conformal radius scale factor `s_i` at decision boundaries.
    scale_power : float, default=2.0
        Exponent applied to normalized enemy margin `(m_i / median(m_c)) ** scale_power`.
    allocation_power : float, default=0.72
        Sublinear class budget exponent `N_c ** allocation_power` (`0`=balanced, `1`=proportional).
    weight_mode : {"none", "raw", "log", "adaptive_log"}, default="adaptive_log"
        Formula transforming raw cluster cardinalities into `sample_weight_`.
    gamma_0 : float, default=0.50
        Base logarithmic weight strength.
    r_0 : float, default=0.05
        Reference budget threshold below which `adaptive_log` tempers weights linearly.
    output : {"centroid", "medoid"}, default="centroid"
        `"centroid"` outputs weighted cluster means (in original feature scale);
        `"medoid"` outputs actual anchor rows from input `X`.
    label_safe_radius : float or None, default=None
        When set in `(0, 0.5)` (e.g., `0.45`), enforces Theorem 1 by restricting centroid
        averaging around anchor `a` to members within `c * m_a`, guaranteeing zero 1-NN
        boundary crossing when margins are exact.
    num_landmarks : int, default=16
        Number of Farthest-Point landmarks per class for boundary margin estimation.
    principal_projection : bool, default=True
        Use `O(N*d)` Power Iteration principal axis instead of alternating vector for large-class spatial blocking.
    post_block_merge : bool, default=True
        Perform cross-block conformal consolidation to remove block-seam duplicates and match exact class quotas.
    anchor_only_scale : bool, default=False
        Ablation flag: if True, divides distance by anchor scale `s_i` only instead of `min(s_i, s_j)`.
    boundary_aware : bool, default=True
        Ablation flag: if False, disables boundary scaling (`s_i = 1.0` everywhere).
    standardize : bool, default=True
        Standardize features internally *only* for distance/margin geometry; output `X_`
        is always returned in the original input feature scale.
    strategy : {"exact", "fast"}, default="exact"
        `"exact"` uses Capacitated Conformal Anchored Cover; `"fast"` uses OpenMP LSH buckets.
    max_ref_points : int, default=6000
        Maximum reference points used when estimating boundary margins `m_i`.
    min_per_class : int, default=12
        Minimum representatives retained for minority classes (when `N_c >= min_per_class`).
    v20_compat : bool, default=False
        Strict V2.0 backward-compatibility mode.
    random_state : int, default=42
        Deterministic seed for landmark selection, projection, and output permutation.
    n_jobs : int, default=-1
        Number of threads (OpenMP uses available cores automatically).
    """

    _estimator_type = "sampler"

    def __init__(
        self,
        target_ratio: float = 0.10,
        min_scale: float = 0.10,
        scale_power: float = 2.0,
        allocation_power: float = 0.72,
        weight_mode: str = "adaptive_log",
        gamma_0: float = 0.50,
        r_0: float = 0.05,
        output: str = "centroid",
        label_safe_radius: Optional[float] = None,
        num_landmarks: int = 16,
        principal_projection: bool = True,
        post_block_merge: bool = True,
        anchor_only_scale: bool = False,
        boundary_aware: bool = True,
        standardize: bool = True,
        strategy: str = "exact",
        max_ref_points: int = 6000,
        min_per_class: int = 12,
        v20_compat: bool = False,
        random_state: int = 42,
        n_jobs: int = -1,
    ) -> None:
        self.target_ratio = target_ratio
        self.min_scale = min_scale
        self.scale_power = scale_power
        self.allocation_power = allocation_power
        self.weight_mode = weight_mode
        self.gamma_0 = gamma_0
        self.r_0 = r_0
        self.output = output
        self.label_safe_radius = label_safe_radius
        self.num_landmarks = num_landmarks
        self.principal_projection = principal_projection
        self.post_block_merge = post_block_merge
        self.anchor_only_scale = anchor_only_scale
        self.boundary_aware = boundary_aware
        self.standardize = standardize
        self.strategy = strategy
        self.max_ref_points = max_ref_points
        self.min_per_class = min_per_class
        self.v20_compat = v20_compat
        self.random_state = random_state
        self.n_jobs = n_jobs

    @classmethod
    def v20_preset(
        cls,
        target_ratio: float = 0.10,
        *,
        standardize: bool = False,
        random_state: int = 42,
        **overrides: Any,
    ) -> "NawaCoresetV2":
        """
        Return a `NawaCoresetV2` instance configured to reproduce Prototype V2.0
        (`experiments/multi_domain_generalization.py`) verbatim.
        """
        cfg: Dict[str, Any] = dict(
            target_ratio=target_ratio,
            min_scale=0.10,
            scale_power=2.0,
            allocation_power=0.72,
            weight_mode="log",
            gamma_0=0.50,
            r_0=0.05,
            output="centroid",
            label_safe_radius=None,
            num_landmarks=1,
            principal_projection=False,
            post_block_merge=False,
            anchor_only_scale=False,
            boundary_aware=True,
            standardize=standardize,
            strategy="exact",
            max_ref_points=6000,
            min_per_class=12,
            v20_compat=True,
            random_state=random_state,
        )
        cfg.update(overrides)
        return cls(**cfg)

    def _validate_params(self) -> None:
        if not (0.0 < float(self.target_ratio) <= 1.0):
            raise ValueError(f"target_ratio must be in (0, 1], got {self.target_ratio}")
        if not (0.0 < float(self.min_scale) <= 1.0):
            raise ValueError(f"min_scale must be in (0, 1], got {self.min_scale}")
        if float(self.scale_power) < 0.0:
            raise ValueError(f"scale_power must be >= 0, got {self.scale_power}")
        if not (0.0 <= float(self.allocation_power) <= 1.0):
            raise ValueError(f"allocation_power must be in [0, 1], got {self.allocation_power}")
        if self.weight_mode not in VALID_WEIGHT_MODES:
            raise ValueError(f"weight_mode must be one of {VALID_WEIGHT_MODES}, got {self.weight_mode!r}")
        if self.output not in ("centroid", "medoid"):
            raise ValueError(f"output must be 'centroid' or 'medoid', got {self.output!r}")
        if self.strategy not in ("exact", "fast"):
            raise ValueError(f"strategy must be 'exact' or 'fast', got {self.strategy!r}")
        if self.label_safe_radius is not None and float(self.label_safe_radius) < 0.0:
            raise ValueError(f"label_safe_radius must be >= 0 or None, got {self.label_safe_radius}")

    def fit(self, X: Any, y: Any) -> "NawaCoresetV2":
        """
        Compress dataset `(X, y)` and store compressed representation in attributes:
          - `X_` : ndarray of shape (K, d), float32 in original feature scale
          - `y_` : ndarray of shape (K,)
          - `sample_weight_` : ndarray of shape (K,), float32
          - `raw_counts_` : ndarray of shape (K,), float32 (exact covered point counts)
          - `scales_` : ndarray of shape (K,), float32
          - `anchor_indices_` : ndarray of shape (K,), int64 (row indices in `X`)
          - `diagnostics_` : dict of timings, mass conservation, quantization bound, etc.
        """
        self._validate_params()
        t_start = time.perf_counter()

        feature_names = list(X.columns) if hasattr(X, "columns") else None
        X_orig = np.asarray(X, dtype=np.float32)
        y_orig = np.asarray(y)

        if X_orig.ndim != 2:
            raise ValueError(f"X must be a 2D array, got shape {X_orig.shape}")
        if y_orig.ndim != 1 or len(y_orig) != len(X_orig):
            raise ValueError(
                f"y must be a 1D array of length {len(X_orig)}, got shape {y_orig.shape}"
            )
        if not np.all(np.isfinite(X_orig)):
            raise ValueError("X contains NaN or infinite values.")

        n_samples, n_features = X_orig.shape
        self.n_features_in_ = n_features
        self.feature_names_in_ = np.array(feature_names, dtype=object) if feature_names else None
        self._source_sha256 = _hash_array_fast(X_orig)

        if n_samples == 0:
            self.X_ = np.empty((0, n_features), dtype=np.float32)
            self.y_ = np.empty(0, dtype=y_orig.dtype)
            self.raw_counts_ = np.empty(0, dtype=np.float32)
            self.sample_weight_ = np.empty(0, dtype=np.float32)
            self.scales_ = np.empty(0, dtype=np.float32)
            self.anchor_indices_ = np.empty(0, dtype=np.int64)
            self.classes_ = np.array([], dtype=y_orig.dtype)
            self.diagnostics_ = {"n_original": 0, "n_coreset": 0}
            return self

        # 1. Internal standardization for Euclidean/Conformal geometry ONLY
        t_scale0 = time.perf_counter()
        if self.standardize and n_samples > 1:
            scaler = StandardScaler()
            X_geom = np.ascontiguousarray(
                scaler.fit_transform(X_orig.astype(np.float64)), dtype=np.float32
            )
        else:
            scaler = None
            X_geom = np.ascontiguousarray(X_orig, dtype=np.float32)
        t_standardize = time.perf_counter() - t_scale0

        classes, y_int = np.unique(y_orig, return_inverse=True)
        y_int32 = np.ascontiguousarray(y_int, dtype=np.int32)
        seed_u32 = int(self.random_state if self.random_state is not None else 42) & 0x7FFFFFFF

        # 2. Boundary Margins m_i & Protection Scales s_i
        t_b0 = time.perf_counter()
        safe_c = float(self.label_safe_radius) if self.label_safe_radius is not None else 0.0
        eff_ref = int(self.max_ref_points)
        if safe_c > 0.0 and n_samples <= 20000:
            # Ensure exact nearest-enemy margins on moderate datasets when Theorem 1 is active
            eff_ref = max(eff_ref, n_samples)

        if self.boundary_aware and len(classes) > 1:
            point_scales, point_margins = compute_boundary_scales_and_margins(
                X_geom,
                y_int32,
                min_scale=float(self.min_scale),
                max_ref_points=eff_ref,
                num_landmarks=int(self.num_landmarks),
                scale_power=float(self.scale_power),
                seed=seed_u32,
                v20_compat=bool(self.v20_compat),
            )
        else:
            point_scales = np.ones(n_samples, dtype=np.float32)
            if safe_c > 0.0 and len(classes) > 1:
                _, point_margins = compute_boundary_scales_and_margins(
                    X_geom,
                    y_int32,
                    min_scale=float(self.min_scale),
                    max_ref_points=eff_ref,
                    num_landmarks=int(self.num_landmarks),
                    scale_power=float(self.scale_power),
                    seed=seed_u32,
                )
            else:
                point_margins = np.ones(n_samples, dtype=np.float32)
        t_boundary = time.perf_counter() - t_b0

        # 3. Sublinear Per-Class Budget Allocation
        alloc_classes, orig_counts, target_alloc = allocate_class_budgets(
            y_int32,
            float(self.target_ratio),
            allocation_power=float(self.allocation_power),
            min_per_class=int(self.min_per_class),
            v20_compat=bool(self.v20_compat),
        )

        # 4. Per-Class Conformal Anchored Compression
        t_c0 = time.perf_counter()
        X_out_list = []
        y_out_list = []
        raw_w_list = []
        sc_out_list = []
        anc_idx_list = []
        q_sum_total = 0.0

        for cls_int, k_target, n_cls in zip(alloc_classes, target_alloc, orig_counts):
            global_idx = np.flatnonzero(y_int32 == cls_int)
            X_cls_geom = X_geom[global_idx]
            s_cls = point_scales[global_idx]
            m_cls = point_margins[global_idx]
            cls_label = classes[int(cls_int)]

            min_bypass = 12 if self.v20_compat else 1
            if n_cls <= min_bypass or k_target >= n_cls:
                X_cls_final = X_orig[global_idx].copy()
                w_cls = np.ones(n_cls, dtype=np.float32)
                sc_cls_out = s_cls.copy()
                anc_global = global_idx.astype(np.int64)
            else:
                res = compress_class_subset(
                    X_cls_geom,
                    int(k_target),
                    scales=s_cls,
                    margins=m_cls if safe_c > 0.0 else None,
                    strategy=self.strategy,
                    label_safe_radius=safe_c,
                    principal_projection=bool(self.principal_projection),
                    post_block_merge=bool(self.post_block_merge),
                    anchor_only_scale=bool(self.anchor_only_scale),
                    v20_compat=bool(self.v20_compat),
                    seed=seed_u32 + int(cls_int) * 997,
                )
                local_anc = res["anchor_indices"]
                anc_global = global_idx[local_anc].astype(np.int64)
                w_cls = res["weights"]
                sc_cls_out = res["scales"]
                q_sum_total += float(np.sum(res["quant_error_sums"]))

                if self.output == "medoid":
                    # Exact original records bit-for-bit
                    X_cls_final = X_orig[anc_global].copy()
                else:
                    # Affine linearity of StandardScaler means inverse_transform of
                    # standardized centroid equals exact centroid in original space!
                    centroids_geom = res["centroids"]
                    if scaler is not None:
                        X_cls_final = scaler.inverse_transform(
                            centroids_geom.astype(np.float64)
                        ).astype(np.float32)
                    else:
                        X_cls_final = centroids_geom.astype(np.float32)

            X_out_list.append(X_cls_final)
            y_out_list.append(np.full(len(X_cls_final), cls_label, dtype=y_orig.dtype))
            raw_w_list.append(w_cls.astype(np.float32))
            sc_out_list.append(sc_cls_out.astype(np.float32))
            anc_idx_list.append(anc_global)

        t_compress = time.perf_counter() - t_c0

        X_cat = np.vstack(X_out_list).astype(np.float32)
        y_cat = np.concatenate(y_out_list)
        raw_cat = np.concatenate(raw_w_list).astype(np.float32)
        sc_cat = np.concatenate(sc_out_list).astype(np.float32)
        anc_cat = np.concatenate(anc_idx_list).astype(np.int64)

        # Deterministic shuffle so classes are interleaved cleanly
        perm = np.random.default_rng(seed_u32).permutation(len(X_cat))
        self.X_ = np.ascontiguousarray(X_cat[perm], dtype=np.float32)
        self.y_ = np.ascontiguousarray(y_cat[perm])
        self.raw_counts_ = np.ascontiguousarray(raw_cat[perm], dtype=np.float32)
        self.scales_ = np.ascontiguousarray(sc_cat[perm], dtype=np.float32)
        self.anchor_indices_ = np.ascontiguousarray(anc_cat[perm], dtype=np.int64)
        self.classes_ = classes

        # Theorem 1 exactness guard when N > eff_ref and label_safe_radius is active
        if (
            safe_c > 0.0
            and safe_c < 0.5
            and self.output == "centroid"
            and n_samples > eff_ref
            and len(classes) > 1
        ):
            from sklearn.neighbors import NearestNeighbors

            nn_guard = NearestNeighbors(n_neighbors=1, algorithm="auto", n_jobs=-1)
            nn_guard.fit(X_geom)
            Xc_geom_check = (
                scaler.transform(self.X_.astype(np.float64)).astype(np.float32)
                if scaler is not None
                else self.X_
            )
            nn_idx = nn_guard.kneighbors(Xc_geom_check, return_distance=False)[:, 0]
            flipped = y_orig[nn_idx] != self.y_
            if np.any(flipped):
                # Snap any affected centroid back to its true anchor record
                self.X_[flipped] = X_orig[self.anchor_indices_[flipped]]

        self.sample_weight_ = self.sample_weights(self.weight_mode)
        t_total = time.perf_counter() - t_start

        # Map class labels back to human-readable summary
        human_alloc = allocation_summary_dict(
            classes,
            orig_counts,
            np.array([int(np.sum(self.y_ == c)) for c in classes], dtype=np.int64),
        )
        mass_by_class = {
            str(c): {
                "expected": int(orig_counts[i]),
                "actual_raw_weight_sum": float(np.sum(self.raw_counts_[self.y_ == c])),
            }
            for i, c in enumerate(classes)
        }

        self.point_scales_full_ = point_scales
        self.point_margins_full_ = point_margins
        self.diagnostics_ = {
            "version": __version__,
            "n_original": int(n_samples),
            "n_features": int(n_features),
            "n_coreset": int(len(self.X_)),
            "target_coreset": int(target_alloc.sum()),
            "actual_ratio": float(len(self.X_) / max(1, n_samples)),
            "compression_factor": float(n_samples / max(1, len(self.X_))),
            "total_raw_mass": float(np.sum(self.raw_counts_)),
            "mass_conserved": bool(abs(float(np.sum(self.raw_counts_)) - n_samples) < 1e-2 * max(1, len(classes))),
            "mean_quantization_error_std": float(q_sum_total / max(1, n_samples)),
            "scale_min": float(np.min(point_scales)),
            "scale_median": float(np.median(point_scales)),
            "class_counts": human_alloc,
            "mass_by_class": mass_by_class,
            "timing_sec": {
                "standardize": float(t_standardize),
                "boundary_scales": float(t_boundary),
                "compress": float(t_compress),
                "total": float(t_total),
            },
        }
        return self

    def fit_resample(self, X: Any, y: Any) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compress `(X, y)` and return `(X_core, y_core)`.
        Compatible with `imbalanced-learn` (`imblearn.pipeline.Pipeline`).
        Downstream sample weights are available via `self.sample_weight_`.
        """
        self.fit(X, y)
        return self.X_, self.y_

    def sample_weights(self, mode: Optional[str] = None) -> np.ndarray:
        """
        Compute sample weights for any `mode` in `{"none", "raw", "log", "adaptive_log"}`
        from the stored `raw_counts_` without re-running compression.
        """
        if not hasattr(self, "raw_counts_"):
            raise RuntimeError("Call fit(X, y) before requesting sample_weights().")
        use_mode = self.weight_mode if mode is None else mode
        return compute_sample_weights(
            self.raw_counts_,
            self.y_,
            weight_mode=use_mode,
            target_ratio=float(self.target_ratio),
            gamma_0=float(self.gamma_0),
            r_0=float(self.r_0),
        )

    def save(
        self,
        path: Union[str, Path],
        *,
        float_dtype: str = "float32",
        include_anchor_indices: bool = False,
        source_name: str = "",
        license_name: str = "",
        extra_metadata: Optional[Dict[str, Any]] = None,
    ) -> Path:
        """
        Save the fitted coreset into a portable, checksum-verified `.nawa` archive.
        """
        if not hasattr(self, "X_"):
            raise RuntimeError("Call fit(X, y) before calling save().")
        from .io import save_nawa

        return save_nawa(
            path=path,
            selector=self,
            float_dtype=float_dtype,
            include_anchor_indices=include_anchor_indices,
            source_name=source_name,
            license_name=license_name,
            extra_metadata=extra_metadata,
        )


class CoresetClassifier(BaseEstimator, ClassifierMixin):
    """
     End-to-End Online Pipeline Wrapper: compresses `(X, y)` using `coreset` during `fit`,
    and automatically forwards `sample_weight=coreset.sample_weight_` to `estimator.fit`.
    """

    def __init__(self, coreset: NawaCoresetV2, estimator: Any) -> None:
        self.coreset = coreset
        self.estimator = estimator

    def fit(self, X: Any, y: Any) -> "CoresetClassifier":
        self.coreset_ = clone(self.coreset)
        self.estimator_ = clone(self.estimator)
        X_c, y_c = self.coreset_.fit_resample(X, y)
        w_c = self.coreset_.sample_weight_
        try:
            self.estimator_.fit(X_c, y_c, sample_weight=w_c)
        except TypeError:
            self.estimator_.fit(X_c, y_c)
        if hasattr(self.estimator_, "classes_"):
            self.classes_ = self.estimator_.classes_
        else:
            self.classes_ = np.unique(y_c)
        return self

    def predict(self, X: Any) -> np.ndarray:
        return self.estimator_.predict(X)

    def predict_proba(self, X: Any) -> np.ndarray:
        return self.estimator_.predict_proba(X)
