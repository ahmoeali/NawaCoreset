"""
NawaCoreset V2.1 — Boundary-Aware Weighted Coreset Compression & Portable `.nawa` Archives.
"""
from ._engine import HAS_CPP_ENGINE
from .allocation import allocate_class_budgets
from .core import CoresetClassifier, NawaCoresetV2, __version__
from .diagnostics import (
    compute_boundary_coverage,
    compute_label_flip_rate,
    compute_logistic_loss_approx_error,
    compute_per_class_mmd,
    evaluate_coreset_quality,
)
from .io import (
    NAWA_FORMAT_VERSION,
    NawaDataset,
    NawaFormatError,
    import_exported_csv,
    load,
    save_nawa,
    verify,
)
from .weights import VALID_WEIGHT_MODES, compute_sample_weights

__all__ = [
    "__version__",
    "HAS_CPP_ENGINE",
    "NAWA_FORMAT_VERSION",
    "VALID_WEIGHT_MODES",
    "NawaCoresetV2",
    "CoresetClassifier",
    "NawaDataset",
    "NawaFormatError",
    "allocate_class_budgets",
    "compute_sample_weights",
    "compute_label_flip_rate",
    "compute_boundary_coverage",
    "compute_per_class_mmd",
    "compute_logistic_loss_approx_error",
    "evaluate_coreset_quality",
    "save_nawa",
    "load",
    "verify",
    "import_exported_csv",
]

