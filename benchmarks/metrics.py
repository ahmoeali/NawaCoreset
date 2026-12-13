"""
Pre-Registered Classification, Minority-Class, and Dual-Mode Cost Metrics (Phase 0-b).

Primary metrics:
  - `macro_f1`
  - `pr_auc_target` (Average Precision on target minority class vs rest)
  - `balanced_accuracy`

Secondary metrics (always reporting precision alongside recall):
  - `accuracy`, `mcc`, `g_mean`
  - `target_precision`, `target_recall`, `target_f1`
  - `worst_class_recall`
"""
from __future__ import annotations

import io
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
)


def resolve_target_class(y_true: np.ndarray, explicit_target: Any = None) -> Any:
    """Return `explicit_target` if present in `y_true`, otherwise the rarest class."""
    classes, counts = np.unique(y_true, return_counts=True)
    if explicit_target is not None and explicit_target in classes:
        return explicit_target
    return classes[int(np.argmin(counts))]


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    scores: Optional[np.ndarray] = None,
    score_classes: Optional[np.ndarray] = None,
    target_class: Any = None,
) -> Dict[str, float]:
    """
    Compute all pre-registered primary and secondary evaluation metrics.
    """
    yt = np.asarray(y_true)
    yp = np.asarray(y_pred)
    all_classes = np.unique(yt)
    tgt = resolve_target_class(yt, target_class)

    acc = float(accuracy_score(yt, yp))
    bal_acc = float(balanced_accuracy_score(yt, yp))
    macro_f1 = float(f1_score(yt, yp, average="macro", zero_division=0))
    mcc = float(matthews_corrcoef(yt, yp))

    per_cls_recall = recall_score(yt, yp, labels=all_classes, average=None, zero_division=0)
    worst_recall = float(np.min(per_cls_recall)) if len(per_cls_recall) > 0 else 0.0
    # Geometric mean of per-class recalls
    g_mean = (
        float(np.power(np.prod(np.maximum(per_cls_recall, 0.0)), 1.0 / len(per_cls_recall)))
        if len(per_cls_recall) > 0
        else 0.0
    )

    yt_bin = (yt == tgt).astype(np.int32)
    yp_bin = (yp == tgt).astype(np.int32)
    tgt_prec = float(precision_score(yt_bin, yp_bin, zero_division=0))
    tgt_rec = float(recall_score(yt_bin, yp_bin, zero_division=0))
    tgt_f1 = float(f1_score(yt_bin, yp_bin, zero_division=0))

    # PR-AUC (Average Precision) for target class vs rest
    pr_auc = float("nan")
    if int(yt_bin.sum()) > 0 and int(yt_bin.sum()) < len(yt_bin):
        tgt_score: Optional[np.ndarray] = None
        if scores is not None and score_classes is not None:
            matches = np.flatnonzero(score_classes == tgt)
            if len(matches) > 0 and scores.ndim == 2 and matches[0] < scores.shape[1]:
                tgt_score = scores[:, int(matches[0])]
        if tgt_score is not None and np.all(np.isfinite(tgt_score)):
            pr_auc = float(average_precision_score(yt_bin, tgt_score))
        else:
            pr_auc = float(average_precision_score(yt_bin, yp_bin))

    return {
        "macro_f1": macro_f1,
        "pr_auc_target": pr_auc,
        "balanced_accuracy": bal_acc,
        "accuracy": acc,
        "mcc": mcc,
        "g_mean": g_mean,
        "target_precision": tgt_prec,
        "target_recall": tgt_rec,
        "target_f1": tgt_f1,
        "worst_class_recall": worst_recall,
    }


def measure_raw_storage_baselines(X: np.ndarray, y: np.ndarray) -> Dict[str, int]:
    """
    Measure reference byte sizes of `(X, y)` stored as:
      1. Uncompressed CSV (`csv_bytes`)
      2. Deflate-compressed CSV+zip (`csv_zip_bytes`)
      3. Deflate-compressed NPY+zip (`npy_zip_bytes`)
    Used in E4 / E8 to test Hypothesis H5a (`nawa_bytes <= 0.12 * csv_zip_bytes` at 10% budget).
    """
    df = pd.DataFrame(np.asarray(X, dtype=np.float32))
    df["target"] = y
    csv_raw = df.to_csv(index=False).encode("utf-8")

    csv_zip_buf = io.BytesIO()
    with zipfile.ZipFile(csv_zip_buf, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        zf.writestr("data.csv", csv_raw)

    npy_zip_buf = io.BytesIO()
    with zipfile.ZipFile(npy_zip_buf, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        xb = io.BytesIO()
        yb = io.BytesIO()
        np.save(xb, np.ascontiguousarray(X, dtype=np.float32), allow_pickle=False)
        np.save(yb, np.ascontiguousarray(y), allow_pickle=False)
        zf.writestr("X.npy", xb.getvalue())
        zf.writestr("y.npy", yb.getvalue())

    return {
        "csv_bytes": len(csv_raw),
        "csv_zip_bytes": len(csv_zip_buf.getvalue()),
        "npy_zip_bytes": len(npy_zip_buf.getvalue()),
    }


def benchmark_nawa_archive_io(
    selector: Any, out_path: Path, *, float_dtype: str = "float32", source_name: str = ""
) -> Dict[str, float]:
    """
    Save `selector` to `out_path`, measure write time, archive byte size, and reload latency.
    """
    from nawacoreset.io import load, save_nawa

    t0 = time.perf_counter()
    save_nawa(out_path, selector, float_dtype=float_dtype, source_name=source_name)
    write_sec = time.perf_counter() - t0
    size_bytes = out_path.stat().st_size

    t1 = time.perf_counter()
    ds = load(out_path, verify_checksums=True, upcast_float32=True)
    load_sec = time.perf_counter() - t1
    _ = ds.sample_weight()

    return {
        "nawa_write_sec": float(write_sec),
        "nawa_size_bytes": int(size_bytes),
        "nawa_load_sec": float(load_sec),
    }

