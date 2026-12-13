"""
Portable `.nawa` Archive Format (Offline / Distribution Mode).

A `.nawa` file is a standard Deflate-compressed ZIP container combining:
  - Semantic Coreset Compression (10x-100x sample reduction in original feature space)
  - Lossless Byte Compression (ZIP Deflate)
  - Cryptographic Integrity & Provenance (`checksums.json` + `manifest.json`)

Container Layout:
  dataset.nawa (ZIP, deflate)
  ├── manifest.json       <- format_version, algorithm_version, params, source_sha256, class counts, diagnostics
  ├── X.npy               <- (K, d) float32 or float16 in original feature space
  ├── y.npy               <- (K,) labels
  ├── counts.npy          <- (K,) float32 raw covered counts (sum == N_original)
  ├── scales.npy          <- (K,) float32 boundary protection scales s_i
  ├── anchor_idx.npy      <- optional (K,) int64 original row indices
  └── checksums.json      <- SHA-256 hex digest of every member payload
"""
from __future__ import annotations

import hashlib
import io
import json
import time
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from .core import NawaCoresetV2, __version__
from .weights import VALID_WEIGHT_MODES, compute_sample_weights

NAWA_FORMAT_VERSION = "1.0"
SUPPORTED_FORMAT_MAJOR = 1


class NawaFormatError(ValueError):
    """Raised when a `.nawa` archive is malformed, corrupted, or from an unsupported version."""


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _dumps_npy(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    np.save(buf, arr, allow_pickle=False)
    return buf.getvalue()


def _loads_npy(raw: bytes) -> np.ndarray:
    buf = io.BytesIO(raw)
    return np.load(buf, allow_pickle=False)


def _check_version(fmt_ver: Any) -> None:
    if not isinstance(fmt_ver, str) or "." not in fmt_ver:
        raise NawaFormatError(f"Invalid or missing format_version in manifest.json: {fmt_ver!r}")
    try:
        major = int(fmt_ver.split(".")[0])
    except ValueError as exc:
        raise NawaFormatError(f"Unparseable format_version={fmt_ver!r}") from exc
    if major != SUPPORTED_FORMAT_MAJOR:
        raise NawaFormatError(
            f"Unsupported .nawa format_version={fmt_ver!r} "
            f"(this reader supports major version {SUPPORTED_FORMAT_MAJOR}.x). "
            f"Please upgrade nawacoreset."
        )


@dataclass
class NawaDataset:
    """
    In-memory representation of a loaded `.nawa` compressed dataset.
    """

    X: np.ndarray
    y: np.ndarray
    counts: np.ndarray
    scales: np.ndarray
    manifest: Dict[str, Any]
    anchor_indices: Optional[np.ndarray] = None
    file_path: Optional[Path] = None
    file_size_bytes: int = 0
    load_time_sec: float = 0.0

    def sample_weight(self, mode: Optional[str] = None) -> np.ndarray:
        """
        Compute downstream training `sample_weight` using `mode`
        (`"none" | "raw" | "log" | "adaptive_log"`).
        Defaults to the `default_weight_mode` recorded in `manifest.json`.
        """
        params = self.manifest.get("params", {})
        use_mode = mode if mode is not None else self.manifest.get("default_weight_mode", "adaptive_log")
        if use_mode not in VALID_WEIGHT_MODES:
            raise ValueError(f"Unknown weight mode {use_mode!r}. Expected {VALID_WEIGHT_MODES}.")
        return compute_sample_weights(
            self.counts,
            self.y,
            weight_mode=use_mode,
            target_ratio=float(params.get("target_ratio", 0.10)),
            gamma_0=float(params.get("gamma_0", 0.50)),
            r_0=float(params.get("r_0", 0.05)),
        )

    @property
    def feature_names(self) -> List[str]:
        names = self.manifest.get("feature_names")
        if names and len(names) == self.X.shape[1]:
            return [str(c) for c in names]
        return [f"f{i}" for i in range(self.X.shape[1])]

    @property
    def target_name(self) -> str:
        return str(self.manifest.get("target_name") or "target")

    def info(self) -> str:
        diag = self.manifest.get("diagnostics", {})
        n_orig = diag.get("n_original", "?")
        n_core = len(self.X)
        d = self.X.shape[1] if self.X.ndim == 2 else 0
        ratio = diag.get("actual_ratio", 0.0)
        factor = diag.get("compression_factor", 0.0)
        kb = self.file_size_bytes / 1024.0 if self.file_size_bytes else 0.0
        lines = [
            "============================================================",
            f"📦 NawaCoreset Archive (.nawa v{self.manifest.get('format_version', '?')})",
            "============================================================",
            f"  • Source:             {self.manifest.get('source_name') or 'unspecified'}",
            f"  • License:            {self.manifest.get('license') or 'inherits source dataset license'}",
            f"  • Algorithm Version:  {self.manifest.get('algorithm_version', '?')}",
            f"  • Float Storage Type: {self.manifest.get('float_dtype', str(self.X.dtype))}",
            f"  • Original Rows:      {n_orig} x {d} features",
            f"  • Coreset Rows:       {n_core} ({ratio * 100:.2f}%, {factor:.1f}x reduction)",
            f"  • Raw Mass Sum:       {float(np.sum(self.counts)):.1f}",
            f"  • Default Weights:    {self.manifest.get('default_weight_mode', 'adaptive_log')}",
            f"  • Archive Size:       {kb:.2f} KB (loaded in {self.load_time_sec * 1000:.2f} ms)",
            f"  • Privacy Note:       {self.manifest.get('privacy_notice', 'Centroids are NOT differential privacy.')}",
            "============================================================",
        ]
        return "\n".join(lines)

    def to_dataframe(self, weight_mode: Optional[str] = None, include_raw_counts: bool = True) -> pd.DataFrame:
        df = pd.DataFrame(self.X.astype(np.float32), columns=self.feature_names)
        df[self.target_name] = self.y
        df["sample_weight"] = self.sample_weight(weight_mode)
        if include_raw_counts:
            df["raw_count"] = self.counts
        return df

    def export_csv(
        self, path: Union[str, Path], *, weight_mode: Optional[str] = None, include_raw_counts: bool = True
    ) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        df = self.to_dataframe(weight_mode=weight_mode, include_raw_counts=include_raw_counts)
        df.to_csv(out, index=False)
        return out

    def export_parquet(
        self, path: Union[str, Path], *, weight_mode: Optional[str] = None, include_raw_counts: bool = True
    ) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        df = self.to_dataframe(weight_mode=weight_mode, include_raw_counts=include_raw_counts)
        df.to_parquet(out, index=False)
        return out


def save_nawa(
    path: Union[str, Path],
    selector: NawaCoresetV2,
    *,
    float_dtype: str = "float32",
    include_anchor_indices: bool = False,
    source_name: str = "",
    target_name: str = "target",
    license_name: str = "",
    extra_metadata: Optional[Dict[str, Any]] = None,
) -> Path:
    """
    Serialize a fitted `NawaCoresetV2` instance into a `.nawa` ZIP container.
    """
    if float_dtype not in ("float32", "float16"):
        raise ValueError(f"float_dtype must be 'float32' or 'float16', got {float_dtype!r}")

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    np_float = np.float32 if float_dtype == "float32" else np.float16
    X_store = np.ascontiguousarray(selector.X_, dtype=np_float)

    # Ensure y is stored with a pickle-free NumPy dtype (numeric or fixed Unicode)
    y_arr = np.asarray(selector.y_)
    if y_arr.dtype == object:
        y_store = y_arr.astype("U")
    else:
        y_store = np.ascontiguousarray(y_arr)

    counts_store = np.ascontiguousarray(selector.raw_counts_, dtype=np.float32)
    scales_store = np.ascontiguousarray(selector.scales_, dtype=np.float32)

    payloads: Dict[str, bytes] = {
        "X.npy": _dumps_npy(X_store),
        "y.npy": _dumps_npy(y_store),
        "counts.npy": _dumps_npy(counts_store),
        "scales.npy": _dumps_npy(scales_store),
    }

    has_anchors = bool(include_anchor_indices or selector.output == "medoid")
    if has_anchors and hasattr(selector, "anchor_indices_"):
        payloads["anchor_idx.npy"] = _dumps_npy(
            np.ascontiguousarray(selector.anchor_indices_, dtype=np.int64)
        )

    feat_names = (
        [str(x) for x in selector.feature_names_in_.tolist()]
        if getattr(selector, "feature_names_in_", None) is not None
        else None
    )

    privacy_msg = (
        "Medoid mode contains actual records from the source dataset; inherits source privacy/license."
        if selector.output == "medoid"
        else "Centroid mode stores cluster averages, NOT Differential Privacy; inherits source license."
    )

    manifest: Dict[str, Any] = {
        "format": "nawacoreset-archive",
        "format_version": NAWA_FORMAT_VERSION,
        "algorithm_version": __version__,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_name": source_name,
        "source_sha256": getattr(selector, "_source_sha256", ""),
        "license": license_name or "Same as source dataset",
        "privacy_notice": privacy_msg,
        "float_dtype": float_dtype,
        "default_weight_mode": selector.weight_mode,
        "feature_names": feat_names,
        "target_name": target_name,
        "has_anchor_indices": "anchor_idx.npy" in payloads,
        "params": {
            k: (float(v) if isinstance(v, (np.floating,)) else int(v) if isinstance(v, (np.integer,)) else v)
            for k, v in selector.get_params(deep=False).items()
        },
        "diagnostics": selector.diagnostics_,
    }
    if extra_metadata:
        manifest["extra_metadata"] = extra_metadata

    manifest_bytes = json.dumps(manifest, indent=2, ensure_ascii=False).encode("utf-8")
    checksums = {name: _sha256_bytes(raw) for name, raw in payloads.items()}
    checksums["manifest.json"] = _sha256_bytes(manifest_bytes)
    checksums_bytes = json.dumps(checksums, indent=2, sort_keys=True).encode("utf-8")

    with zipfile.ZipFile(out_path, mode="w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        zf.writestr("manifest.json", manifest_bytes)
        for name, raw in payloads.items():
            zf.writestr(name, raw)
        zf.writestr("checksums.json", checksums_bytes)

    return out_path


def verify(path: Union[str, Path]) -> Tuple[bool, Dict[str, Any]]:
    """
    Verify cryptographic SHA-256 checksums, schema version, and array consistency
    of a `.nawa` archive without trusting any unverified bytes.

    Returns `(True, report_dict)` if valid, or raises `NawaFormatError` on corruption.
    """
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Archive not found: {file_path}")

    try:
        with zipfile.ZipFile(file_path, mode="r") as zf:
            names = set(zf.namelist())
            required = {"manifest.json", "X.npy", "y.npy", "counts.npy", "scales.npy", "checksums.json"}
            missing = required - names
            if missing:
                raise NawaFormatError(f"Missing required entries in .nawa archive: {sorted(missing)}")

            checksums = json.loads(zf.read("checksums.json").decode("utf-8"))
            for fname, expected_hex in checksums.items():
                if fname not in names:
                    raise NawaFormatError(f"Entry listed in checksums.json is missing: {fname}")
                actual_hex = _sha256_bytes(zf.read(fname))
                if actual_hex != expected_hex:
                    raise NawaFormatError(
                        f"SHA-256 checksum mismatch for {fname}: expected {expected_hex[:12]}..., "
                        f"got {actual_hex[:12]}... (archive is corrupted!)"
                    )

            manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
            _check_version(manifest.get("format_version"))

            X = _loads_npy(zf.read("X.npy"))
            y = _loads_npy(zf.read("y.npy"))
            counts = _loads_npy(zf.read("counts.npy"))
            scales = _loads_npy(zf.read("scales.npy"))

            if X.ndim != 2:
                raise NawaFormatError(f"X.npy must be 2D, got shape {X.shape}")
            if not (len(X) == len(y) == len(counts) == len(scales)):
                raise NawaFormatError(
                    f"Row count mismatch across arrays: X={len(X)}, y={len(y)}, "
                    f"counts={len(counts)}, scales={len(scales)}"
                )
    except zipfile.BadZipFile as exc:
        raise NawaFormatError(f"Corrupted ZIP header/payload in {file_path}: {exc}") from exc
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        if isinstance(exc, NawaFormatError):
            raise
        raise NawaFormatError(f"Corrupted metadata or NumPy payload in {file_path}: {exc}") from exc

    return True, {
        "path": str(file_path),
        "size_bytes": file_path.stat().st_size,
        "format_version": manifest.get("format_version"),
        "n_coreset": int(len(X)),
        "n_features": int(X.shape[1]),
        "verified_files": sorted(checksums.keys()),
    }


def load(
    path: Union[str, Path], *, verify_checksums: bool = True, upcast_float32: bool = False
) -> NawaDataset:
    """
    Load a portable `.nawa` archive into a `NawaDataset`.
    Verifies SHA-256 checksums automatically by default.
    """
    t0 = time.perf_counter()
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Archive not found: {file_path}")

    try:
        with zipfile.ZipFile(file_path, mode="r") as zf:
            names = set(zf.namelist())
            required = {"manifest.json", "X.npy", "y.npy", "counts.npy", "scales.npy", "checksums.json"}
            missing = required - names
            if missing:
                raise NawaFormatError(f"Missing required entries in .nawa archive: {sorted(missing)}")

            raw_map: Dict[str, bytes] = {}
            to_read = ["manifest.json", "X.npy", "y.npy", "counts.npy", "scales.npy"]
            if "anchor_idx.npy" in names:
                to_read.append("anchor_idx.npy")

            for fn in to_read:
                raw_map[fn] = zf.read(fn)

            if verify_checksums:
                checksums = json.loads(zf.read("checksums.json").decode("utf-8"))
                for fname, expected_hex in checksums.items():
                    raw_bytes = raw_map.get(fname) if fname in raw_map else zf.read(fname)
                    actual_hex = _sha256_bytes(raw_bytes)
                    if actual_hex != expected_hex:
                        raise NawaFormatError(
                            f"SHA-256 checksum mismatch in {fname} (archive is corrupted!)"
                        )

            manifest = json.loads(raw_map["manifest.json"].decode("utf-8"))
            _check_version(manifest.get("format_version"))

            X = _loads_npy(raw_map["X.npy"])
            if upcast_float32 and X.dtype == np.float16:
                X = X.astype(np.float32)
            y = _loads_npy(raw_map["y.npy"])
            counts = _loads_npy(raw_map["counts.npy"])
            scales = _loads_npy(raw_map["scales.npy"])
            anc = _loads_npy(raw_map["anchor_idx.npy"]) if "anchor_idx.npy" in raw_map else None

            if X.ndim != 2 or not (len(X) == len(y) == len(counts) == len(scales)):
                raise NawaFormatError("Array shape inconsistency inside .nawa archive.")

    except zipfile.BadZipFile as exc:
        raise NawaFormatError(f"Invalid or corrupted .nawa ZIP archive: {exc}") from exc
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        if isinstance(exc, NawaFormatError):
            raise
        raise NawaFormatError(f"Corrupted payload in {file_path}: {exc}") from exc

    dt = time.perf_counter() - t0
    return NawaDataset(
        X=X,
        y=y,
        counts=counts,
        scales=scales,
        manifest=manifest,
        anchor_indices=anc,
        file_path=file_path,
        file_size_bytes=file_path.stat().st_size,
        load_time_sec=dt,
    )


def import_exported_csv(
    path: Union[str, Path], *, target_col: str = "target", weight_col: str = "sample_weight"
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Read back a CSV exported via `NawaDataset.export_csv`, returning `(X, y, sample_weight)`.
    """
    df = pd.read_csv(path)
    if target_col not in df.columns:
        raise ValueError(f"Target column {target_col!r} not found in CSV columns {list(df.columns)}")
    y = df[target_col].to_numpy()
    if weight_col in df.columns:
        w = df[weight_col].to_numpy(dtype=np.float32)
    else:
        w = np.ones(len(df), dtype=np.float32)
    drop_cols = [c for c in (target_col, weight_col, "raw_count") if c in df.columns]
    X = df.drop(columns=drop_cols).to_numpy(dtype=np.float32)
    return X, y, w

