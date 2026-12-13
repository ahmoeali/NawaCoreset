"""
Command-Line Interface for NawaCoreset V2.1 (`python -m nawacoreset ...`).

Commands:
  - compress : Compress a CSV/Parquet/NPZ dataset into a portable `.nawa` archive
  - info     : Display metadata, compression statistics, and provenance of a `.nawa` archive
  - verify   : Cryptographically verify SHA-256 checksums of a `.nawa` archive
  - export   : Export a `.nawa` archive to CSV or Parquet with `sample_weight`
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd

from .core import NawaCoresetV2
from .io import NawaFormatError, load, verify
from .weights import VALID_WEIGHT_MODES


def _configure_utf8() -> None:
    for stream in (sys.stdout, sys.stderr):
        if stream is not None and hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def _cmd_compress(args: argparse.Namespace) -> int:
    in_path = Path(args.input)
    if not in_path.is_file():
        print(f"Error: Input file not found: {in_path}", file=sys.stderr)
        return 1

    suffix = in_path.suffix.lower()
    target_name = args.target
    if suffix == ".csv":
        df = pd.read_csv(in_path)
    elif suffix in (".parquet", ".pq"):
        df = pd.read_parquet(in_path)
    elif suffix == ".npz":
        z = np.load(in_path, allow_pickle=False)
        if "X" not in z or "y" not in z:
            print("Error: .npz input must contain 'X' and 'y' arrays.", file=sys.stderr)
            return 1
        df = None
        X = z["X"].astype(np.float32)
        y = z["y"]
        target_name = target_name or "y"
    else:
        print(f"Error: Unsupported input format {suffix!r} (expected .csv, .parquet, or .npz).", file=sys.stderr)
        return 1

    if df is not None:
        if not target_name:
            target_name = str(df.columns[-1])
        if target_name not in df.columns:
            print(
                f"Error: Target column {target_name!r} not in {list(df.columns)}",
                file=sys.stderr,
            )
            return 1
        y = df[target_name].to_numpy()
        X = df.drop(columns=[target_name])

    sel = NawaCoresetV2(
        target_ratio=float(args.ratio),
        min_scale=float(args.min_scale),
        allocation_power=float(args.allocation_power),
        weight_mode=args.weight_mode,
        output=args.output_type,
        label_safe_radius=args.label_safe_radius,
        num_landmarks=int(args.landmarks),
        random_state=int(args.seed),
    )
    sel.fit(X, y)
    from .io import save_nawa

    out_path = save_nawa(
        path=args.output,
        selector=sel,
        float_dtype=args.dtype,
        include_anchor_indices=bool(args.include_anchors),
        source_name=args.source_name or in_path.name,
        target_name=target_name,
        license_name=args.license or "",
    )
    in_kb = in_path.stat().st_size / 1024.0
    out_kb = out_path.stat().st_size / 1024.0
    diag = sel.diagnostics_
    print(
        f"✅ Compressed {diag['n_original']} -> {diag['n_coreset']} rows "
        f"({diag['actual_ratio'] * 100:.2f}%) in {diag['timing_sec']['total']:.3f}s\n"
        f"📁 Saved: {out_path} ({out_kb:.2f} KB vs {in_kb:.2f} KB input, "
        f"{out_kb / max(in_kb, 1e-6) * 100:.1f}% file size)"
    )
    return 0


def _cmd_info(args: argparse.Namespace) -> int:
    ds = load(args.archive, verify_checksums=True)
    print(ds.info())
    return 0


def _cmd_verify(args: argparse.Namespace) -> int:
    try:
        ok, rep = verify(args.archive)
    except (NawaFormatError, FileNotFoundError) as exc:
        print(f"❌ Verification FAILED: {exc}", file=sys.stderr)
        return 2
    if ok:
        print(
            f"✅ Archive OK: {rep['path']} | v{rep['format_version']} | "
            f"{rep['n_coreset']}x{rep['n_features']} | {len(rep['verified_files'])} SHA-256 digests verified."
        )
    return 0


def _cmd_export(args: argparse.Namespace) -> int:
    ds = load(args.archive, verify_checksums=True)
    fmt = args.format.lower()
    if fmt == "csv":
        out = ds.export_csv(args.output, weight_mode=args.weight_mode)
    elif fmt == "parquet":
        out = ds.export_parquet(args.output, weight_mode=args.weight_mode)
    else:
        print(f"Error: Unsupported export format {fmt!r}", file=sys.stderr)
        return 1
    print(f"✅ Exported {len(ds.X)} coreset rows to {out} ({fmt.upper()})")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="nawacoreset",
        description="NawaCoreset V2.1: Boundary-Aware Weighted Coreset Compression & Portable .nawa Archives",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_comp = sub.add_parser("compress", help="Compress a dataset into a portable .nawa archive")
    p_comp.add_argument("input", help="Input .csv, .parquet, or .npz file")
    p_comp.add_argument("--target", default=None, help="Target column name (defaults to last column for CSV)")
    p_comp.add_argument("--ratio", type=float, default=0.10, help="Target retention ratio in (0, 1]")
    p_comp.add_argument("-o", "--output", required=True, help="Output .nawa file path")
    p_comp.add_argument("--dtype", choices=["float32", "float16"], default="float32", help="Storage float precision")
    p_comp.add_argument("--weight-mode", choices=list(VALID_WEIGHT_MODES), default="adaptive_log")
    p_comp.add_argument("--output-type", choices=["centroid", "medoid"], default="centroid")
    p_comp.add_argument("--min-scale", type=float, default=0.10)
    p_comp.add_argument("--allocation-power", type=float, default=0.72)
    p_comp.add_argument("--label-safe-radius", type=float, default=None)
    p_comp.add_argument("--landmarks", type=int, default=16)
    p_comp.add_argument("--include-anchors", action="store_true")
    p_comp.add_argument("--source-name", default="")
    p_comp.add_argument("--license", default="")
    p_comp.add_argument("--seed", type=int, default=42)
    p_comp.set_defaults(func=_cmd_compress)

    p_info = sub.add_parser("info", help="Display summary & provenance of a .nawa archive")
    p_info.add_argument("archive", help="Path to .nawa archive")
    p_info.set_defaults(func=_cmd_info)

    p_ver = sub.add_parser("verify", help="Verify SHA-256 checksums and integrity of a .nawa archive")
    p_ver.add_argument("archive", help="Path to .nawa archive")
    p_ver.set_defaults(func=_cmd_verify)

    p_exp = sub.add_parser("export", help="Export a .nawa archive to CSV or Parquet")
    p_exp.add_argument("archive", help="Path to .nawa archive")
    p_exp.add_argument("--format", choices=["csv", "parquet"], default="csv")
    p_exp.add_argument("--weight-mode", choices=list(VALID_WEIGHT_MODES), default=None)
    p_exp.add_argument("-o", "--output", required=True, help="Output file path")
    p_exp.set_defaults(func=_cmd_export)

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    _configure_utf8()
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))

