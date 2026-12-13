"""Portable `.nawa` archive format, corruption detection, CSV/Parquet export, and CLI tests."""
from __future__ import annotations

import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score

import nawacoreset as nc
from nawacoreset.cli import main as cli_main


def test_nawa_roundtrip_bit_exact_and_direct_training_match(tmp_path: Path):
    X, y = make_classification(
        n_samples=1000, n_features=14, weights=[0.90, 0.10], random_state=42
    )
    df = pd.DataFrame(X.astype(np.float32), columns=[f"feat_{i}" for i in range(14)])

    sel = nc.NawaCoresetV2(target_ratio=0.10, random_state=42).fit(df, y)
    archive = tmp_path / "sample_10pct.nawa"
    sel.save(archive, float_dtype="float32", source_name="unit-test-synthetic")

    ok, rep = nc.verify(archive)
    assert ok is True
    assert rep["n_coreset"] == len(sel.X_)

    ds = nc.load(archive)
    assert np.array_equal(ds.X, sel.X_)
    assert np.array_equal(ds.y, sel.y_)
    assert np.array_equal(ds.counts, sel.raw_counts_)
    assert np.array_equal(ds.scales, sel.scales_)
    assert np.allclose(ds.sample_weight(), sel.sample_weight_)
    assert ds.feature_names == [f"feat_{i}" for i in range(14)]

    # Training on loaded .nawa matches direct Online Mode training bit-for-bit
    rf_online = RandomForestClassifier(n_estimators=30, random_state=42).fit(
        sel.X_, sel.y_, sample_weight=sel.sample_weight_
    )
    rf_offline = RandomForestClassifier(n_estimators=30, random_state=42).fit(
        ds.X, ds.y, sample_weight=ds.sample_weight()
    )
    assert np.array_equal(rf_online.predict(X.astype(np.float32)), rf_offline.predict(X.astype(np.float32)))


def test_nawa_float16_compression_and_accuracy(tmp_path: Path):
    X, y = make_classification(
        n_samples=1200, n_features=16, weights=[0.85, 0.15], random_state=7
    )
    sel = nc.NawaCoresetV2(target_ratio=0.10, random_state=7).fit(X, y)
    p32 = sel.save(tmp_path / "f32.nawa", float_dtype="float32")
    p16 = sel.save(tmp_path / "f16.nawa", float_dtype="float16")

    assert p16.stat().st_size < p32.stat().st_size
    ds16 = nc.load(p16, upcast_float32=True)
    assert ds16.X.dtype == np.float32

    m32 = RandomForestClassifier(n_estimators=30, random_state=7).fit(
        sel.X_, sel.y_, sample_weight=sel.sample_weight_
    )
    m16 = RandomForestClassifier(n_estimators=30, random_state=7).fit(
        ds16.X, ds16.y, sample_weight=ds16.sample_weight()
    )
    f1_32 = f1_score(y, m32.predict(X.astype(np.float32)), average="macro")
    f1_16 = f1_score(y, m16.predict(X.astype(np.float32)), average="macro")
    assert abs(f1_32 - f1_16) < 0.03


def test_nawa_tamper_and_version_detection(tmp_path: Path):
    X, y = make_classification(n_samples=400, n_features=6, random_state=1)
    sel = nc.NawaCoresetV2(target_ratio=0.15, random_state=1).fit(X, y)
    orig = sel.save(tmp_path / "clean.nawa")

    # 1. Flip a single byte inside X.npy while keeping a valid ZIP structure
    tampered = tmp_path / "tampered.nawa"
    with zipfile.ZipFile(orig, "r") as zin, zipfile.ZipFile(tampered, "w") as zout:
        for item in zin.infolist():
            raw = bytearray(zin.read(item.filename))
            if item.filename == "X.npy":
                raw[-1] ^= 0xFF
            zout.writestr(item.filename, bytes(raw))

    with pytest.raises(nc.NawaFormatError, match="SHA-256 checksum mismatch"):
        nc.verify(tampered)
    with pytest.raises(nc.NawaFormatError, match="SHA-256 checksum mismatch"):
        nc.load(tampered)

    # 2. Unsupported future major format version with valid checksums
    future_file = tmp_path / "future_v9.nawa"
    with zipfile.ZipFile(orig, "r") as zin, zipfile.ZipFile(future_file, "w") as zout:
        manifest = json.loads(zin.read("manifest.json").decode("utf-8"))
        manifest["format_version"] = "9.0"
        m_bytes = json.dumps(manifest).encode("utf-8")
        checksums = json.loads(zin.read("checksums.json").decode("utf-8"))
        import hashlib

        checksums["manifest.json"] = hashlib.sha256(m_bytes).hexdigest()
        for item in zin.infolist():
            if item.filename == "manifest.json":
                zout.writestr("manifest.json", m_bytes)
            elif item.filename == "checksums.json":
                zout.writestr("checksums.json", json.dumps(checksums).encode("utf-8"))
            else:
                zout.writestr(item.filename, zin.read(item.filename))

    with pytest.raises(nc.NawaFormatError, match="Unsupported .nawa format_version"):
        nc.load(future_file)


def test_csv_and_parquet_export_and_cli_commands(tmp_path: Path):
    X, y = make_classification(
        n_samples=500, n_features=8, weights=[0.85, 0.15], random_state=19
    )
    raw_csv = tmp_path / "input_train.csv"
    df_in = pd.DataFrame(X.astype(np.float32), columns=[f"c{i}" for i in range(8)])
    df_in["y"] = y
    df_in.to_csv(raw_csv, index=False)

    out_nawa = tmp_path / "cli_out.nawa"
    out_csv = tmp_path / "exported.csv"
    out_pq = tmp_path / "exported.parquet"

    assert cli_main(["compress", str(raw_csv), "--target", "y", "--ratio", "0.12", "-o", str(out_nawa)]) == 0
    assert cli_main(["verify", str(out_nawa)]) == 0
    assert cli_main(["info", str(out_nawa)]) == 0
    assert cli_main(["export", str(out_nawa), "--format", "csv", "-o", str(out_csv)]) == 0

    X_exp, y_exp, w_exp = nc.import_exported_csv(out_csv, target_col="y")
    ds = nc.load(out_nawa)
    assert np.allclose(X_exp, ds.X, atol=1e-5)
    assert np.array_equal(y_exp, ds.y)
    assert np.allclose(w_exp, ds.sample_weight(), atol=1e-5)

    try:
        import pyarrow  # noqa: F401

        has_parquet = True
    except ImportError:
        try:
            import fastparquet  # noqa: F401

            has_parquet = True
        except ImportError:
            has_parquet = False

    if has_parquet:
        assert cli_main(["export", str(out_nawa), "--format", "parquet", "-o", str(out_pq)]) == 0
        assert out_pq.is_file()
