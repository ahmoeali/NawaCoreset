"""API compatibility (`scikit-learn`, `imbalanced-learn`) and Gate 1 V2.0 reproduction tests."""
from __future__ import annotations

import numpy as np
from sklearn.base import clone
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from nawacoreset import CoresetClassifier, NawaCoresetV2, evaluate_coreset_quality


def test_sklearn_clone_and_coreset_classifier():
    sel = NawaCoresetV2(target_ratio=0.12, min_scale=0.15, weight_mode="adaptive_log", random_state=9)
    cloned = clone(sel)
    assert cloned.get_params() == sel.get_params()

    X, y = make_classification(
        n_samples=800, n_features=12, weights=[0.88, 0.12], random_state=9
    )
    clf = CoresetClassifier(
        coreset=NawaCoresetV2(target_ratio=0.15, random_state=9),
        estimator=LogisticRegression(max_iter=500, random_state=9),
    )
    clf.fit(X, y)
    preds = clf.predict(X)
    probs = clf.predict_proba(X)
    assert preds.shape == (len(X),)
    assert probs.shape == (len(X), 2)


def test_imblearn_pipeline_compatibility():
    try:
        from imblearn.pipeline import Pipeline as ImbPipeline
    except ImportError:
        # imblearn optional on lightweight dev machines; still test fit_resample contract
        X, y = make_classification(n_samples=400, n_features=8, random_state=3)
        X_c, y_c = NawaCoresetV2(target_ratio=0.15).fit_resample(X, y)
        assert len(X_c) < len(X) and len(X_c) == len(y_c)
        return

    X, y = make_classification(n_samples=500, n_features=10, weights=[0.85, 0.15], random_state=3)
    pipe = ImbPipeline([
        ("coreset", NawaCoresetV2(target_ratio=0.15, random_state=3)),
        ("clf", LogisticRegression(max_iter=500, random_state=3)),
    ])
    pipe.fit(X, y)
    preds = pipe.predict(X)
    assert preds.shape == (len(X),)


def test_gate1_v20_preset_reproduces_archived_v20_within_0_1_pct():
    """
    Gate 1 Requirement:
    `NawaCoresetV2.v20_preset(...)` must reproduce the archived V2.0
    `compress_v2_stratified` implementation within <= 0.1% Macro-F1 deviation.
    """
    from experiments.multi_domain_generalization import compress_v2_stratified

    X, y = make_classification(
        n_samples=3000,
        n_features=20,
        n_informative=12,
        n_classes=3,
        weights=[0.80, 0.15, 0.05],
        class_sep=0.9,
        random_state=42,
    )
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr).astype(np.float32)
    X_te_s = scaler.transform(X_te).astype(np.float32)
    y_tr_i = y_tr.astype(np.int32)

    X_old, y_old, w_old = compress_v2_stratified(X_tr_s, y_tr_i, keep_budget=0.10)
    sel_v20 = NawaCoresetV2.v20_preset(target_ratio=0.10, standardize=False, random_state=42).fit(
        X_tr_s, y_tr_i
    )

    clf_old = LogisticRegression(max_iter=1000, random_state=42).fit(X_old, y_old, sample_weight=w_old)
    clf_new = LogisticRegression(max_iter=1000, random_state=42).fit(
        sel_v20.X_, sel_v20.y_, sample_weight=sel_v20.sample_weight_
    )

    f1_old = f1_score(y_te, clf_old.predict(X_te_s), average="macro")
    f1_new = f1_score(y_te, clf_new.predict(X_te_s), average="macro")
    assert abs(f1_old - f1_new) <= 0.001, f"V2.0 mismatch: old={f1_old:.5f} vs new={f1_new:.5f}"


def test_intrinsic_diagnostics_suite():
    X, y = make_classification(
        n_samples=600, n_features=10, weights=[0.85, 0.15], random_state=21
    )
    sel = NawaCoresetV2(target_ratio=0.15, label_safe_radius=0.45, random_state=21).fit(X, y)
    qual = evaluate_coreset_quality(X, y, sel.X_, sel.y_, sel.raw_counts_, seed=21)
    assert qual["label_flip_rate"] == 0.0
    assert 0.0 <= qual["boundary_coverage"] <= 1.0
    assert qual["per_class_mmd"] >= 0.0
    assert qual["loss_rel_error_sup"] >= 0.0


def test_phase2_protocol_lock_prevents_heldout_leakage():
    import pytest
    from benchmarks.datasets import iter_dataset_folds

    with pytest.raises(RuntimeError, match="Protocol Lock Violation"):
        next(iter_dataset_folds("chb_mit", evaluation_mode="dev_val"))
    with pytest.raises(RuntimeError, match="Protocol Lock Violation"):
        next(iter_dataset_folds("covertype", evaluation_mode="dev_val"))

