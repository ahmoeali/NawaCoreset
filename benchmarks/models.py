"""
Downstream Classifier Factory & Safe Fitting (Phase 0-d).

All hyperparameters are strictly fixed and identical across every coreset and baseline method.
"""
from __future__ import annotations

import time
from typing import Any, Dict, Optional, Tuple

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC

ALL_MODELS = ("logreg", "random_forest", "xgboost", "rbf_svm", "knn")


def build_model(
    model_name: str,
    *,
    use_gpu: bool = False,
    smoke: bool = False,
    seed: int = 42,
    override_params: Optional[Dict[str, Any]] = None,
) -> Tuple[Any, bool]:
    """
    Construct `(estimator, needs_feature_scaling)` for `model_name`.
    """
    extra = dict(override_params or {})
    n_trees = int(extra.pop("n_estimators", 20 if smoke else 100))

    if model_name == "logreg":
        params = dict(max_iter=300 if smoke else 1000, C=1.0, solver="lbfgs", random_state=seed)
        params.update(extra)
        return LogisticRegression(**params), True

    if model_name == "random_forest":
        params = dict(n_estimators=n_trees, random_state=seed, n_jobs=-1)
        params.update(extra)
        return RandomForestClassifier(**params), False

    if model_name == "xgboost":
        import xgboost as xgb

        params = dict(
            n_estimators=n_trees,
            max_depth=5,
            learning_rate=0.10,
            eval_metric="mlogloss",
            tree_method="hist",
            random_state=seed,
            verbosity=0,
        )
        if use_gpu:
            params["device"] = "cuda"
        else:
            params["n_jobs"] = -1
        params.update(extra)
        return xgb.XGBClassifier(**params), False

    if model_name == "rbf_svm":
        params = dict(C=2.0, kernel="rbf", probability=False, cache_size=512, random_state=seed)
        params.update(extra)
        return SVC(**params), True

    if model_name == "knn":
        params = dict(n_neighbors=3 if smoke else 5, n_jobs=-1)
        params.update(extra)
        return KNeighborsClassifier(**params), True

    if model_name == "mlp":
        params = dict(
            hidden_layer_sizes=(64,) if smoke else (128, 64),
            max_iter=80 if smoke else 200,
            early_stopping=True,
            random_state=seed,
        )
        params.update(extra)
        return MLPClassifier(**params), True

    raise ValueError(f"Unknown model_name={model_name!r}")


def fit_and_predict(
    model_name: str,
    X_fit: np.ndarray,
    y_fit: np.ndarray,
    X_eval: np.ndarray,
    *,
    sample_weight: Optional[np.ndarray] = None,
    use_gpu: bool = False,
    smoke: bool = False,
    max_svm_rows: int = 30000,
    seed: int = 42,
    override_params: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Fit `model_name` on `(X_fit, y_fit, sample_weight)` and return predictions, scores,
    and wall-clock `train_time_sec`.

    Pre-registered protocol rule: `rbf_svm` is skipped cleanly when `len(X_fit) > max_svm_rows`.
    """
    if model_name == "rbf_svm" and len(X_fit) > max_svm_rows:
        return {
            "skipped": True,
            "skip_reason": f"n_fit={len(X_fit)} > max_svm_rows={max_svm_rows}",
            "train_time_sec": 0.0,
        }

    # Encode labels to contiguous 0..C-1 for XGBoost compatibility
    le = LabelEncoder()
    y_enc = le.fit_transform(y_fit)
    if len(le.classes_) < 2:
        # Degenerate single-class training set
        only_cls = le.classes_[0]
        preds = np.full(len(X_eval), only_cls)
        scores = np.zeros((len(X_eval), 1), dtype=np.float64)
        return {
            "skipped": False,
            "y_pred": preds,
            "scores": scores,
            "classes": le.classes_,
            "train_time_sec": 0.0,
        }

    model, needs_scaling = build_model(
        model_name, use_gpu=use_gpu, smoke=smoke, seed=seed, override_params=override_params
    )

    if model_name == "knn" and len(X_fit) < model.n_neighbors:
        model.set_params(n_neighbors=max(1, len(X_fit)))

    t0 = time.perf_counter()
    if needs_scaling:
        scaler = StandardScaler()
        Xf = scaler.fit_transform(np.asarray(X_fit, dtype=np.float64))
        Xe = scaler.transform(np.asarray(X_eval, dtype=np.float64))
    else:
        Xf = np.ascontiguousarray(X_fit, dtype=np.float32)
        Xe = np.ascontiguousarray(X_eval, dtype=np.float32)

    # Fit with sample_weight when supported; fall back from CUDA->CPU if GPU unavailable
    w_arr = np.asarray(sample_weight, dtype=np.float32) if sample_weight is not None else None
    try:
        if w_arr is not None and model_name != "knn":
            model.fit(Xf, y_enc, sample_weight=w_arr)
        else:
            model.fit(Xf, y_enc)
    except Exception:
        if model_name == "xgboost" and getattr(model, "device", None) == "cuda":
            model.set_params(device="cpu", n_jobs=-1)
            if w_arr is not None:
                model.fit(Xf, y_enc, sample_weight=w_arr)
            else:
                model.fit(Xf, y_enc)
        else:
            model.fit(Xf, y_enc)

    train_time = time.perf_counter() - t0

    pred_enc = model.predict(Xe)
    y_pred = le.inverse_transform(np.asarray(pred_enc, dtype=np.int64))

    # Extract continuous scores for PR-AUC
    scores: Optional[np.ndarray] = None
    if hasattr(model, "predict_proba"):
        try:
            scores = np.asarray(model.predict_proba(Xe), dtype=np.float64)
        except Exception:
            scores = None
    if scores is None and hasattr(model, "decision_function"):
        try:
            df_val = np.asarray(model.decision_function(Xe), dtype=np.float64)
            if df_val.ndim == 1:
                scores = np.column_stack([-df_val, df_val])
            else:
                scores = df_val
        except Exception:
            scores = None

    return {
        "skipped": False,
        "y_pred": y_pred,
        "scores": scores,
        "classes": le.classes_,
        "train_time_sec": float(train_time),
    }

