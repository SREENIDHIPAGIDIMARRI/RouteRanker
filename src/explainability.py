"""SHAP Explainable AI integration for XGBoost and Random Forest classifiers."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import shap

from src.config import FEATURE_LABELS, MODEL_FEATURES
from src.data_loader import load_model, load_xgboost_bundle
from src.feature_engineering import get_model_features


def _extract_class_shap_matrix(shap_vals: Any, class_idx: int) -> np.ndarray:
    """Normalize SHAP output across TreeExplainer return shapes to (n_samples, n_features)."""
    if isinstance(shap_vals, list):
        return np.asarray(shap_vals[class_idx], dtype=float)
    arr = np.asarray(shap_vals, dtype=float)
    if arr.ndim == 3:
        return arr[:, :, class_idx]
    return arr


def _extract_expected_value(expected_val: Any, class_idx: int) -> float:
    arr = np.atleast_1d(np.asarray(expected_val, dtype=float))
    if len(arr) > class_idx:
        return float(arr[class_idx])
    return float(arr[0])


def compute_global_shap(
    df: pd.DataFrame,
    model_choice: str = "XGBoost",
    sample_size: int = 250,
) -> dict[str, Any]:
    """Compute global SHAP feature importance and summary points on a reproducible sample."""
    if df.empty:
        return {}

    X_all = get_model_features(df)
    sample_n = min(sample_size, len(X_all))
    X_sample = X_all.sample(n=sample_n, random_state=42) if len(X_all) > sample_n else X_all

    if model_choice == "XGBoost":
        bundle = load_xgboost_bundle()
        if not bundle:
            return {}
        model = bundle["model"]
        enc = bundle.get("class_encoding", {0: 0, 1: 1, 2: 2})
        classes = sorted(enc.keys())
        class_pos_map = {c: enc[c] for c in classes}
    else:
        model = load_model("random_forest.pkl")
        if model is None:
            return {}
        classes = [int(c) for c in model.classes_]
        class_pos_map = {c: idx for idx, c in enumerate(classes)}

    explainer = shap.TreeExplainer(model)
    shap_vals = explainer.shap_values(X_sample)

    # Mean |SHAP| across all classes and samples
    per_class_abs = []
    per_class_matrices = {}
    for c in classes:
        mat = _extract_class_shap_matrix(shap_vals, class_pos_map[c])
        per_class_matrices[c] = mat
        per_class_abs.append(np.abs(mat).mean(axis=0))

    mean_abs = np.mean(per_class_abs, axis=0)
    importance_df = (
        pd.DataFrame(
            {
                "feature": MODEL_FEATURES,
                "label": [FEATURE_LABELS[f] for f in MODEL_FEATURES],
                "mean_abs_shap": mean_abs,
            }
        )
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )

    return {
        "model_choice": model_choice,
        "X_sample": X_sample,
        "classes": classes,
        "importance_df": importance_df,
        "per_class_matrices": per_class_matrices,
        "expected_values": {c: _extract_expected_value(explainer.expected_value, class_pos_map[c]) for c in classes},
    }


def explain_single_route_shap(
    route_row: pd.DataFrame,
    fill_medians: pd.Series,
    model_choice: str = "XGBoost",
) -> dict[str, Any]:
    """Compute local SHAP feature contributions for a single route's predicted class."""
    X_one = get_model_features(route_row, fill_medians=fill_medians).iloc[[0]]

    if model_choice == "XGBoost":
        bundle = load_xgboost_bundle()
        if not bundle:
            return {}
        model = bundle["model"]
        enc = bundle.get("class_encoding", {0: 0, 1: 1, 2: 2})
        inv_enc = {int(v): int(k) for k, v in enc.items()}
        pred_enc = int(model.predict(X_one)[0])
        pred_cluster = inv_enc[pred_enc]
        probs = model.predict_proba(X_one)[0]
        target_idx = pred_enc
    else:
        model = load_model("random_forest.pkl")
        if model is None:
            return {}
        pred_cluster = int(model.predict(X_one)[0])
        probs = model.predict_proba(X_one)[0]
        target_idx = list(model.classes_).index(pred_cluster)

    explainer = shap.TreeExplainer(model)
    shap_vals = explainer.shap_values(X_one)
    contrib = _extract_class_shap_matrix(shap_vals, target_idx)[0]
    base_val = _extract_expected_value(explainer.expected_value, target_idx)

    contrib_df = (
        pd.DataFrame(
            {
                "feature": MODEL_FEATURES,
                "label": [FEATURE_LABELS[f] for f in MODEL_FEATURES],
                "value": X_one.iloc[0].values,
                "shap_value": contrib,
                "abs_shap": np.abs(contrib),
            }
        )
        .sort_values("abs_shap", ascending=False)
        .reset_index(drop=True)
    )

    return {
        "predicted_cluster": pred_cluster,
        "confidence": float(np.max(probs)),
        "base_value": base_val,
        "shap_sum": float(base_val + np.sum(contrib)),
        "contributions": contrib_df,
    }
