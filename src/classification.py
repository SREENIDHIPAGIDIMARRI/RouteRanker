"""Classification model loading and leakage-free train/test split evaluation."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from src.config import CLUSTER_METADATA, MODEL_FEATURES
from src.data_loader import load_model, load_xgboost_bundle
from src.evaluation import evaluate_model
from src.feature_engineering import get_model_features


def load_classifiers() -> dict[str, Any]:
    return {
        "random_forest": load_model("random_forest.pkl"),
        "xgboost_bundle": load_xgboost_bundle(),
    }


def reproduce_train_test_split(df: pd.DataFrame) -> dict[str, Any]:
    """
    Reproduce the exact GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
    used in the training notebook so test evaluation has zero train-test leakage.
    """
    X = get_model_features(df)
    y = df["cluster_id"].astype(int)
    groups = df["route_id"].astype(str)

    split = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
    train_idx, test_idx = next(split.split(X, y, groups))
    return {
        "X_train": X.iloc[train_idx],
        "X_test": X.iloc[test_idx],
        "y_train": y.iloc[train_idx],
        "y_test": y.iloc[test_idx],
        "test_routes": df.iloc[test_idx]["route_id"].astype(str).values,
    }


def evaluate_saved_classifiers(df: pd.DataFrame) -> dict[str, Any]:
    """Evaluate both Random Forest and XGBoost on the identical held-out test split."""
    if df.empty or "cluster_id" not in df.columns:
        return {}

    classifiers = load_classifiers()
    rf_model = classifiers["random_forest"]
    xgb_bundle = classifiers["xgboost_bundle"]
    split_data = reproduce_train_test_split(df)
    X_test = split_data["X_test"]
    y_test = split_data["y_test"]
    classes = sorted(int(c) for c in y_test.unique())

    results: dict[str, Any] = {
        "split_sizes": {"train": len(split_data["X_train"]), "test": len(X_test)},
        "classes": classes,
        "class_names": {c: CLUSTER_METADATA.get(c, {}).get("name", f"Cluster {c}") for c in classes},
        "models": {},
        "comparison_rows": [],
    }

    if rf_model is not None:
        rf_pred = rf_model.predict(X_test).astype(int)
        rf_prob = rf_model.predict_proba(X_test)
        rf_eval = evaluate_model(y_test, rf_pred, labels=classes)
        results["models"]["Random Forest"] = {
            **rf_eval,
            "y_pred": rf_pred,
            "y_prob": rf_prob,
            "source": "models/random_forest.pkl",
        }
        results["comparison_rows"].append({
            "Model": "Random Forest",
            "Accuracy": rf_eval["accuracy"],
            "Weighted Precision": rf_eval["precision"],
            "Weighted Recall": rf_eval["recall"],
            "Weighted F1": rf_eval["f1"],
            "Test Samples": len(y_test),
        })

    if xgb_bundle and "model" in xgb_bundle:
        xgb_model = xgb_bundle["model"]
        enc = xgb_bundle.get("class_encoding", {c: i for i, c in enumerate(classes)})
        inv_enc = {int(v): int(k) for k, v in enc.items()}
        xgb_pred_enc = xgb_model.predict(X_test).astype(int)
        xgb_pred = pd.Series(xgb_pred_enc, index=y_test.index).map(inv_enc).to_numpy()
        xgb_prob_raw = xgb_model.predict_proba(X_test)
        # Reorder probability columns to match `classes` order
        col_order = [enc[c] for c in classes]
        xgb_prob = xgb_prob_raw[:, col_order]
        xgb_eval = evaluate_model(y_test, xgb_pred, labels=classes)
        results["models"]["XGBoost"] = {
            **xgb_eval,
            "y_pred": xgb_pred,
            "y_prob": xgb_prob,
            "source": xgb_bundle.get("source", "xgboost"),
        }
        results["comparison_rows"].append({
            "Model": "XGBoost",
            "Accuracy": xgb_eval["accuracy"],
            "Weighted Precision": xgb_eval["precision"],
            "Weighted Recall": xgb_eval["recall"],
            "Weighted F1": xgb_eval["f1"],
            "Test Samples": len(y_test),
        })

    results["comparison_df"] = pd.DataFrame(results["comparison_rows"])
    results["X_test"] = X_test
    results["y_test"] = y_test
    results["X_train"] = split_data["X_train"]
    results["y_train"] = split_data["y_train"]
    return results
