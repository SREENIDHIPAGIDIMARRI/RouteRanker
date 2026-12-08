"""Route-level inference preserving exact training feature ordering."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.config import CLUSTER_METADATA, MODEL_FEATURES
from src.data_loader import load_model, load_xgboost_bundle
from src.feature_engineering import get_model_features


def predict_routes(
    route_df: pd.DataFrame,
    model_choice: str = "Random Forest",
    fill_medians: pd.Series | None = None,
) -> pd.DataFrame:
    """Run live inference on one or more routes and return predictions + probabilities."""
    X = get_model_features(route_df, fill_medians=fill_medians)

    if model_choice == "XGBoost":
        bundle = load_xgboost_bundle()
        if not bundle:
            raise FileNotFoundError("XGBoost model artifact not found.")
        model = bundle["model"]
        enc = bundle.get("class_encoding", {0: 0, 1: 1, 2: 2})
        inv_enc = {int(v): int(k) for k, v in enc.items()}
        pred_enc = model.predict(X).astype(int)
        pred_cls = np.array([inv_enc[int(c)] for c in pred_enc], dtype=int)
        probs_raw = model.predict_proba(X)
        classes_sorted = sorted(enc.keys())
        probs = probs_raw[:, [enc[c] for c in classes_sorted]]
    else:
        model = load_model("random_forest.pkl")
        if model is None:
            raise FileNotFoundError("Random Forest model artifact not found.")
        pred_cls = model.predict(X).astype(int)
        probs = model.predict_proba(X)
        classes_sorted = [int(c) for c in model.classes_]

    out = pd.DataFrame(index=route_df.index)
    if "route_id" in route_df.columns:
        out["route_id"] = route_df["route_id"].values
    out["predicted_cluster"] = pred_cls
    out["predicted_label"] = [
        CLUSTER_METADATA.get(int(c), {}).get("name", f"Cluster {c}") for c in pred_cls
    ]
    out["efficiency_tier"] = [
        CLUSTER_METADATA.get(int(c), {}).get("tier", "Unassigned") for c in pred_cls
    ]
    out["confidence"] = probs.max(axis=1)
    for idx, c in enumerate(classes_sorted):
        out[f"prob_cluster_{c}"] = probs[:, idx]
    return out


def explain_route_prediction_text(row: pd.Series, pred_row: pd.Series) -> str:
    """Concise, data-grounded summary of why a route fits its predicted profile."""
    cls = int(pred_row["predicted_cluster"])
    conf = float(pred_row["confidence"]) * 100.0
    label = pred_row["predicted_label"]
    trips = int(row.get("trip_count", 0))
    headway = float(row.get("median_headway_min", 0))
    dur = float(row.get("median_trip_duration_min", 0))
    dist = float(row.get("median_trip_distance_km", 0))
    return (
        f"Assigned to **{label}** (Cluster {cls}, {conf:.1f}% model confidence): "
        f"{trips} scheduled trips, {headway:.1f} min median headway, "
        f"{dur:.0f} min median duration over {dist:.1f} km."
    )
