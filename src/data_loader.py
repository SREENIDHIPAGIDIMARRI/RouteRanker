"""Unified, fault-tolerant data and model artifact loaders for RouteRanker."""

from __future__ import annotations

import json
import logging
import warnings
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from xgboost import XGBClassifier

from src.config import (
    CLUSTER_METADATA,
    FEATURES_DIR,
    MODEL_FEATURES,
    MODELS_DIR,
    OUTPUTS_DIR,
    PROCESSED_DIR,
    RAW_GTFS_DIR,
    ROUTE_TYPE_LABELS,
)

logger = logging.getLogger(__name__)


def load_csv(path: Path, dtype: dict[str, Any] | str | None = None) -> pd.DataFrame:
    """Safely load a CSV file; return empty DataFrame if missing."""
    path = Path(path)
    if not path.exists():
        logger.warning("Missing CSV file: %s", path)
        return pd.DataFrame()
    return pd.read_csv(path, dtype=dtype, low_memory=False)


def load_parquet(path: Path) -> pd.DataFrame:
    """Safely load a Parquet file; return empty DataFrame if missing."""
    path = Path(path)
    if not path.exists():
        logger.warning("Missing Parquet file: %s", path)
        return pd.DataFrame()
    return pd.read_parquet(path)


def load_model(filename: str) -> Any:
    """Load a pickled sklearn/joblib artifact, suppressing cross-version noise safely."""
    path = MODELS_DIR / filename
    if not path.exists():
        logger.warning("Model artifact not found: %s", path)
        return None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return joblib.load(path)


def load_xgboost_bundle() -> dict[str, Any]:
    """Load XGBoost classifier from xgboost.pkl or compatible JSON fallback."""
    pkl_path = MODELS_DIR / "xgboost.pkl"
    if pkl_path.exists():
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                bundle = joblib.load(pkl_path)
            if isinstance(bundle, dict) and "model" in bundle:
                return {**bundle, "source": "models/xgboost.pkl"}
        except Exception as exc:
            logger.info("xgboost.pkl incompatible with local xgboost (%s); using JSON fallback.", exc)

    json_path = MODELS_DIR / "xgboost_compat.json"
    meta_path = MODELS_DIR / "xgboost_meta.json"
    if json_path.exists():
        model = XGBClassifier()
        model.load_model(json_path)
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        enc_raw = meta.get("class_encoding", {"0": 0, "1": 1, "2": 2})
        enc = {int(k): int(v) for k, v in enc_raw.items()}
        return {
            "model": model,
            "class_encoding": enc,
            "features": meta.get("features", MODEL_FEATURES),
            "source": "models/xgboost_compat.json (XGBoost 3.x compatible)",
        }
    return {}


def load_route_features() -> pd.DataFrame:
    return load_csv(FEATURES_DIR / "route_features.csv", dtype={"route_id": str})


def load_trip_features() -> pd.DataFrame:
    return load_csv(FEATURES_DIR / "trip_features.csv", dtype={"route_id": str, "trip_id": str})


def load_clusters() -> pd.DataFrame:
    return load_csv(FEATURES_DIR / "route_clusters.csv", dtype={"route_id": str})


def load_clean_routes() -> pd.DataFrame:
    return load_csv(PROCESSED_DIR / "clean_routes.csv", dtype=str)


def load_clean_trips() -> pd.DataFrame:
    return load_csv(PROCESSED_DIR / "clean_trips.csv", dtype=str)


def load_clean_stops() -> pd.DataFrame:
    return load_csv(PROCESSED_DIR / "clean_stops.csv", dtype={"stop_id": str})


def load_clean_stop_times() -> pd.DataFrame:
    return load_parquet(PROCESSED_DIR / "clean_stop_times.parquet")


def load_inference() -> pd.DataFrame:
    return load_csv(OUTPUTS_DIR / "route_inference.csv", dtype={"route_id": str})


def load_recommendations() -> pd.DataFrame:
    return load_csv(OUTPUTS_DIR / "route_recommendations.csv", dtype={"route_id": str})


def load_optimization() -> pd.DataFrame:
    return load_csv(OUTPUTS_DIR / "optimization_scenarios.csv", dtype={"route_id": str})


def load_metrics() -> pd.DataFrame:
    return load_csv(OUTPUTS_DIR / "classification_metrics.csv")


def load_kmeans_metrics() -> pd.DataFrame:
    return load_csv(OUTPUTS_DIR / "kmeans_metrics.csv")


def load_cluster_profiles() -> pd.DataFrame:
    return load_csv(OUTPUTS_DIR / "cluster_profiles.csv")


def load_feature_importance() -> pd.DataFrame:
    df = load_csv(OUTPUTS_DIR / "rf_feature_importance.csv")
    if not df.empty and len(df.columns) == 2:
        df.columns = ["feature", "importance"]
    return df


def load_master_routes() -> pd.DataFrame:
    """Build the unified route-level dataset shared across all 5 modules."""
    rf = load_route_features()
    if rf.empty:
        return pd.DataFrame()

    rf["route_id"] = rf["route_id"].astype(str).str.strip()
    rf["route_short_name"] = rf.get("route_short_name", pd.Series("", index=rf.index)).fillna("").astype(str)
    rf["route_long_name"] = rf.get("route_long_name", pd.Series("", index=rf.index)).fillna("").astype(str)

    clusters = load_clusters()
    if not clusters.empty and "cluster_id" in clusters.columns:
        clusters["route_id"] = clusters["route_id"].astype(str).str.strip()
        rf = rf.merge(
            clusters[["route_id", "cluster_id"]].drop_duplicates("route_id"),
            on="route_id",
            how="left",
        )
    else:
        rf["cluster_id"] = np.nan

    rf["cluster_label"] = rf["cluster_id"].map(
        lambda c: CLUSTER_METADATA.get(int(c), {}).get("name", "Unassigned")
        if pd.notna(c)
        else "Unassigned"
    )
    rf["efficiency_group"] = rf["cluster_id"].map(
        lambda c: CLUSTER_METADATA.get(int(c), {}).get("tier", "Unassigned")
        if pd.notna(c)
        else "Unassigned"
    )

    clean_routes = load_clean_routes()
    if not clean_routes.empty:
        clean_routes["route_id"] = clean_routes["route_id"].astype(str).str.strip()
        meta_cols = [c for c in ["route_id", "route_type", "agency_id"] if c in clean_routes.columns]
        rf = rf.merge(clean_routes[meta_cols].drop_duplicates("route_id"), on="route_id", how="left")
    if "route_type" not in rf.columns:
        rf["route_type"] = "3"
    rf["route_type"] = rf["route_type"].fillna("3").astype(str)
    rf["route_type_name"] = rf["route_type"].map(lambda t: ROUTE_TYPE_LABELS.get(str(t), f"Type {t}"))

    trips = load_clean_trips()
    if not trips.empty:
        trips["route_id"] = trips["route_id"].astype(str).str.strip()
        trip_meta = (
            trips.groupby("route_id")
            .agg(
                primary_service_id=("service_id", lambda s: s.mode().iloc[0] if len(s.mode()) else "Unknown"),
                direction_count=("direction_id", "nunique"),
            )
            .reset_index()
        )
        rf = rf.merge(trip_meta, on="route_id", how="left")
    else:
        rf["primary_service_id"] = "Unknown"
        rf["direction_count"] = 1

    inf = load_inference()
    if not inf.empty:
        inf["route_id"] = inf["route_id"].astype(str).str.strip()
        rf = rf.merge(
            inf[["route_id", "predicted_cluster", "confidence"]].drop_duplicates("route_id"),
            on="route_id",
            how="left",
        )

    # Track single-trip routes explicitly because median_headway_min was imputed to 64.0 in Colab
    rf["is_single_trip"] = rf["trip_count"].astype(float) <= 1
    rf["display_name"] = np.where(
        rf["route_short_name"].str.len() > 0,
        rf["route_short_name"] + " — " + rf["route_long_name"],
        rf["route_id"],
    )
    return rf


def get_dataset_inventory() -> dict[str, Any]:
    """Return status and timestamps of required files for sidebar & health checks."""
    required = {
        "route_features": FEATURES_DIR / "route_features.csv",
        "route_clusters": FEATURES_DIR / "route_clusters.csv",
        "trip_features": FEATURES_DIR / "trip_features.csv",
        "clean_routes": PROCESSED_DIR / "clean_routes.csv",
        "clean_trips": PROCESSED_DIR / "clean_trips.csv",
        "clean_stops": PROCESSED_DIR / "clean_stops.csv",
        "clean_stop_times": PROCESSED_DIR / "clean_stop_times.parquet",
        "kmeans_model": MODELS_DIR / "kmeans.pkl",
        "dbscan_model": MODELS_DIR / "dbscan.pkl",
        "rf_model": MODELS_DIR / "random_forest.pkl",
        "scaler": MODELS_DIR / "scaler.pkl",
    }
    status = {}
    latest_mtime = 0.0
    for key, p in required.items():
        exists = p.exists()
        status[key] = exists
        if exists:
            latest_mtime = max(latest_mtime, p.stat().st_mtime)

    xgb_ok = (MODELS_DIR / "xgboost.pkl").exists() or (MODELS_DIR / "xgboost_compat.json").exists()
    status["xgboost_model"] = xgb_ok
    raw_gtfs_ok = (RAW_GTFS_DIR / "routes.txt").exists()
    status["raw_gtfs"] = raw_gtfs_ok

    return {
        "status": status,
        "missing": [k for k, ok in status.items() if not ok and k != "raw_gtfs"],
        "all_ready": all(ok for k, ok in status.items() if k != "raw_gtfs"),
        "latest_mtime": latest_mtime,
    }
