"""Feature extraction, hourly service patterns, and strict model-feature ordering."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import MODEL_FEATURES


def get_model_features(df: pd.DataFrame, fill_medians: pd.Series | None = None) -> pd.DataFrame:
    """Return DataFrame strictly ordered by MODEL_FEATURES with clean numeric imputation."""
    missing = [col for col in MODEL_FEATURES if col not in df.columns]
    if missing:
        raise KeyError(f"Missing required model feature columns: {missing}")

    X = df[MODEL_FEATURES].copy()
    for col in MODEL_FEATURES:
        X[col] = pd.to_numeric(X[col], errors="coerce")
    X = X.replace([np.inf, -np.inf], np.nan)
    medians = fill_medians if fill_medians is not None else X.median().fillna(0.0)
    return X.fillna(medians)


def compute_hourly_service_profile(
    trip_features: pd.DataFrame,
    route_ids: set[str] | list[str] | None = None,
) -> pd.DataFrame:
    """Aggregate scheduled trip departures by hour of day and service period."""
    if trip_features.empty:
        return pd.DataFrame(columns=["hour", "trip_count", "period"])

    tf = trip_features.copy()
    if route_ids is not None:
        allowed = set(str(r) for r in route_ids)
        tf = tf[tf["route_id"].astype(str).isin(allowed)]

    if tf.empty:
        return pd.DataFrame(columns=["hour", "trip_count", "period"])

    tf["hour"] = ((pd.to_numeric(tf["start_sec"], errors="coerce") // 3600) % 24).astype("Int64")
    tf = tf.dropna(subset=["hour"])
    tf["hour"] = tf["hour"].astype(int)

    counts = (
        tf.groupby("hour")["trip_id"]
        .count()
        .reindex(range(24), fill_value=0)
        .reset_index()
        .rename(columns={"trip_id": "trip_count"})
    )

    def _period(h: int) -> str:
        if h in (7, 8, 9, 17, 18, 19):
            return "Peak (07–09, 17–19)"
        if 10 <= h <= 16:
            return "Midday Off-Peak (10–16)"
        return "Early / Late Off-Peak"

    counts["period"] = counts["hour"].map(_period)
    return counts


def assign_service_period_bucket(df: pd.DataFrame) -> pd.Series:
    """Categorize each route by its scheduled peak-departure concentration."""
    if df.empty or "peak_departure_share" not in df.columns:
        return pd.Series(dtype=str)
    share = pd.to_numeric(df["peak_departure_share"], errors="coerce").fillna(0.0)
    return pd.Series(
        np.where(
            share >= 0.40,
            "Peak-Concentrated (>=40%)",
            np.where(share >= 0.20, "Balanced All-Day (20–39%)", "Off-Peak / Low-Peak (<20%)"),
        ),
        index=df.index,
    )
