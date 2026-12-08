"""Explainable schedule-based RouteRanker composite scoring."""

from __future__ import annotations

import numpy as np
import pandas as pd

RANKER_WEIGHTS = {
    "frequency": 0.30,
    "headway": 0.25,
    "span": 0.20,
    "coverage": 0.15,
    "duration_efficiency": 0.10,
}

RANKER_COMPONENT_INFO = [
    ("Scheduled Frequency", "trip_count", 0.30, "Higher daily scheduled departures increase score."),
    ("Headway Regularity", "1 / median_headway_min", 0.25, "Shorter departure gaps increase score; single-trip routes receive 0."),
    ("Operating Span", "operating_span_hours", 0.20, "Longer first-to-last departure window increases score."),
    ("Stop Coverage", "unique_stops", 0.15, "More distinct stops served along the route increases score."),
    ("Journey Duration Penalty", "median_trip_duration_min", 0.10, "Shorter end-to-end scheduled runtime scores higher."),
]


def _minmax(series: pd.Series) -> pd.Series:
    s = pd.to_numeric(series, errors="coerce")
    valid = s.dropna()
    if valid.empty or valid.max() <= valid.min():
        return pd.Series(0.0, index=s.index)
    return ((s - valid.min()) / (valid.max() - valid.min())).clip(0.0, 1.0).fillna(0.0)


def compute_routeranker_scores(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute transparent 0–100 RouteRanker schedule score and component breakdown.

    Note: This is strictly a schedule-structure indicator derived from GTFS timetables,
    not an empirical measure of passenger demand, ridership, or operational reliability.
    """
    if df.empty:
        return df.copy()

    out = df.copy()
    trips = pd.to_numeric(out["trip_count"], errors="coerce").fillna(0.0)
    headway = pd.to_numeric(out["median_headway_min"], errors="coerce").fillna(64.0).clip(lower=1.0)
    span = pd.to_numeric(out["operating_span_hours"], errors="coerce").fillna(0.0).clip(lower=0.0)
    stops = pd.to_numeric(out["unique_stops"], errors="coerce").fillna(0.0).clip(lower=0.0)
    duration = pd.to_numeric(out["median_trip_duration_min"], errors="coerce").fillna(out["median_trip_duration_min"].median())

    freq_norm = _minmax(np.log1p(trips))
    # Single-trip routes have no real headway (imputed in preprocessing); assign 0 headway score
    inv_headway = np.where(trips > 1, 1.0 / headway, 0.0)
    headway_norm = _minmax(pd.Series(inv_headway, index=out.index))
    span_norm = _minmax(span)
    coverage_norm = _minmax(stops)
    duration_eff_norm = 1.0 - _minmax(duration)

    out["score_frequency"] = freq_norm * 100.0
    out["score_headway"] = headway_norm * 100.0
    out["score_span"] = span_norm * 100.0
    out["score_coverage"] = coverage_norm * 100.0
    out["score_duration_eff"] = duration_eff_norm * 100.0

    composite = (
        RANKER_WEIGHTS["frequency"] * freq_norm
        + RANKER_WEIGHTS["headway"] * headway_norm
        + RANKER_WEIGHTS["span"] * span_norm
        + RANKER_WEIGHTS["coverage"] * coverage_norm
        + RANKER_WEIGHTS["duration_efficiency"] * duration_eff_norm
    )
    out["routeranker_score"] = (composite * 100.0).round(2)
    out["routeranker_rank"] = out["routeranker_score"].rank(ascending=False, method="min").astype(int)
    out["score_tier"] = pd.cut(
        out["routeranker_score"],
        bins=[-0.01, 35.0, 60.0, 100.01],
        labels=["Low Schedule Intensity", "Moderate Schedule Intensity", "High Schedule Intensity"],
    ).astype(str)
    return out
