"""GTFS data validation and data-quality reporting without mutating raw files."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import FEATURES_DIR, PROCESSED_DIR, RAW_GTFS_DIR


def load_processed_data(project_dir: Path | str | None = None) -> dict[str, pd.DataFrame]:
    """Load processed GTFS tables."""
    proc = Path(project_dir) / "data" / "processed" if project_dir else PROCESSED_DIR
    return {
        "trips": pd.read_csv(proc / "clean_trips.csv", dtype=str),
        "routes": pd.read_csv(proc / "clean_routes.csv", dtype=str),
        "stops": pd.read_csv(proc / "clean_stops.csv", dtype={"stop_id": str}),
        "stop_times": pd.read_parquet(proc / "clean_stop_times.parquet"),
    }


def generate_data_quality_report() -> dict[str, Any]:
    """Audit raw GTFS, processed tables, and engineered route features."""
    checks: list[dict[str, Any]] = []
    summary: dict[str, Any] = {}

    if (RAW_GTFS_DIR / "routes.txt").exists():
        raw_routes = pd.read_csv(RAW_GTFS_DIR / "routes.txt", dtype=str, low_memory=False)
        raw_trips = pd.read_csv(RAW_GTFS_DIR / "trips.txt", dtype=str, low_memory=False)
        raw_stops = pd.read_csv(RAW_GTFS_DIR / "stops.txt", dtype=str, low_memory=False)
        raw_cal = pd.read_csv(RAW_GTFS_DIR / "calendar.txt", dtype=str, low_memory=False)

        summary["raw_routes"] = int(len(raw_routes))
        summary["raw_trips"] = int(len(raw_trips))
        summary["raw_stops"] = int(len(raw_stops))

        dup_routes = int(raw_routes["route_id"].duplicated().sum())
        dup_trips = int(raw_trips["trip_id"].duplicated().sum())
        dup_stops = int(raw_stops["stop_id"].duplicated().sum())
        checks.append({"check": "Duplicate route_id (raw)", "count": dup_routes, "status": "Pass" if dup_routes == 0 else "Warning"})
        checks.append({"check": "Duplicate trip_id (raw)", "count": dup_trips, "status": "Pass" if dup_trips == 0 else "Warning"})
        checks.append({"check": "Duplicate stop_id (raw)", "count": dup_stops, "status": "Pass" if dup_stops == 0 else "Warning"})

        lat = pd.to_numeric(raw_stops["stop_lat"], errors="coerce")
        lon = pd.to_numeric(raw_stops["stop_lon"], errors="coerce")
        bad_coords = int((lat.isna() | lon.isna() | ~lat.between(-90, 90) | ~lon.between(-180, 180)).sum())
        checks.append({"check": "Invalid stop coordinates (raw)", "count": bad_coords, "status": "Pass" if bad_coords == 0 else "Warning"})

        non_bus = int((raw_routes["route_type"].astype(str) != "3").sum())
        checks.append({"check": "Non-bus routes excluded (route_type != 3)", "count": non_bus, "status": "Filtered"})

        # Check malformed calendar rows and date ranges
        bad_dates = int(
            (
                pd.to_datetime(raw_cal["start_date"], format="%Y%m%d", errors="coerce").isna()
                | pd.to_datetime(raw_cal["end_date"], format="%Y%m%d", errors="coerce").isna()
            ).sum()
        )
        suspicious_sid = int(raw_cal["service_id"].astype(str).str.contains(r"[<>'\"]", regex=True).sum())
        checks.append({"check": "Malformed calendar dates", "count": bad_dates, "status": "Pass" if bad_dates == 0 else "Warning"})
        checks.append({"check": "Suspicious service_id strings in calendar.txt", "count": suspicious_sid, "status": "Pass" if suspicious_sid == 0 else "Flagged"})

        orphan_trips = int((~raw_trips["route_id"].isin(raw_routes["route_id"])).sum())
        checks.append({"check": "Trips missing route_id in routes.txt", "count": orphan_trips, "status": "Pass" if orphan_trips == 0 else "Warning"})

    if (PROCESSED_DIR / "clean_routes.csv").exists():
        cr = pd.read_csv(PROCESSED_DIR / "clean_routes.csv", dtype=str)
        ct = pd.read_csv(PROCESSED_DIR / "clean_trips.csv", dtype=str)
        cs = pd.read_csv(PROCESSED_DIR / "clean_stops.csv", dtype={"stop_id": str})
        summary["clean_routes"] = int(len(cr))
        summary["clean_trips"] = int(len(ct))
        summary["clean_stops"] = int(len(cs))
        no_trip_routes = int((~cr["route_id"].isin(ct["route_id"])).sum())
        checks.append({"check": "Bus routes in clean_routes with 0 trips", "count": no_trip_routes, "status": "Excluded from features"})

    if (FEATURES_DIR / "trip_features.csv").exists():
        tf = pd.read_csv(FEATURES_DIR / "trip_features.csv")
        summary["valid_trips"] = int(len(tf))
        neg_dur = int((tf["duration_min"] <= 0).sum())
        checks.append({"check": "Non-positive trip durations (trip_features)", "count": neg_dur, "status": "Pass" if neg_dur == 0 else "Warning"})

    if (FEATURES_DIR / "route_features.csv").exists():
        rf = pd.read_csv(FEATURES_DIR / "route_features.csv")
        summary["engineered_routes"] = int(len(rf))
        high_speed = int((rf["scheduled_speed_kmh"] > 60).sum())
        low_speed = int((rf["scheduled_speed_kmh"] < 5).sum())
        single_trip = int((rf["trip_count"] <= 1).sum())
        checks.append({"check": "Routes with implausible scheduled speed (>60 km/h)", "count": high_speed, "status": "Pass" if high_speed == 0 else "Flagged"})
        checks.append({"check": "Routes with very low scheduled speed (<5 km/h)", "count": low_speed, "status": "Pass" if low_speed == 0 else "Flagged"})
        checks.append({"check": "Single-trip routes (headway imputed to median)", "count": single_trip, "status": "Documented"})

    return {"summary": summary, "checks": pd.DataFrame(checks)}
