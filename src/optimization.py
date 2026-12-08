"""Schedule-based scenario evaluation and constraint-aware optimization engine."""

from __future__ import annotations

from itertools import product
from typing import Any

import numpy as np
import pandas as pd

OBJECTIVE_DOCUMENTATION = {
    "formula": (
        "J = 100 * (0.30*S_freq + 0.25*S_headway + 0.20*S_span + 0.15*S_stops "
        "+ 0.10*(1 - P_duration) - 0.05*P_overlap)"
    ),
    "weights": {
        "Scheduled Frequency (S_freq)": 0.30,
        "Headway Regularity (S_headway)": 0.25,
        "Operating Span Coverage (S_span)": 0.20,
        "Stop Coverage (S_stops)": 0.15,
        "Journey Duration Efficiency (1 - P_duration)": 0.10,
        "Overlap Redundancy Penalty (-P_overlap)": -0.05,
    },
    "assumptions": [
        "Proxy objective evaluates timetable structure only; it does not measure passenger demand or ridership.",
        "Single-trip routes (trip_count <= 1) receive S_headway = 0 because departure gaps are undefined.",
        "Implied concurrent vehicles = ceil((trips * duration_min) / max(span_hours * 60, 60)).",
    ],
}


def compute_network_reference(df: pd.DataFrame) -> dict[str, float]:
    """Compute reference normalization bounds from the full route dataset."""
    return {
        "max_trips": float(max(1.0, pd.to_numeric(df["trip_count"], errors="coerce").max())),
        "min_headway": float(max(2.0, pd.to_numeric(df["median_headway_min"], errors="coerce").clip(lower=2.0).min())),
        "max_stops": float(max(2.0, pd.to_numeric(df["unique_stops"], errors="coerce").max())),
        "max_duration": float(max(30.0, pd.to_numeric(df["median_trip_duration_min"], errors="coerce").max())),
    }


def evaluate_schedule_scenario(
    route_row: pd.Series,
    ref: dict[str, float],
    scenario_name: str,
    new_trips: int,
    new_headway_min: float,
    new_span_hours: float,
    new_stops: int,
    duration_factor: float = 1.0,
    max_overlap_jaccard: float = 0.0,
    max_fleet_expansion: float = 1.6,
) -> dict[str, Any]:
    """Evaluate a single schedule scenario with objective components and operational constraints."""
    base_trips = max(1, int(round(float(route_row["trip_count"]))))
    base_dur = max(1.0, float(route_row["median_trip_duration_min"]))
    base_span = max(0.5, float(route_row["operating_span_hours"])) if base_trips > 1 else 1.0
    base_stops = max(2, int(round(float(route_row["unique_stops"]))))

    trips = max(1, int(round(new_trips)))
    headway = max(1.0, float(new_headway_min))
    span = float(np.clip(new_span_hours, 0.0, 24.0))
    stops = max(2, int(round(new_stops)))
    duration = max(2.0, base_dur * float(duration_factor))

    # Normalized objective components
    s_freq = min(1.0, np.log1p(trips) / np.log1p(ref["max_trips"]))
    s_headway = min(1.0, (1.0 / headway) / (1.0 / ref["min_headway"])) if trips > 1 else 0.0
    s_span = min(1.0, span / 24.0) if trips > 1 else 0.0
    s_stops = min(1.0, stops / ref["max_stops"])
    p_dur = min(1.0, duration / ref["max_duration"])
    p_ovl = float(np.clip(max_overlap_jaccard, 0.0, 1.0))

    raw_score = (
        0.30 * s_freq
        + 0.25 * s_headway
        + 0.20 * s_span
        + 0.15 * s_stops
        + 0.10 * (1.0 - p_dur)
        - 0.05 * p_ovl
    )
    score = round(float(np.clip(raw_score, 0.0, 1.0) * 100.0), 2)

    # Operational feasibility & schedule consistency constraints
    base_fleet = max(1, int(np.ceil((base_trips * base_dur) / max(base_span * 60.0, 60.0))))
    sim_span_eff = max(span, 1.0)
    sim_fleet = max(1, int(np.ceil((trips * duration) / max(sim_span_eff * 60.0, 60.0))))

    violations: list[str] = []
    if trips > 1 and headway < 4.0:
        violations.append("Headway < 4 min (high bunching risk)")
    if trips > 1 and headway > 180.0:
        violations.append("Headway > 180 min (sparse service)")
    if trips >= 2 and span < 0.5:
        violations.append("Operating span < 0.5 hr for multi-trip route")
    if trips >= 2 and sim_span_eff * 60.0 < 0.35 * (trips - 1) * headway:
        violations.append("Span insufficient for trips × headway")
    if sim_fleet > max(base_fleet + 2, int(np.ceil(base_fleet * max_fleet_expansion))):
        violations.append(f"Fleet jump ({base_fleet} -> {sim_fleet} buses)")
    if abs(stops - base_stops) > 5:
        violations.append("Stop delta > ±5 stops (requires physical survey)")

    return {
        "scenario": scenario_name,
        "trips": trips,
        "headway_min": round(headway, 1),
        "span_hours": round(span, 2),
        "stops": stops,
        "duration_min": round(duration, 1),
        "est_vehicles": sim_fleet,
        "objective_score": score,
        "s_freq": round(s_freq * 100, 1),
        "s_headway": round(s_headway * 100, 1),
        "s_span": round(s_span * 100, 1),
        "s_stops": round(s_stops * 100, 1),
        "feasible": len(violations) == 0,
        "violations": "; ".join(violations) if violations else "None",
    }


def generate_route_scenarios(
    route_row: pd.Series,
    ref: dict[str, float],
    user_params: dict[str, Any],
    max_overlap_jaccard: float = 0.0,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Generate Baseline, Conservative, Increased-Frequency, Reduced-Frequency,
    User-Defined, and Best-Feasible scenarios for a selected route.
    """
    base_trips = max(1, int(round(float(route_row["trip_count"]))))
    base_hw = max(1.0, float(route_row["median_headway_min"]))
    base_span = float(route_row["operating_span_hours"])
    base_stops = max(2, int(round(float(route_row["unique_stops"]))))

    baseline = evaluate_schedule_scenario(
        route_row, ref, "Baseline",
        new_trips=base_trips, new_headway_min=base_hw,
        new_span_hours=base_span, new_stops=base_stops,
        max_overlap_jaccard=max_overlap_jaccard,
    )

    conservative = evaluate_schedule_scenario(
        route_row, ref, "Conservative",
        new_trips=max(base_trips + (1 if base_trips < 20 else round(base_trips * 0.05)), base_trips),
        new_headway_min=max(4.0, base_hw * 0.95),
        new_span_hours=min(24.0, (base_span if base_trips > 1 else 2.0) + 0.5),
        new_stops=base_stops,
        max_overlap_jaccard=max_overlap_jaccard,
    )

    increased = evaluate_schedule_scenario(
        route_row, ref, "Increased-Frequency",
        new_trips=max(base_trips + 2, round(base_trips * 1.20)),
        new_headway_min=max(4.0, base_hw * 0.85),
        new_span_hours=min(24.0, (base_span if base_trips > 1 else 4.0) + 1.5),
        new_stops=base_stops,
        max_overlap_jaccard=max_overlap_jaccard,
    )

    reduced = evaluate_schedule_scenario(
        route_row, ref, "Reduced-Frequency",
        new_trips=max(1, round(base_trips * 0.85)),
        new_headway_min=min(180.0, base_hw * 1.15),
        new_span_hours=max(0.5, base_span - 1.0),
        new_stops=base_stops,
        max_overlap_jaccard=max_overlap_jaccard,
    )

    user_scen = evaluate_schedule_scenario(
        route_row, ref, "User-Defined",
        new_trips=user_params["trips"],
        new_headway_min=user_params["headway_min"],
        new_span_hours=user_params["span_hours"],
        new_stops=base_stops + int(user_params["stop_delta"]),
        duration_factor=user_params.get("duration_factor", 1.0),
        max_overlap_jaccard=max_overlap_jaccard,
    )

    # Search feasible local grid to find the highest-scoring feasible option
    grid_rows = []
    for tm, hm, sd, span_d in product([0.90, 1.00, 1.10, 1.20], [0.85, 0.95, 1.00], [0, 1], [0.0, 1.0, 2.0]):
        cand = evaluate_schedule_scenario(
            route_row, ref, "Optimal Feasible",
            new_trips=max(1, round(base_trips * tm)) + (1 if tm > 1 and base_trips < 5 else 0),
            new_headway_min=max(4.0, base_hw * hm),
            new_span_hours=min(24.0, (base_span if base_trips > 1 else 2.0) + span_d),
            new_stops=base_stops + sd,
            max_overlap_jaccard=max_overlap_jaccard,
        )
        if cand["feasible"]:
            grid_rows.append(cand)

    best_feasible = (
        max(grid_rows, key=lambda r: r["objective_score"])
        if grid_rows
        else {**baseline, "scenario": "Optimal Feasible"}
    )

    all_scenarios = [baseline, conservative, increased, reduced, user_scen, best_feasible]
    df_out = pd.DataFrame(all_scenarios)
    base_score = baseline["objective_score"]
    df_out["score_delta"] = (df_out["objective_score"] - base_score).round(2)
    df_out["score_pct_change"] = np.where(
        base_score > 0,
        ((df_out["objective_score"] - base_score) / base_score * 100.0).round(1),
        0.0,
    )
    return df_out, best_feasible
