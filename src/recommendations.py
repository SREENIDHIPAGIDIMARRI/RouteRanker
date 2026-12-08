"""Explainable, evidence-grounded route recommendation engine."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.optimization import compute_network_reference, evaluate_schedule_scenario


def build_structured_recommendations(
    routes_df: pd.DataFrame,
    saved_recs: pd.DataFrame | None = None,
    overlap_pairs: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """
    Generate structured 8-field recommendations for every route from actual schedule metrics,
    saved optimization deltas, and stop-overlap findings.
    """
    if routes_df.empty:
        return pd.DataFrame()

    df = routes_df.copy()
    ref = compute_network_reference(df)

    # Map highest overlap partner per route if overlap pairs are provided
    top_overlap: dict[str, tuple[str, float, int]] = {}
    if overlap_pairs is not None and not overlap_pairs.empty:
        for _, r in overlap_pairs.iterrows():
            ra, rb = str(r["route_a"]), str(r["route_b"])
            jac, shared = float(r["jaccard_similarity"]), int(r["shared_stops"])
            if ra not in top_overlap or jac > top_overlap[ra][1]:
                top_overlap[ra] = (rb, jac, shared)
            if rb not in top_overlap or jac > top_overlap[rb][1]:
                top_overlap[rb] = (ra, jac, shared)

    q75_trips = float(df["trip_count"].quantile(0.75))
    q90_dur = float(df["median_trip_duration_min"].quantile(0.90))
    q10_stops = float(df["unique_stops"].quantile(0.10))

    opt_lookup: dict[str, float] = {}
    if saved_recs is not None and not saved_recs.empty and "score_change" in saved_recs.columns:
        opt_lookup = saved_recs.set_index("route_id")["score_change"].to_dict()

    records: list[dict[str, Any]] = []
    for _, row in df.iterrows():
        rid = str(row["route_id"])
        trips = int(row["trip_count"])
        headway = float(row["median_headway_min"])
        dur = float(row["median_trip_duration_min"])
        stops = int(row["unique_stops"])
        span = float(row["operating_span_hours"])
        dist = float(row["median_trip_distance_km"])
        ovl = top_overlap.get(rid)

        # Evaluate a concrete conservative improvement scenario using our optimization engine
        base_eval = evaluate_schedule_scenario(
            row, ref, "Baseline", trips, headway, span, stops,
            max_overlap_jaccard=ovl[1] if ovl else 0.0,
        )
        prop_eval = evaluate_schedule_scenario(
            row, ref, "Proposed",
            new_trips=max(trips + (1 if trips < 10 else round(trips * 0.10)), trips),
            new_headway_min=max(5.0, headway * 0.85),
            new_span_hours=min(24.0, (span if trips > 1 else 2.0) + 1.0),
            new_stops=stops,
            max_overlap_jaccard=ovl[1] if ovl else 0.0,
        )
        proxy_delta = round(prop_eval["objective_score"] - base_eval["objective_score"], 2)

        # Determine primary issue, explanation, and action strictly from actual thresholds
        if trips <= 1:
            issue = "Single-Trip Schedule (Undefined Headway)"
            supporting = f"1 trip/day, {stops} stops, {dur:.0f} min runtime, {dist:.1f} km"
            explanation = "Route has only one scheduled trip in the GTFS feed; headway (64 min) was median-imputed during preprocessing."
            action = "Verify whether route is a special/peak-only variant or requires additional return/off-peak departures."
            confidence = "Low (Single-Trip Imputed)"
        elif ovl is not None and ovl[1] >= 0.65:
            issue = "Substantial Corridor Stop Overlap"
            supporting = f"Shares {ovl[2]} stops (Jaccard {ovl[1]:.2f}) with {ovl[0]}; {trips} trips, {headway:.1f} min headway"
            explanation = f"Over 65% stop-set similarity with route {ovl[0]}, indicating parallel corridor alignment."
            action = "Coordinate departure offsets with overlapping route rather than merging without demand data."
            confidence = "Moderate"
        elif headway > 30:
            issue = "Wide Scheduled Headway"
            supporting = f"{headway:.1f} min median headway, {trips} trips over {span:.1f}h span"
            explanation = "Scheduled gap between consecutive departures exceeds 30 minutes, limiting schedule regularity."
            action = "Evaluate adding 10–15% peak/midday trips or tightening departure intervals to reduce headway."
            confidence = "High" if trips >= 5 else "Moderate"
        elif headway < 5 and trips > q75_trips:
            issue = "Ultra-High Scheduled Frequency"
            supporting = f"{headway:.1f} min headway, {trips} trips/day (top 25% of network)"
            explanation = "Very short scheduled intervals may warrant bunching and load-factor verification."
            action = "Audit AVL/AFC occupancy logs before any headway widening to confirm corridor demand."
            confidence = "High"
        elif dur > q90_dur:
            issue = "Extended Scheduled Journey Duration"
            supporting = f"{dur:.0f} min median duration (top 10%), {dist:.1f} km, {stops} stops"
            explanation = "Long end-to-end runtime increases schedule recovery vulnerability and cycle time."
            action = "Review terminal layover buffers and express/short-turn partitioning options."
            confidence = "High" if trips >= 5 else "Moderate"
        elif stops < q10_stops:
            issue = "Limited Stop Coverage"
            supporting = f"{stops} unique stops (bottom 10%), {dist:.1f} km, {trips} trips"
            explanation = "Low stop count relative to network norms may indicate express alignment or terminal feeder role."
            action = "Confirm feeder connectivity at major transfer hubs along the corridor."
            confidence = "Moderate"
        else:
            issue = "No Schedule Anomaly Flagged"
            supporting = f"{trips} trips, {headway:.1f} min headway, {dur:.0f} min duration, {stops} stops"
            explanation = "Schedule indicators fall within typical network operating ranges."
            action = "Maintain current timetable and monitor periodic GTFS updates."
            confidence = "High" if trips >= 10 else "Moderate"

        records.append(
            {
                "route_id": rid,
                "route_short_name": row.get("route_short_name", ""),
                "route_long_name": row.get("route_long_name", ""),
                "cluster_label": row.get("cluster_label", ""),
                "trip_count": trips,
                "median_headway_min": round(headway, 1),
                "median_trip_duration_min": round(dur, 1),
                "unique_stops": stops,
                "issue": issue,
                "supporting_data": supporting,
                "explanation": explanation,
                "proposed_action": action,
                "expected_objective_effect": f"+{proxy_delta:.2f} pts (to {prop_eval['objective_score']:.1f}/100)"
                if proxy_delta >= 0
                else f"{proxy_delta:.2f} pts",
                "proxy_delta_numeric": proxy_delta,
                "saved_colab_delta": round(float(opt_lookup.get(rid, 0.0)), 4),
                "confidence_level": confidence,
                "limitations": "Derived from static GTFS schedules without passenger boarding counts, live AVL delays, or road-network geometry.",
            }
        )

    return pd.DataFrame(records)
