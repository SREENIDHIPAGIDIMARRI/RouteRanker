"""Route stop-sequence overlap and redundancy candidate detection."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import folium
import numpy as np
import pandas as pd

from src.data_loader import load_clean_stop_times, load_clean_trips
from src.geospatial import create_base_map


def build_route_stop_index() -> dict[str, set[str]]:
    """Map each route_id to the set of unique stop_ids it serves."""
    st = load_clean_stop_times()
    trips = load_clean_trips()
    if st.empty or trips.empty:
        return {}

    pairs = st[["trip_id", "stop_id"]].drop_duplicates().merge(
        trips[["trip_id", "route_id"]].drop_duplicates("trip_id"),
        on="trip_id",
        how="inner",
    )
    grouped = pairs.groupby("route_id")["stop_id"].apply(lambda s: set(s.astype(str)))
    return grouped.to_dict()


def find_overlapping_routes(
    target_route_id: str,
    route_stops: dict[str, set[str]],
    route_meta: pd.DataFrame | None = None,
    min_shared_stops: int = 3,
    top_n: int = 25,
) -> pd.DataFrame:
    """Compute stop-sharing metrics between target_route_id and all other routes."""
    target = str(target_route_id)
    base_stops = route_stops.get(target, set())
    if not base_stops:
        return pd.DataFrame()

    rows = []
    n_a = len(base_stops)
    for other_id, other_stops in route_stops.items():
        if other_id == target or not other_stops:
            continue
        shared = len(base_stops & other_stops)
        if shared < min_shared_stops:
            continue
        n_b = len(other_stops)
        union = n_a + n_b - shared
        jaccard = shared / union if union else 0.0
        pct_of_target = (shared / n_a) * 100.0
        pct_of_other = (shared / n_b) * 100.0
        overlap_min_pct = (shared / min(n_a, n_b)) * 100.0
        rows.append(
            {
                "other_route_id": other_id,
                "target_stops": n_a,
                "other_stops": n_b,
                "shared_stops": shared,
                "shared_pct_target": round(pct_of_target, 1),
                "shared_pct_other": round(pct_of_other, 1),
                "overlap_min_pct": round(overlap_min_pct, 1),
                "jaccard_similarity": round(jaccard, 3),
            }
        )

    df = pd.DataFrame(rows)
    if df.empty:
        return df

    df = df.sort_values(["jaccard_similarity", "shared_stops"], ascending=False).head(top_n).reset_index(drop=True)
    if route_meta is not None and not route_meta.empty:
        meta_cols = [c for c in ["route_id", "route_short_name", "route_long_name", "trip_count"] if c in route_meta.columns]
        meta = route_meta[meta_cols].drop_duplicates("route_id").rename(columns={"route_id": "other_route_id"})
        df = df.merge(meta, on="other_route_id", how="left")
    return df


def compute_network_high_overlap_pairs(
    route_stops: dict[str, set[str]],
    route_meta: pd.DataFrame | None = None,
    min_shared_stops: int = 8,
    min_jaccard: float = 0.50,
    max_pairs: int = 200,
) -> pd.DataFrame:
    """Efficiently find network-wide route pairs with high stop overlap via inverted index."""
    if not route_stops:
        return pd.DataFrame()

    stop_to_routes: dict[str, list[str]] = defaultdict(list)
    for rid, stops in route_stops.items():
        if len(stops) < min_shared_stops:
            continue
        for sid in stops:
            stop_to_routes[sid].append(rid)

    pair_counts: dict[tuple[str, str], int] = defaultdict(int)
    for sid, rids in stop_to_routes.items():
        # Skip ultra-hub terminals if needed? No, keep exact counts; sort rids for canonical pairs
        if len(rids) > 400:
            # Extremely shared mega-hub stop still counts, iterate carefully
            pass
        rids_sorted = sorted(rids)
        n = len(rids_sorted)
        for i in range(n):
            ri = rids_sorted[i]
            for j in range(i + 1, n):
                pair_counts[(ri, rids_sorted[j])] += 1

    rows = []
    for (r1, r2), shared in pair_counts.items():
        if shared < min_shared_stops:
            continue
        n1, n2 = len(route_stops[r1]), len(route_stops[r2])
        jaccard = shared / (n1 + n2 - shared)
        if jaccard >= min_jaccard:
            rows.append(
                {
                    "route_a": r1,
                    "route_b": r2,
                    "stops_a": n1,
                    "stops_b": n2,
                    "shared_stops": shared,
                    "jaccard_similarity": round(jaccard, 3),
                    "overlap_pct_min": round((shared / min(n1, n2)) * 100.0, 1),
                }
            )

    df = pd.DataFrame(rows)
    if df.empty:
        return df

    df = df.sort_values(["jaccard_similarity", "shared_stops"], ascending=False).head(max_pairs).reset_index(drop=True)
    if route_meta is not None and not route_meta.empty:
        lookup = route_meta.set_index("route_id")[["route_short_name", "route_long_name"]].to_dict("index")
        df["route_a_name"] = df["route_a"].map(lambda r: f"{lookup.get(r, {}).get('route_short_name', '')} ({r})")
        df["route_b_name"] = df["route_b"].map(lambda r: f"{lookup.get(r, {}).get('route_short_name', '')} ({r})")
    return df


def create_overlap_map(
    rep_seq: pd.DataFrame,
    route_a: str,
    route_b: str,
    route_stops: dict[str, set[str]],
) -> tuple[folium.Map | None, dict[str, Any]]:
    """Build a dual-route map highlighting shared vs route-specific stops."""
    if rep_seq.empty:
        return None, {}

    seq_a = rep_seq[rep_seq["route_id"] == str(route_a)].sort_values("stop_sequence_num")
    seq_b = rep_seq[rep_seq["route_id"] == str(route_b)].sort_values("stop_sequence_num")
    if seq_a.empty or seq_b.empty:
        return None, {}

    stops_a = route_stops.get(str(route_a), set(seq_a["stop_id"].astype(str)))
    stops_b = route_stops.get(str(route_b), set(seq_b["stop_id"].astype(str)))
    shared_ids = stops_a & stops_b

    combined = pd.concat([seq_a, seq_b], ignore_index=True)
    m = create_base_map(float(combined["stop_lat"].median()), float(combined["stop_lon"].median()), zoom_start=12)

    coords_a = list(zip(seq_a["stop_lat"], seq_a["stop_lon"]))
    coords_b = list(zip(seq_b["stop_lat"], seq_b["stop_lon"]))

    if len(coords_a) >= 2:
        folium.PolyLine(coords_a, color="#2563EB", weight=4, opacity=0.75, tooltip=f"Route {route_a}").add_to(m)
    if len(coords_b) >= 2:
        folium.PolyLine(coords_b, color="#0F766E", weight=3, opacity=0.75, dash_array="6", tooltip=f"Route {route_b}").add_to(m)

    seen = set()
    for _, row in combined.iterrows():
        sid = str(row["stop_id"])
        if sid in seen:
            continue
        seen.add(sid)
        is_shared = sid in shared_ids
        if is_shared:
            c, r_px, tag = "#B45309", 5.5, "Shared Stop"
        elif sid in stops_a:
            c, r_px, tag = "#2563EB", 3.5, f"{route_a} only"
        else:
            c, r_px, tag = "#0F766E", 3.5, f"{route_b} only"

        folium.CircleMarker(
            location=[row["stop_lat"], row["stop_lon"]],
            radius=r_px,
            color=c,
            fill=True,
            fill_opacity=0.9 if is_shared else 0.7,
            tooltip=f"{tag}: {row.get('stop_name', sid)} ({sid})",
        ).add_to(m)

    m.fit_bounds(
        [[float(combined["stop_lat"].min()), float(combined["stop_lon"].min())],
         [float(combined["stop_lat"].max()), float(combined["stop_lon"].max())]],
        padding=(20, 20),
    )

    union = len(stops_a | stops_b)
    stats = {
        "stops_a": len(stops_a),
        "stops_b": len(stops_b),
        "shared_stops": len(shared_ids),
        "jaccard": len(shared_ids) / union if union else 0.0,
        "pct_a": (len(shared_ids) / len(stops_a) * 100.0) if stops_a else 0.0,
        "pct_b": (len(shared_ids) / len(stops_b) * 100.0) if stops_b else 0.0,
    }
    return m, stats
