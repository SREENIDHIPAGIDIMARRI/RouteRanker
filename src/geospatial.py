"""Geospatial route sequence extraction and minimal Folium map builders."""

from __future__ import annotations

from typing import Any

import folium
import numpy as np
import pandas as pd

from src.data_loader import (
    load_clean_routes,
    load_clean_stop_times,
    load_clean_stops,
    load_clean_trips,
)


def build_representative_route_sequences() -> pd.DataFrame:
    """
    Join stop_times -> stops -> trips -> routes and extract one representative
    ordered stop sequence per route_id (the trip with the most stops).
    """
    st = load_clean_stop_times()
    trips = load_clean_trips()
    stops = load_clean_stops()
    routes = load_clean_routes()

    if st.empty or trips.empty or stops.empty:
        return pd.DataFrame()

    st_trip = st[["trip_id", "stop_id", "stop_sequence_num", "stop_lat", "stop_lon"]].copy()
    st_trip["trip_id"] = st_trip["trip_id"].astype(str)
    st_trip["stop_id"] = st_trip["stop_id"].astype(str)

    trips_small = trips[["trip_id", "route_id", "direction_id"]].drop_duplicates("trip_id").copy()
    trips_small["trip_id"] = trips_small["trip_id"].astype(str)
    trips_small["route_id"] = trips_small["route_id"].astype(str)

    merged = st_trip.merge(trips_small, on="trip_id", how="inner")

    # Select representative trip per route (most stops, deterministic tie-break)
    trip_len = (
        merged.groupby(["route_id", "trip_id"])["stop_sequence_num"]
        .count()
        .reset_index(name="n_rows")
        .sort_values(["route_id", "n_rows", "trip_id"], ascending=[True, False, True])
    )
    rep_trips = trip_len.drop_duplicates("route_id")[["route_id", "trip_id"]]

    rep_seq = merged.merge(rep_trips, on=["route_id", "trip_id"], how="inner")
    stops_small = stops[["stop_id", "stop_name"]].drop_duplicates("stop_id").copy()
    stops_small["stop_id"] = stops_small["stop_id"].astype(str)
    rep_seq = rep_seq.merge(stops_small, on="stop_id", how="left")

    if not routes.empty:
        r_meta = routes[["route_id", "route_short_name", "route_long_name"]].drop_duplicates("route_id").copy()
        r_meta["route_id"] = r_meta["route_id"].astype(str)
        rep_seq = rep_seq.merge(r_meta, on="route_id", how="left")

    rep_seq["stop_lat"] = pd.to_numeric(rep_seq["stop_lat"], errors="coerce")
    rep_seq["stop_lon"] = pd.to_numeric(rep_seq["stop_lon"], errors="coerce")
    rep_seq["stop_sequence_num"] = pd.to_numeric(rep_seq["stop_sequence_num"], errors="coerce")
    rep_seq = rep_seq.dropna(subset=["stop_lat", "stop_lon", "stop_sequence_num"])
    return rep_seq.sort_values(["route_id", "stop_sequence_num"]).reset_index(drop=True)


def create_base_map(center_lat: float, center_lon: float, zoom_start: int = 12) -> folium.Map:
    """Create a clean, low-clutter light Folium map."""
    return folium.Map(
        location=[center_lat, center_lon],
        zoom_start=zoom_start,
        tiles="OpenStreetMap",
        control_scale=True,
    )


def create_routes_map(
    rep_seq: pd.DataFrame,
    route_ids: list[str],
    show_stops: bool = True,
) -> folium.Map | None:
    """Render one or more selected routes with ordered stop markers and terminals."""
    if rep_seq.empty or not route_ids:
        return None

    sub = rep_seq[rep_seq["route_id"].astype(str).isin([str(r) for r in route_ids])].copy()
    if sub.empty:
        return None

    m = create_base_map(float(sub["stop_lat"].median()), float(sub["stop_lon"].median()), zoom_start=12)
    palette = ["#2563EB", "#0F766E", "#475569", "#B45309", "#1D4ED8", "#334155"]

    for idx, (rid, grp) in enumerate(sub.groupby("route_id")):
        grp = grp.sort_values("stop_sequence_num")
        coords = list(zip(grp["stop_lat"], grp["stop_lon"]))
        if len(coords) < 2:
            continue

        color = palette[idx % len(palette)]
        short = grp["route_short_name"].iloc[0] if "route_short_name" in grp.columns else rid
        long_name = grp["route_long_name"].iloc[0] if "route_long_name" in grp.columns else ""
        label = f"{short} ({rid})" if pd.notna(short) and str(short) else str(rid)

        folium.PolyLine(
            coords,
            color=color,
            weight=3.5,
            opacity=0.85,
            tooltip=f"{label}: {long_name} ({len(coords)} stops)",
        ).add_to(m)

        if show_stops:
            for row_i, row in grp.iterrows():
                is_end = row["stop_sequence_num"] in (
                    grp["stop_sequence_num"].min(),
                    grp["stop_sequence_num"].max(),
                )
                stop_label = f"#{int(row['stop_sequence_num'])} {row.get('stop_name', row['stop_id'])} ({row['stop_id']})"
                if is_end:
                    tag = "Origin" if row["stop_sequence_num"] == grp["stop_sequence_num"].min() else "Terminus"
                    dot_color = "#0F766E" if tag == "Origin" else "#B91C1C"
                    folium.CircleMarker(
                        location=[row["stop_lat"], row["stop_lon"]],
                        radius=6,
                        color=dot_color,
                        fill=True,
                        fill_opacity=0.95,
                        tooltip=f"{label} — {tag}: {stop_label}",
                    ).add_to(m)
                else:
                    folium.CircleMarker(
                        location=[row["stop_lat"], row["stop_lon"]],
                        radius=3.5,
                        color=color,
                        fill=True,
                        fill_color="#FFFFFF",
                        fill_opacity=0.9,
                        tooltip=f"{label} — {stop_label}",
                    ).add_to(m)

    # Fit bounds cleanly to displayed geometry
    sw = [float(sub["stop_lat"].min()), float(sub["stop_lon"].min())]
    ne = [float(sub["stop_lat"].max()), float(sub["stop_lon"].max())]
    if sw != ne:
        m.fit_bounds([sw, ne], padding=(20, 20))
    return m
