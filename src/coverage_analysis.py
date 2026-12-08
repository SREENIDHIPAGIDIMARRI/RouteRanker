"""Stop density and buffer-based spatial service coverage analysis."""

from __future__ import annotations

from typing import Any

import folium
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from src.geospatial import create_base_map


def analyze_stop_density_and_coverage(
    stops: pd.DataFrame,
    buffer_meters: float = 500.0,
    grid_step_km: float = 1.5,
) -> dict[str, Any]:
    """
    Evaluate stop spatial density and buffer coverage across the GTFS service bounding box.

    Uses local equirectangular metric projection around the feed centroid and scipy cKDTree.
    Note: Stop proximity is a schedule-access proxy, not a complete measure of passenger demand.
    """
    if stops.empty:
        return {}

    df = stops.copy()
    df["stop_lat"] = pd.to_numeric(df["stop_lat"], errors="coerce")
    df["stop_lon"] = pd.to_numeric(df["stop_lon"], errors="coerce")
    df = df.dropna(subset=["stop_lat", "stop_lon"]).reset_index(drop=True)
    if df.empty:
        return {}

    lat0 = float(df["stop_lat"].mean())
    lon0 = float(df["stop_lon"].mean())
    km_per_deg_lat = 111.32
    km_per_deg_lon = 111.32 * np.cos(np.radians(lat0))

    stop_xy = np.column_stack([
        (df["stop_lon"].values - lon0) * km_per_deg_lon,
        (df["stop_lat"].values - lat0) * km_per_deg_lat,
    ])
    tree = cKDTree(stop_xy)

    # Local stop-to-stop density (stops within 1 km of each stop)
    neighbors_1km = tree.query_ball_point(stop_xy, r=1.0)
    df["stops_within_1km"] = [max(0, len(n) - 1) for n in neighbors_1km]

    # Spatial grid across core service bounding box (2nd-98th percentile to avoid far rural outliers distorting grid)
    lat_min, lat_max = np.percentile(df["stop_lat"], [1, 99])
    lon_min, lon_max = np.percentile(df["stop_lon"], [1, 99])

    dlat = grid_step_km / km_per_deg_lat
    dlon = grid_step_km / km_per_deg_lon
    lats = np.arange(lat_min, lat_max + dlat * 0.5, dlat)
    lons = np.arange(lon_min, lon_max + dlon * 0.5, dlon)
    grid_lon, grid_lat = np.meshgrid(lons, lats)
    glat = grid_lat.ravel()
    glon = grid_lon.ravel()

    grid_xy = np.column_stack([
        (glon - lon0) * km_per_deg_lon,
        (glat - lat0) * km_per_deg_lat,
    ])
    nearest_km, _ = tree.query(grid_xy, k=1)
    stops_in_buf = [len(idx) for idx in tree.query_ball_point(grid_xy, r=buffer_meters / 1000.0)]

    # Restrict coverage evaluation to cells within 5 km of at least one transit stop (plausible urban/peri-urban corridor)
    corridor_mask = nearest_km <= 5.0
    grid_df = pd.DataFrame(
        {
            "lat": glat[corridor_mask],
            "lon": glon[corridor_mask],
            "nearest_stop_km": np.round(nearest_km[corridor_mask], 3),
            "stops_in_buffer": np.array(stops_in_buf)[corridor_mask],
        }
    )
    buffer_km = buffer_meters / 1000.0
    grid_df["is_covered"] = grid_df["nearest_stop_km"] <= buffer_km

    coverage_pct = float(grid_df["is_covered"].mean() * 100.0) if not grid_df.empty else 0.0
    high_density_stops = df.sort_values("stops_within_1km", ascending=False).head(15)
    underserved_zones = (
        grid_df[~grid_df["is_covered"]]
        .sort_values("nearest_stop_km", ascending=False)
        .head(20)
        .reset_index(drop=True)
    )

    return {
        "stops_enriched": df,
        "grid_df": grid_df,
        "buffer_meters": float(buffer_meters),
        "coverage_pct": coverage_pct,
        "median_nearest_stop_m": float(grid_df["nearest_stop_km"].median() * 1000.0) if not grid_df.empty else 0.0,
        "high_density_stops": high_density_stops,
        "underserved_zones": underserved_zones,
        "covered_cells": int(grid_df["is_covered"].sum()),
        "total_corridor_cells": int(len(grid_df)),
    }


def create_coverage_map(
    coverage_result: dict[str, Any],
    show_buffers: bool = True,
    show_gaps: bool = True,
) -> folium.Map | None:
    """Render stop density clusters, coverage buffers (sampled), and underserved gap cells."""
    if not coverage_result or coverage_result["stops_enriched"].empty:
        return None

    stops_df = coverage_result["stops_enriched"]
    grid_df = coverage_result["grid_df"]
    buf_m = coverage_result["buffer_meters"]

    m = create_base_map(float(stops_df["stop_lat"].median()), float(stops_df["stop_lon"].median()), zoom_start=11)

    # Color stops by local 1km density (light slate -> blue -> dark teal)
    q75 = stops_df["stops_within_1km"].quantile(0.75)
    # Sample up to 1500 stops for snappy browser rendering while keeping all high-density & gap zones
    top_stops = stops_df.nlargest(400, "stops_within_1km")
    rem_stops = stops_df.drop(top_stops.index)
    if len(rem_stops) > 1100:
        rem_stops = rem_stops.sample(n=1100, random_state=42)
    plot_stops = pd.concat([top_stops, rem_stops], ignore_index=True)

    for _, row in plot_stops.iterrows():
        dense = row["stops_within_1km"] >= q75
        color = "#2563EB" if dense else "#64748B"
        folium.CircleMarker(
            location=[row["stop_lat"], row["stop_lon"]],
            radius=3.0 if dense else 2.0,
            color=color,
            fill=True,
            fill_opacity=0.65,
            tooltip=f"{row.get('stop_name', row['stop_id'])} | {int(row['stops_within_1km'])} stops within 1 km",
        ).add_to(m)

    if show_buffers:
        # Show buffer circles on top 150 highest-density hub stops as visual coverage overlay
        for _, row in stops_df.nlargest(150, "stops_within_1km").iterrows():
            folium.Circle(
                location=[row["stop_lat"], row["stop_lon"]],
                radius=buf_m,
                color="#2563EB",
                weight=0.5,
                fill=True,
                fill_opacity=0.05,
            ).add_to(m)

    if show_gaps and not grid_df.empty:
        gaps = grid_df[~grid_df["is_covered"]].nlargest(40, "nearest_stop_km")
        for _, row in gaps.iterrows():
            folium.CircleMarker(
                location=[row["lat"], row["lon"]],
                radius=5,
                color="#B45309",
                fill=True,
                fill_opacity=0.75,
                tooltip=f"Low-coverage zone | Nearest stop: {row['nearest_stop_km']:.2f} km ({row['lat']:.4f}, {row['lon']:.4f})",
            ).add_to(m)

    return m
