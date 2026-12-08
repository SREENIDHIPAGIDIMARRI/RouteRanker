"""Module 1: Network Intelligence & Overview."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
APP_DIR = ROOT / "app"
for p in (str(ROOT), str(APP_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from components.hero_3d import render_3d_transit_hero
from components.ui import (
    cached_master_routes,
    cached_quality_report,
    cached_rep_sequences,
    cached_stops,
    cached_trip_features,
    render_kpi_row,
    render_page_header,
    style_plotly,
)
from src.config import PALETTE
from src.feature_engineering import assign_service_period_bucket, compute_hourly_service_profile

df = cached_master_routes()
stops_df = cached_stops()
trip_df = cached_trip_features()
rep_seq = cached_rep_sequences()

if df.empty:
    render_page_header(
        "Network Overview",
        "Schedule intensity, service geometry, and peak/off-peak patterns across the MTC GTFS network.",
    )
    st.error("Processed route feature dataset not found in data/features/route_features.csv.")
    st.stop()

render_3d_transit_hero(
    df=df,
    rep_seq=rep_seq,
    total_routes=len(df),
    total_trips=int(df["trip_count"].sum()),
    total_stops=len(stops_df),
)

df = df.copy()
df["service_period_bucket"] = assign_service_period_bucket(df)

# --- Filters ---
f1, f2, f3, f4 = st.columns([1.4, 1.0, 1.2, 1.4])
with f1:
    route_query = st.text_input("Route ID or Name", placeholder="e.g. MTC-18751 or 29A")
with f2:
    route_types = ["All"] + sorted(df["route_type_name"].dropna().unique().tolist())
    sel_type = st.selectbox("Route Type", route_types)
with f3:
    periods = ["All"] + sorted(df["service_period_bucket"].dropna().unique().tolist())
    sel_period = st.selectbox("Service Period", periods)
with f4:
    eff_groups = ["All"] + sorted(df["efficiency_group"].dropna().unique().tolist())
    sel_eff = st.selectbox("Schedule Profile", eff_groups)

filtered = df.copy()
if route_query.strip():
    q = route_query.strip().lower()
    mask = (
        filtered["route_id"].str.lower().str.contains(q, na=False)
        | filtered["route_short_name"].str.lower().str.contains(q, na=False)
        | filtered["route_long_name"].str.lower().str.contains(q, na=False)
    )
    filtered = filtered[mask]
if sel_type != "All":
    filtered = filtered[filtered["route_type_name"] == sel_type]
if sel_period != "All":
    filtered = filtered[filtered["service_period_bucket"] == sel_period]
if sel_eff != "All":
    filtered = filtered[filtered["efficiency_group"] == sel_eff]

if filtered.empty:
    st.info("No routes match the current filter combination.")
    st.stop()

# --- KPIs ---
multi_trip = filtered[~filtered["is_single_trip"]]
med_headway = (
    f"{multi_trip['median_headway_min'].median():.1f} min"
    if not multi_trip.empty
    else "N/A (1-trip)"
)
total_stops_display = f"{len(stops_df):,}" if len(filtered) == len(df) and not stops_df.empty else f"{int(filtered['unique_stops'].median()):,} med/rt"

render_kpi_row(
    [
        {"label": "Routes", "value": f"{len(filtered):,}", "meta": f"of {len(df):,} modeled"},
        {"label": "Scheduled Trips", "value": f"{int(filtered['trip_count'].sum()):,}", "meta": f"Avg {filtered['trip_count'].mean():.1f}/route"},
        {"label": "Unique Stops", "value": total_stops_display, "meta": f"Median {filtered['unique_stops'].median():.0f} stops/route"},
        {"label": "Avg Route Length", "value": f"{filtered['median_trip_distance_km'].mean():.1f} km", "meta": f"Median {filtered['median_trip_distance_km'].median():.1f} km"},
        {"label": "Avg Trip Duration", "value": f"{filtered['median_trip_duration_min'].mean():.1f} min", "meta": f"Median {filtered['median_trip_duration_min'].median():.0f} min"},
        {"label": "Median Headway", "value": med_headway, "meta": f"{len(multi_trip):,} multi-trip routes"},
    ]
)

st.markdown("<div style='height:0.75rem'></div>", unsafe_allow_html=True)

# --- Row 1 Charts ---
c_left, c_right = st.columns(2)

with c_left:
    fig_freq = px.histogram(
        filtered,
        x="trip_count",
        nbins=35,
        title="Route Distribution by Scheduled Trip Frequency",
        labels={"trip_count": "Scheduled Trips per Route"},
        color_discrete_sequence=[PALETTE["accent"]],
    )
    fig_freq.update_traces(marker_line_width=0.5, marker_line_color="#FFFFFF")
    fig_freq.update_yaxes(title_text="Routes")
    st.plotly_chart(style_plotly(fig_freq, height=310, show_legend=False), use_container_width=True)

with c_right:
    hourly = compute_hourly_service_profile(
        trip_df,
        route_ids=filtered["route_id"].tolist() if len(filtered) < len(df) else None,
    )
    period_colors = {
        "Peak (07–09, 17–19)": PALETTE["accent"],
        "Midday Off-Peak (10–16)": PALETTE["teal"],
        "Early / Late Off-Peak": "#94A3B8",
    }
    fig_hr = px.bar(
        hourly,
        x="hour",
        y="trip_count",
        color="period",
        color_discrete_map=period_colors,
        title="Hourly Scheduled Departures (Peak vs Off-Peak)",
        labels={"hour": "Hour of Day", "trip_count": "Scheduled Trips", "period": ""},
    )
    fig_hr.update_xaxes(dtick=2)
    st.plotly_chart(style_plotly(fig_hr, height=310), use_container_width=True)

# --- Row 2 Charts ---
c1, c2, c3 = st.columns(3)

with c1:
    fig_len = px.histogram(
        filtered,
        x="median_trip_distance_km",
        nbins=30,
        title="Route Length Distribution (km)",
        labels={"median_trip_distance_km": "Estimated Route Length (km)"},
        color_discrete_sequence=[PALETTE["teal"]],
    )
    fig_len.update_traces(marker_line_width=0.5, marker_line_color="#FFFFFF")
    fig_len.update_yaxes(title_text="Routes")
    st.plotly_chart(style_plotly(fig_len, height=290, show_legend=False), use_container_width=True)

with c2:
    fig_dur = px.histogram(
        filtered,
        x="median_trip_duration_min",
        nbins=30,
        title="Scheduled Journey Duration (min)",
        labels={"median_trip_duration_min": "Median Duration (min)"},
        color_discrete_sequence=["#475569"],
    )
    fig_dur.update_traces(marker_line_width=0.5, marker_line_color="#FFFFFF")
    fig_dur.update_yaxes(title_text="Routes")
    st.plotly_chart(style_plotly(fig_dur, height=290, show_legend=False), use_container_width=True)

with c3:
    fig_stops = px.histogram(
        filtered,
        x="unique_stops",
        nbins=28,
        title="Unique Stops per Route",
        labels={"unique_stops": "Distinct Stops"},
        color_discrete_sequence=[PALETTE["accent"]],
    )
    fig_stops.update_traces(marker_line_width=0.5, marker_line_color="#FFFFFF")
    fig_stops.update_yaxes(title_text="Routes")
    st.plotly_chart(style_plotly(fig_stops, height=290, show_legend=False), use_container_width=True)

# --- Row 3: Efficiency Group Breakdown & Network Health Summary ---
g_col, h_col = st.columns([1.15, 1.0])

with g_col:
    grp_counts = (
        filtered.groupby(["cluster_label", "efficiency_group"])
        .agg(routes=("route_id", "count"), trips=("trip_count", "sum"))
        .reset_index()
        .sort_values("routes", ascending=True)
    )
    fig_grp = go.Figure(
        go.Bar(
            y=grp_counts["cluster_label"],
            x=grp_counts["routes"],
            orientation="h",
            marker_color=[PALETTE["accent"], PALETTE["teal"], "#64748B"][: len(grp_counts)],
            text=[f"{r:,} routes ({t:,} trips)" for r, t in zip(grp_counts["routes"], grp_counts["trips"])],
            textposition="auto",
        )
    )
    fig_grp.update_layout(title="Schedule-Efficiency Profile Distribution")
    fig_grp.update_xaxes(title_text="Routes")
    st.plotly_chart(style_plotly(fig_grp, height=270, show_legend=False), use_container_width=True)

with h_col:
    single_pct = 100.0 * filtered["is_single_trip"].mean()
    peak_share_avg = 100.0 * filtered["peak_departure_share"].mean()
    high_freq_cnt = int((filtered["trip_count"] >= 30).sum())
    wide_hw_cnt = int((~filtered["is_single_trip"] & (filtered["median_headway_min"] > 30)).sum())
    avg_speed = filtered["scheduled_speed_kmh"].median()

    st.markdown(
        f"""
        <div class="rr-card">
            <div class="rr-kpi-label" style="margin-bottom:0.65rem;">Network Health Summary (Observed GTFS)</div>
            <div style="font-size:0.88rem;line-height:1.65;color:#1E293B;">
                <strong>High-frequency backbone:</strong> {high_freq_cnt:,} routes operate &ge;30 trips/day.<br/>
                <strong>Single-trip variants:</strong> {int(filtered['is_single_trip'].sum()):,} routes ({single_pct:.1f}%) have 1 scheduled trip (headway undefined).<br/>
                <strong>Wide-headway multi-trip routes:</strong> {wide_hw_cnt:,} routes exceed 30 min median headway.<br/>
                <strong>Peak concentration:</strong> {peak_share_avg:.1f}% mean departure share in peak windows (07–09, 17–19).<br/>
                <strong>Median scheduled speed:</strong> {avg_speed:.1f} km/h across stop-to-stop haversine paths.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with st.expander("Data Quality & GTFS Validation Audit"):
    qr = cached_quality_report()
    s = qr.get("summary", {})
    if s:
        st.caption(
            f"Raw feed: {s.get('raw_routes', 0):,} routes, {s.get('raw_trips', 0):,} trips, {s.get('raw_stops', 0):,} stops | "
            f"Clean bus feed: {s.get('clean_routes', 0):,} routes, {s.get('clean_trips', 0):,} trips | "
            f"Modeled feature routes: {s.get('engineered_routes', 0):,}."
        )
    if isinstance(qr.get("checks"), pd.DataFrame) and not qr["checks"].empty:
        st.dataframe(qr["checks"], use_container_width=True, hide_index=True)
