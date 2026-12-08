"""Module 4: Geospatial Intelligence — Route Map, Overlap Detection, and Coverage."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
APP_DIR = ROOT / "app"
for p in (str(ROOT), str(APP_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import plotly.express as px
import streamlit as st
from streamlit_folium import st_folium

from components.hero_3d import render_3d_coverage_mesh_hero
from components.ui import (
    cached_coverage,
    cached_master_routes,
    cached_overlap_pairs,
    cached_rep_sequences,
    cached_route_stop_index,
    cached_stops,
    render_kpi_row,
    render_page_header,
    style_plotly,
)
from src.config import PALETTE
from src.coverage_analysis import create_coverage_map
from src.geospatial import create_routes_map
from src.route_overlap import create_overlap_map, find_overlapping_routes

df = cached_master_routes()
rep_seq = cached_rep_sequences()
route_stops = cached_route_stop_index()
stops_df = cached_stops()

if df.empty or rep_seq.empty:
    render_page_header(
        "Geospatial Intelligence",
        "Representative GTFS stop-sequence mapping, route-overlap detection, and buffer-based stop coverage.",
    )
    st.error("Processed geospatial GTFS tables (clean_stop_times / clean_trips / clean_stops) are unavailable.")
    st.stop()

cov_preview = cached_coverage(buffer_meters=500.0)
ovl_preview = cached_overlap_pairs(min_shared=8, min_jaccard=0.55)
render_3d_coverage_mesh_hero(
    stops_df=stops_df,
    coverage_result=cov_preview,
    overlap_pairs=ovl_preview,
    rep_seq=rep_seq,
)

route_labels = df.set_index("route_id")["display_name"].to_dict()
avail_routes = sorted(rep_seq["route_id"].astype(str).unique().tolist())

tab_map, tab_overlap, tab_cov = st.tabs(
    ["Interactive Route Map", "Route Overlap Detection", "Stop Density & Coverage"]
)

# =====================================================================
# TAB 1: INTERACTIVE ROUTE MAP
# =====================================================================
with tab_map:
    m1, m2 = st.columns([2.6, 0.8])
    default_r = ["MTC-18751"] if "MTC-18751" in avail_routes else avail_routes[:1]
    with m1:
        sel_routes = st.multiselect(
            "Select 1 to 6 Routes to Map",
            avail_routes,
            default=default_r,
            max_selections=6,
            format_func=lambda r: f"{route_labels.get(r, r)} ({r})",
        )
    with m2:
        show_stops = st.checkbox("Show stop markers", value=True)

    if not sel_routes:
        st.info("Select at least one route to render its stop sequence.")
    else:
        rmap = create_routes_map(rep_seq, sel_routes, show_stops=show_stops)
        if rmap is None:
            st.warning("No valid coordinates found for the selected route(s).")
        else:
            st_folium(rmap, width=None, height=520, returned_objects=[])
            st.caption(
                "Lines connect representative-trip stop coordinates sequentially (straight-line segments), "
                "not official road-network geometries. Teal = origin, red = terminus."
            )

        with st.expander("Representative Trip Stop Sequence"):
            seq_view = rep_seq[rep_seq["route_id"].isin(sel_routes)][
                ["route_id", "trip_id", "stop_sequence_num", "stop_id", "stop_name", "stop_lat", "stop_lon"]
            ]
            st.dataframe(seq_view, use_container_width=True, hide_index=True)

# =====================================================================
# TAB 2: ROUTE OVERLAP DETECTION
# =====================================================================
with tab_overlap:
    o1, o2, o3 = st.columns([2.0, 2.0, 0.8])
    with o1:
        target_r = st.selectbox(
            "Primary Route",
            avail_routes,
            index=avail_routes.index("MTC-18751") if "MTC-18751" in avail_routes else 0,
            format_func=lambda r: f"{route_labels.get(r, r)} ({r})",
            key="ovl_primary",
        )
    with o3:
        min_shared = st.number_input("Min Shared Stops", min_value=1, max_value=30, value=4, step=1)

    ovl_df = find_overlapping_routes(target_r, route_stops, route_meta=df, min_shared_stops=int(min_shared), top_n=25)

    if ovl_df.empty:
        st.info(f"No routes share at least {int(min_shared)} stops with {target_r}.")
    else:
        partners = ovl_df["other_route_id"].astype(str).tolist()
        with o2:
            partner_r = st.selectbox(
                "Compare Overlapping Route",
                partners,
                format_func=lambda r: f"{route_labels.get(r, r)} ({r})",
                key="ovl_partner",
            )

        ovl_map, stats = create_overlap_map(rep_seq, target_r, partner_r, route_stops)
        if stats:
            render_kpi_row(
                [
                    {"label": "Shared Stops", "value": f"{stats['shared_stops']:,}", "meta": f"Out of {stats['stops_a']} / {stats['stops_b']} stops"},
                    {"label": "Jaccard Similarity", "value": f"{stats['jaccard']:.3f}", "meta": "Intersection / Union"},
                    {"label": "Share of Primary", "value": f"{stats['pct_a']:.1f}%", "meta": str(target_r)},
                    {"label": "Share of Partner", "value": f"{stats['pct_b']:.1f}%", "meta": str(partner_r)},
                ]
            )
            st.markdown("<div style='height:0.65rem'></div>", unsafe_allow_html=True)

        map_col, tbl_col = st.columns([1.25, 1.0])
        with map_col:
            if ovl_map is not None:
                st_folium(ovl_map, width=None, height=460, returned_objects=[])
                st.caption("Blue = primary route, teal dashed = comparison route, amber = shared stops.")
        with tbl_col:
            st.markdown("**Top Overlapping Routes**")
            st.dataframe(
                ovl_df[
                    ["other_route_id", "route_short_name", "shared_stops", "jaccard_similarity", "shared_pct_target", "overlap_min_pct"]
                ].rename(
                    columns={
                        "other_route_id": "Route ID",
                        "route_short_name": "Code",
                        "shared_stops": "Shared",
                        "jaccard_similarity": "Jaccard",
                        "shared_pct_target": "% Primary",
                        "overlap_min_pct": "% Min",
                    }
                ),
                use_container_width=True,
                hide_index=True,
                height=430,
            )

    with st.expander("Network-Wide High-Overlap Redundancy Candidates"):
        c_p1, c_p2 = st.columns(2)
        with c_p1:
            net_min_stops = st.slider("Minimum Shared Stops (Network)", 5, 25, 10)
        with c_p2:
            net_min_jacc = st.slider("Minimum Jaccard Similarity", 0.30, 0.95, 0.55, 0.05)

        pairs_df = cached_overlap_pairs(min_shared=net_min_stops, min_jaccard=net_min_jacc)
        if pairs_df.empty:
            st.info("No pairs meet the selected overlap thresholds.")
        else:
            st.dataframe(pairs_df.head(100), use_container_width=True, hide_index=True)
            st.caption(
                "High stop overlap identifies parallel corridor alignment for schedule coordination review; "
                "it does not automatically imply routes should be merged without ridership and directional checks."
            )

# =====================================================================
# TAB 3: STOP DENSITY & SERVICE COVERAGE
# =====================================================================
with tab_cov:
    cv1, cv2, cv3 = st.columns([1.2, 1.0, 1.0])
    with cv1:
        buf_m = st.select_slider("Stop Access Buffer Radius (meters)", options=[400, 500, 800, 1000], value=500)
    with cv2:
        show_buf = st.checkbox("Overlay hub buffers (top 150)", value=True)
    with cv3:
        show_gaps = st.checkbox("Highlight low-coverage zones", value=True)

    cov = cached_coverage(buffer_meters=float(buf_m))
    if not cov:
        st.warning("Stop coverage data unavailable.")
    else:
        stops_enr = cov["stops_enriched"]
        render_kpi_row(
            [
                {"label": "Unique GTFS Stops", "value": f"{len(stops_enr):,}", "meta": "Validated coordinates"},
                {"label": "Corridor Buffer Coverage", "value": f"{cov['coverage_pct']:.1f}%", "meta": f"Within {int(buf_m)} m buffer"},
                {"label": "Median Nearest Stop", "value": f"{cov['median_nearest_stop_m']:.0f} m", "meta": "Across corridor grid cells"},
                {"label": "Underserved Grid Cells", "value": f"{cov['total_corridor_cells'] - cov['covered_cells']:,}", "meta": f"of {cov['total_corridor_cells']:,} evaluated cells", "tone": "warn"},
            ]
        )
        st.markdown("<div style='height:0.75rem'></div>", unsafe_allow_html=True)

        cm_col, ch_col = st.columns([1.3, 1.0])
        with cm_col:
            cmap = create_coverage_map(cov, show_buffers=show_buf, show_gaps=show_gaps)
            if cmap is not None:
                st_folium(cmap, width=None, height=480, returned_objects=[])
                st.caption(
                    "Blue = higher stop-density clusters, slate = standard stops, amber = grid cells outside buffer. "
                    "Proximity reflects scheduled spatial access only, not passenger demand."
                )

        with ch_col:
            fig_dens = px.histogram(
                stops_enr,
                x="stops_within_1km",
                nbins=30,
                title="Stop Spatial Density (Neighbor Stops within 1 km)",
                labels={"stops_within_1km": "Neighbor Stops within 1 km"},
                color_discrete_sequence=[PALETTE["accent"]],
            )
            fig_dens.update_yaxes(title_text="Stops")
            st.plotly_chart(style_plotly(fig_dens, height=250, show_legend=False), use_container_width=True)

            st.markdown("**Top High-Density Transit Hubs**")
            st.dataframe(
                cov["high_density_stops"][["stop_id", "stop_name", "stops_within_1km"]].rename(
                    columns={"stop_id": "Stop ID", "stop_name": "Stop Name", "stops_within_1km": "Stops <1km"}
                ),
                use_container_width=True,
                hide_index=True,
                height=205,
            )

        with st.expander("Low-Coverage Grid Zones Outside Buffer"):
            st.dataframe(
                cov["underserved_zones"].rename(
                    columns={
                        "lat": "Latitude",
                        "lon": "Longitude",
                        "nearest_stop_km": "Nearest Stop (km)",
                        "stops_in_buffer": "Stops in Buffer",
                    }
                ),
                use_container_width=True,
                hide_index=True,
            )
