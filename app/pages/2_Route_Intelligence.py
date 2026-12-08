"""Module 2: Route Intelligence — Profiling, Comparison, Ranking, and Classification."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
APP_DIR = ROOT / "app"
for p in (str(ROOT), str(APP_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from components.hero_3d import render_3d_route_corridor_hero
from components.ui import (
    cached_master_routes,
    cached_rep_sequences,
    render_kpi_row,
    render_page_header,
    style_plotly,
)
from src.config import FEATURE_LABELS, MODEL_FEATURES, PALETTE
from src.explainability import explain_single_route_shap
from src.inference import explain_route_prediction_text, predict_routes
from src.route_ranking import RANKER_COMPONENT_INFO

df = cached_master_routes()
rep_seq = cached_rep_sequences()
if df.empty:
    render_page_header(
        "Route Intelligence",
        "Route-level profiling, multi-route radar comparison, explainable RouteRanker scoring, and ML prediction.",
    )
    st.error("Route feature dataset unavailable.")
    st.stop()

fill_medians = df[MODEL_FEATURES].median()
route_labels = df.set_index("route_id")["display_name"].to_dict()
all_route_ids = df["route_id"].astype(str).tolist()

active_rid = str(st.session_state.get("ri_single_route", all_route_ids[0]))
if active_rid not in all_route_ids:
    active_rid = all_route_ids[0]
active_clf = str(st.session_state.get("ri_clf_model", "Random Forest"))
hero_r_df = df[df["route_id"] == active_rid].iloc[[0]]
hero_pred = predict_routes(hero_r_df, model_choice=active_clf, fill_medians=fill_medians).iloc[0]
hero_seq = rep_seq[rep_seq["route_id"].astype(str) == active_rid] if not rep_seq.empty else rep_seq

render_3d_route_corridor_hero(
    route_row=hero_r_df.iloc[0],
    route_seq=hero_seq,
    pred_label=str(hero_pred["predicted_label"]),
)

tab_profile, tab_compare, tab_rank = st.tabs(
    ["Route Profile & Explanation", "Multi-Route Comparison", "RouteRanker Leaderboard"]
)

# =====================================================================
# TAB 1: INDIVIDUAL ROUTE PROFILING + CLASSIFICATION + SHAP
# =====================================================================
with tab_profile:
    c_sel, c_mod = st.columns([2.5, 1.0])
    with c_sel:
        sel_route = st.selectbox(
            "Select Route",
            all_route_ids,
            format_func=lambda r: f"{route_labels.get(r, r)} ({r})",
            key="ri_single_route",
        )
    with c_mod:
        clf_model = st.selectbox(
            "Classifier",
            ["Random Forest", "XGBoost"],
            key="ri_clf_model",
        )

    r_df = df[df["route_id"] == sel_route].iloc[[0]]
    row = r_df.iloc[0]

    hw_val = "Undefined (1 trip)" if row["is_single_trip"] else f"{row['median_headway_min']:.1f} min"
    hw_meta = "Imputed 64.0m in model" if row["is_single_trip"] else f"Span {row['operating_span_hours']:.1f} hrs"

    render_kpi_row(
        [
            {"label": "Scheduled Trips", "value": f"{int(row['trip_count']):,}", "meta": f"Rank #{int(row['routeranker_rank']):,} of {len(df):,}"},
            {"label": "Unique Stops", "value": f"{int(row['unique_stops']):,}", "meta": f"{row['stop_density_per_km']:.2f} stops/km"},
            {"label": "Route Length", "value": f"{row['median_trip_distance_km']:.1f} km", "meta": "Haversine stop path"},
            {"label": "Median Duration", "value": f"{row['median_trip_duration_min']:.0f} min", "meta": f"Speed {row['scheduled_speed_kmh']:.1f} km/h"},
        ]
    )
    st.markdown("<div style='height:0.55rem'></div>", unsafe_allow_html=True)
    render_kpi_row(
        [
            {"label": "Operating Span", "value": f"{row['operating_span_hours']:.1f} hrs", "meta": f"{int(row['direction_count'])} direction(s)"},
            {"label": "Median Headway", "value": hw_val, "meta": hw_meta},
            {"label": "Peak Share", "value": f"{row['peak_departure_share']*100:.1f}%", "meta": "07–09 & 17–19 hrs"},
            {"label": "RouteRanker Score", "value": f"{row['routeranker_score']:.1f} / 100", "meta": str(row["score_tier"])},
        ]
    )

    st.markdown("<div style='height:0.9rem'></div>", unsafe_allow_html=True)

    # Prediction & Score Breakdown
    pred_df = predict_routes(r_df, model_choice=clf_model, fill_medians=fill_medians)
    pred_row = pred_df.iloc[0]
    shap_info = explain_single_route_shap(r_df, fill_medians=fill_medians, model_choice=clf_model)

    col_left, col_right = st.columns([1.0, 1.25])

    with col_left:
        prob_cols = [c for c in pred_df.columns if c.startswith("prob_cluster_")]
        probs_chart_df = pd.DataFrame(
            {
                "Cluster": [f"Cluster {c.split('_')[-1]}" for c in prob_cols],
                "Probability": [float(pred_row[c]) * 100.0 for c in prob_cols],
            }
        )
        st.markdown(
            f"""
            <div class="rr-card">
                <div class="rr-kpi-label">Predicted Schedule Profile ({clf_model})</div>
                <div style="font-size:1.15rem;font-weight:700;color:#0F172A;margin-bottom:0.35rem;">
                    {pred_row['predicted_label']}
                    <span class="rr-badge" style="margin-left:6px;">{pred_row['confidence']*100:.1f}% conf.</span>
                </div>
                <div style="font-size:0.86rem;color:#475569;line-height:1.5;">
                    {explain_route_prediction_text(row, pred_row)}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # RouteRanker score component breakdown
        comp_df = pd.DataFrame(
            {
                "Component": ["Frequency (30%)", "Headway (25%)", "Span (20%)", "Stops (15%)", "Duration Eff. (10%)"],
                "Score": [
                    row["score_frequency"],
                    row["score_headway"],
                    row["score_span"],
                    row["score_coverage"],
                    row["score_duration_eff"],
                ],
            }
        )
        fig_comp = px.bar(
            comp_df,
            x="Score",
            y="Component",
            orientation="h",
            title="RouteRanker Score Components (0–100)",
            color_discrete_sequence=[PALETTE["accent"]],
        )
        fig_comp.update_xaxes(range=[0, 105])
        st.plotly_chart(style_plotly(fig_comp, height=250, show_legend=False), use_container_width=True)

    with col_right:
        if shap_info and not shap_info["contributions"].empty:
            cdf = shap_info["contributions"].sort_values("shap_value", ascending=True)
            colors = [PALETTE["accent"] if v >= 0 else "#64748B" for v in cdf["shap_value"]]
            fig_shap = go.Figure(
                go.Bar(
                    x=cdf["shap_value"],
                    y=[f"{lbl} ({val:.2g})" for lbl, val in zip(cdf["label"], cdf["value"])],
                    orientation="h",
                    marker_color=colors,
                )
            )
            fig_shap.update_layout(
                title=f"Local SHAP Feature Contributions ({clf_model}, Cluster {shap_info['predicted_cluster']})",
            )
            fig_shap.update_xaxes(title_text="SHAP impact on predicted class log-odds / prob")
            st.plotly_chart(style_plotly(fig_shap, height=400, show_legend=False), use_container_width=True)
        else:
            st.info("SHAP explanation unavailable for the selected model.")

# =====================================================================
# TAB 2: MULTI-ROUTE COMPARISON
# =====================================================================
with tab_compare:
    defaults = [r for r in ["MTC-18751", "MTC-23728", "MTC-18750"] if r in all_route_ids]
    if len(defaults) < 2:
        defaults = all_route_ids[:3]

    selected_routes = st.multiselect(
        "Select 2 to 5 Routes to Compare",
        all_route_ids,
        default=defaults,
        max_selections=5,
        format_func=lambda r: f"{route_labels.get(r, r)} ({r})",
    )

    if len(selected_routes) < 2:
        st.info("Select at least two routes to compare.")
    else:
        comp = df[df["route_id"].isin(selected_routes)].copy()

        # Radar chart of normalized indicators
        radar_cols = [
            ("trip_count", "Frequency"),
            ("score_headway", "Headway Reg."),
            ("operating_span_hours", "Operating Span"),
            ("unique_stops", "Stop Count"),
            ("scheduled_speed_kmh", "Sched. Speed"),
            ("peak_departure_share", "Peak Share"),
        ]
        norm_data = {}
        for col, _ in radar_cols:
            if col == "score_headway":
                norm_data[col] = comp[col] / 100.0
            else:
                col_min, col_max = df[col].min(), df[col].max()
                norm_data[col] = (comp[col] - col_min) / (col_max - col_min + 1e-9)

        fig_radar = go.Figure()
        palette = [PALETTE["accent"], PALETTE["teal"], PALETTE["amber"], "#475569", "#1D4ED8"]
        theta = [lbl for _, lbl in radar_cols] + [radar_cols[0][1]]

        for idx, (_, r) in enumerate(comp.iterrows()):
            vals = [float(norm_data[col].loc[r.name]) for col, _ in radar_cols]
            vals.append(vals[0])
            fig_radar.add_trace(
                go.Scatterpolar(
                    r=vals,
                    theta=theta,
                    fill="toself",
                    opacity=0.22 if idx > 0 else 0.30,
                    line=dict(color=palette[idx % len(palette)], width=2),
                    name=f"{r['route_short_name']} ({r['route_id']})",
                )
            )
        fig_radar.update_layout(
            polar=dict(radialaxis=dict(visible=True, range=[0, 1], gridcolor="#E2E8F0")),
            title="Normalized Route Feature Radar (Network-Scaled 0–1)",
        )

        r_col, t_col = st.columns([1.05, 1.15])
        with r_col:
            st.plotly_chart(style_plotly(fig_radar, height=370), use_container_width=True)

        with t_col:
            display_cols = [
                "route_id", "route_short_name", "trip_count", "median_headway_min",
                "median_trip_duration_min", "median_trip_distance_km", "unique_stops",
                "operating_span_hours", "routeranker_score", "cluster_label",
            ]
            st.dataframe(
                comp[display_cols].rename(
                    columns={
                        "route_id": "Route ID",
                        "route_short_name": "Route",
                        "trip_count": "Trips",
                        "median_headway_min": "Headway (m)",
                        "median_trip_duration_min": "Duration (m)",
                        "median_trip_distance_km": "Length (km)",
                        "unique_stops": "Stops",
                        "operating_span_hours": "Span (h)",
                        "routeranker_score": "Score",
                        "cluster_label": "Profile",
                    }
                ),
                use_container_width=True,
                hide_index=True,
            )

        b1, b2, b3 = st.columns(3)
        comp["label"] = comp["route_short_name"].where(comp["route_short_name"] != "", comp["route_id"]) + " (" + comp["route_id"] + ")"
        with b1:
            fig_b1 = px.bar(comp, x="label", y="trip_count", title="Scheduled Trips", color_discrete_sequence=[PALETTE["accent"]])
            st.plotly_chart(style_plotly(fig_b1, height=270, show_legend=False), use_container_width=True)
        with b2:
            fig_b2 = px.bar(comp, x="label", y="median_headway_min", title="Median Headway (min)", color_discrete_sequence=[PALETTE["teal"]])
            st.plotly_chart(style_plotly(fig_b2, height=270, show_legend=False), use_container_width=True)
        with b3:
            fig_b3 = px.bar(comp, x="label", y="median_trip_duration_min", title="Median Duration (min)", color_discrete_sequence=["#475569"])
            st.plotly_chart(style_plotly(fig_b3, height=270, show_legend=False), use_container_width=True)

# =====================================================================
# TAB 3: ROUTERANKER LEADERBOARD
# =====================================================================
with tab_rank:
    s1, s2, s3 = st.columns([1.2, 1.2, 0.8])
    with s1:
        sort_by = st.selectbox(
            "Sort Routes By",
            ["routeranker_score", "trip_count", "median_headway_min", "median_trip_distance_km", "median_trip_duration_min"],
            format_func=lambda c: {
                "routeranker_score": "RouteRanker Score",
                "trip_count": "Scheduled Trips",
                "median_headway_min": "Median Headway (min)",
                "median_trip_distance_km": "Route Length (km)",
                "median_trip_duration_min": "Median Duration (min)",
            }[c],
        )
    with s2:
        prof_filter = st.selectbox("Filter by Schedule Profile", ["All"] + sorted(df["cluster_label"].unique().tolist()))
    with s3:
        asc = st.checkbox("Ascending order", value=(sort_by == "median_headway_min"))

    lb = df.copy()
    if prof_filter != "All":
        lb = lb[lb["cluster_label"] == prof_filter]
    lb = lb.sort_values(sort_by, ascending=asc).reset_index(drop=True)

    show_cols = [
        "routeranker_rank", "route_id", "route_short_name", "route_long_name",
        "routeranker_score", "trip_count", "median_headway_min",
        "median_trip_duration_min", "median_trip_distance_km", "unique_stops", "cluster_label",
    ]
    st.dataframe(lb[show_cols].head(250), use_container_width=True, hide_index=True)

    with st.expander("RouteRanker Score Methodology & Limitations"):
        st.dataframe(
            pd.DataFrame(RANKER_COMPONENT_INFO, columns=["Component", "Metric", "Weight", "Schedule Logic"]),
            use_container_width=True,
            hide_index=True,
        )
        st.caption(
            "Scores are min-max normalized across the 3,933 modeled GTFS routes (log1p-scaled for trip count; "
            "single-trip routes receive 0 headway score). This index reflects schedule intensity and regularity only, "
            "not observed passenger demand or operational performance."
        )
