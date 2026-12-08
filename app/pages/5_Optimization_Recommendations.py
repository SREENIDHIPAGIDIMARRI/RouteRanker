"""Module 5: Optimization & Recommendations — Scenario Engine and Explainable Actions."""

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

from components.hero_3d import render_3d_optimization_hero
from components.ui import (
    cached_master_routes,
    cached_overlap_pairs,
    cached_recommendations,
    render_kpi_row,
    render_page_header,
    style_plotly,
)
from src.config import PALETTE
from src.optimization import (
    OBJECTIVE_DOCUMENTATION,
    compute_network_reference,
    generate_route_scenarios,
)

df = cached_master_routes()
if df.empty:
    render_page_header(
        "Optimization & Recommendations",
        "Constraint-aware schedule scenario evaluation and evidence-backed route recommendations.",
    )
    st.error("Route feature dataset unavailable.")
    st.stop()

hero_slot = st.empty()

route_labels = df.set_index("route_id")["display_name"].to_dict()
all_route_ids = df["route_id"].astype(str).tolist()
net_ref = compute_network_reference(df)
pairs_df = cached_overlap_pairs(min_shared=8, min_jaccard=0.55)

# Map max Jaccard overlap per route
max_overlap_map: dict[str, float] = {}
if not pairs_df.empty:
    for _, r in pairs_df.iterrows():
        for col in ("route_a", "route_b"):
            rid = str(r[col])
            max_overlap_map[rid] = max(max_overlap_map.get(rid, 0.0), float(r["jaccard_similarity"]))

tab_opt, tab_rec = st.tabs(["Scenario Optimization Engine", "Route Recommendations"])

# =====================================================================
# TAB 1: SCENARIO OPTIMIZATION ENGINE
# =====================================================================
with tab_opt:
    sel_route = st.selectbox(
        "Select Route to Optimize",
        all_route_ids,
        index=all_route_ids.index("MTC-18751") if "MTC-18751" in all_route_ids else 0,
        format_func=lambda r: f"{route_labels.get(r, r)} ({r})",
        key="opt_route",
    )

    row = df[df["route_id"] == sel_route].iloc[0]
    base_trips = max(1, int(round(float(row["trip_count"]))))
    base_hw = float(row["median_headway_min"])
    base_span = float(row["operating_span_hours"])
    base_stops = int(round(float(row["unique_stops"])))
    ovl_j = max_overlap_map.get(sel_route, 0.0)

    ctrl_col, res_col = st.columns([0.95, 1.55])

    with ctrl_col:
        st.markdown('<div class="rr-section-label">User-Defined Schedule Parameters</div>', unsafe_allow_html=True)
        u_trips = st.slider(
            "Scheduled Trips / Day",
            min_value=1,
            max_value=max(25, min(250, base_trips * 2 + 10)),
            value=base_trips,
            step=1,
        )
        u_hw = st.slider(
            "Median Headway (min)",
            min_value=4.0,
            max_value=max(120.0, min(240.0, round(base_hw * 1.5, 0))),
            value=float(min(max(base_hw, 4.0), max(120.0, min(240.0, round(base_hw * 1.5, 0))))),
            step=1.0,
        )
        u_span = st.slider(
            "Operating Span (hours)",
            min_value=0.0,
            max_value=24.0,
            value=float(round(base_span, 1)),
            step=0.5,
        )
        u_stop_delta = st.slider(
            "Hypothetical Stop-Count Change",
            min_value=-5,
            max_value=5,
            value=0,
            step=1,
        )
        u_dur_factor = st.slider(
            "Journey Runtime Factor",
            min_value=0.85,
            max_value=1.15,
            value=1.00,
            step=0.05,
        )

    scen_df, best_feas = generate_route_scenarios(
        row,
        net_ref,
        user_params={
            "trips": u_trips,
            "headway_min": u_hw,
            "span_hours": u_span,
            "stop_delta": u_stop_delta,
            "duration_factor": u_dur_factor,
        },
        max_overlap_jaccard=ovl_j,
    )

    base_row = scen_df[scen_df["scenario"] == "Baseline"].iloc[0]
    user_row = scen_df[scen_df["scenario"] == "User-Defined"].iloc[0]

    with hero_slot.container():
        render_3d_optimization_hero(
            route_id=sel_route,
            route_short=str(row.get("route_short_name", "") or sel_route),
            scen_df=scen_df,
            user_trips=int(u_trips),
            user_hw=float(u_hw),
            feasible=bool(user_row["feasible"]),
        )

    with res_col:
        feas_tone = "pos" if user_row["feasible"] else "warn"
        feas_txt = "Feasible" if user_row["feasible"] else "Constraint Flag"
        render_kpi_row(
            [
                {"label": "Baseline Score", "value": f"{base_row['objective_score']:.1f}", "meta": f"{int(base_row['trips'])} trips | {base_row['headway_min']:.1f}m hw"},
                {
                    "label": "User Scenario",
                    "value": f"{user_row['objective_score']:.1f}",
                    "meta": f"{user_row['score_delta']:+.1f} pts ({user_row['score_pct_change']:+.1f}%)",
                    "tone": "pos" if user_row["score_delta"] >= 0 else "neg",
                },
                {
                    "label": "Best Feasible",
                    "value": f"{best_feas['objective_score']:.1f}",
                    "meta": f"{int(best_feas['trips'])} trips | {best_feas['headway_min']:.1f}m hw",
                },
                {"label": "Constraint Status", "value": feas_txt, "meta": f"Est. {int(user_row['est_vehicles'])} vehicles", "tone": feas_tone},
            ]
        )

        st.markdown("<div style='height:0.65rem'></div>", unsafe_allow_html=True)

        # Scenario objective comparison bar chart
        scen_colors = [
            "#64748B" if s == "Baseline"
            else PALETTE["accent"] if s == "User-Defined"
            else PALETTE["teal"] if s == "Optimal Feasible"
            else "#94A3B8"
            for s in scen_df["scenario"]
        ]
        fig_sc = go.Figure(
            go.Bar(
                x=scen_df["scenario"],
                y=scen_df["objective_score"],
                marker_color=scen_colors,
                text=[f"{v:.1f} ({d:+.1f})" for v, d in zip(scen_df["objective_score"], scen_df["score_delta"])],
                textposition="outside",
            )
        )
        fig_sc.update_layout(title="Schedule Proxy Objective Across Scenarios (0–100)")
        fig_sc.update_yaxes(range=[0, max(105, float(scen_df["objective_score"].max()) + 12)], title_text="Objective Score")
        st.plotly_chart(style_plotly(fig_sc, height=300, show_legend=False), use_container_width=True)

    # Detailed scenario table + secondary chart
    st.markdown('<div class="rr-section-label">Scenario Comparison & Constraint Audit</div>', unsafe_allow_html=True)
    disp_cols = [
        "scenario", "trips", "headway_min", "span_hours", "stops",
        "est_vehicles", "objective_score", "score_delta", "score_pct_change", "feasible", "violations",
    ]
    st.dataframe(
        scen_df[disp_cols].rename(
            columns={
                "scenario": "Scenario",
                "trips": "Trips",
                "headway_min": "Headway (m)",
                "span_hours": "Span (h)",
                "stops": "Stops",
                "est_vehicles": "Est. Fleet",
                "objective_score": "Objective",
                "score_delta": "Delta",
                "score_pct_change": "% Change",
                "feasible": "Feasible",
                "violations": "Constraint Notes",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )

    p1, p2 = st.columns(2)
    with p1:
        fig_th = px.bar(
            scen_df,
            x="scenario",
            y=["trips", "headway_min"],
            barmode="group",
            title="Trips vs Headway Across Scenarios",
            color_discrete_map={"trips": PALETTE["accent"], "headway_min": PALETTE["teal"]},
        )
        st.plotly_chart(style_plotly(fig_th, height=270), use_container_width=True)
    with p2:
        fig_sp = px.bar(
            scen_df,
            x="scenario",
            y=["s_freq", "s_headway", "s_span", "s_stops"],
            barmode="group",
            title="Normalized Sub-Scores by Scenario (0–100)",
            color_discrete_sequence=[PALETTE["accent"], PALETTE["teal"], "#475569", "#94A3B8"],
        )
        st.plotly_chart(style_plotly(fig_sp, height=270), use_container_width=True)

    with st.expander("Objective Function Formula, Constraints & Assumptions"):
        st.code(OBJECTIVE_DOCUMENTATION["formula"], language="text")
        w_df = pd.DataFrame(
            list(OBJECTIVE_DOCUMENTATION["weights"].items()),
            columns=["Component", "Weight"],
        )
        st.dataframe(w_df, use_container_width=True, hide_index=True)
        for note in OBJECTIVE_DOCUMENTATION["assumptions"]:
            st.caption(f"• {note}")

# =====================================================================
# TAB 2: EXPLAINABLE RECOMMENDATIONS
# =====================================================================
with tab_rec:
    recs = cached_recommendations()
    if recs.empty:
        st.warning("Recommendations could not be generated.")
    else:
        rf1, rf2, rf3 = st.columns([1.3, 1.0, 1.2])
        with rf1:
            issues = ["All"] + sorted(recs["issue"].unique().tolist())
            sel_issue = st.selectbox("Filter by Issue", issues)
        with rf2:
            confs = ["All"] + sorted(recs["confidence_level"].unique().tolist())
            sel_conf = st.selectbox("Confidence Level", confs)
        with rf3:
            rec_search = st.text_input("Search Route ID or Name", placeholder="e.g. MTC-18750 or 29A")

        f_recs = recs.copy()
        if sel_issue != "All":
            f_recs = f_recs[f_recs["issue"] == sel_issue]
        if sel_conf != "All":
            f_recs = f_recs[f_recs["confidence_level"] == sel_conf]
        if rec_search.strip():
            q = rec_search.strip().lower()
            f_recs = f_recs[
                f_recs["route_id"].str.lower().str.contains(q, na=False)
                | f_recs["route_short_name"].astype(str).str.lower().str.contains(q, na=False)
                | f_recs["route_long_name"].astype(str).str.lower().str.contains(q, na=False)
            ]

        n_flagged = int((recs["issue"] != "No Schedule Anomaly Flagged").sum())
        n_wide = int((recs["issue"] == "Wide Scheduled Headway").sum())
        n_ovl = int((recs["issue"] == "Substantial Corridor Stop Overlap").sum())

        render_kpi_row(
            [
                {"label": "Routes Displayed", "value": f"{len(f_recs):,}", "meta": f"of {len(recs):,} modeled"},
                {"label": "Actionable Flags", "value": f"{n_flagged:,}", "meta": "Schedule / overlap triggers"},
                {"label": "Wide Headway (>30m)", "value": f"{n_wide:,}", "meta": "Multi-trip routes"},
                {"label": "Corridor Overlap (>=0.65)", "value": f"{n_ovl:,}", "meta": "Stop-set Jaccard trigger", "tone": "warn"},
            ]
        )

        st.markdown("<div style='height:0.75rem'></div>", unsafe_allow_html=True)

        issue_counts = recs["issue"].value_counts().reset_index()
        issue_counts.columns = ["Issue", "Routes"]
        fig_iss = px.bar(
            issue_counts.sort_values("Routes", ascending=True),
            x="Routes",
            y="Issue",
            orientation="h",
            title="Recommendation Distribution Across Network",
            color_discrete_sequence=[PALETTE["accent"]],
        )
        st.plotly_chart(style_plotly(fig_iss, height=260, show_legend=False), use_container_width=True)

        st.markdown('<div class="rr-section-label">Route-Level Explainable Recommendations (Top 50 Shown)</div>', unsafe_allow_html=True)
        for _, r in f_recs.head(50).iterrows():
            title = f"{r['route_id']} ({r['route_short_name']}) — {r['issue']} | {r['confidence_level']}"
            with st.expander(title):
                c_a, c_b = st.columns(2)
                with c_a:
                    st.markdown(f"**Route:** {r['route_id']} — {r['route_short_name']} {r['route_long_name']}")
                    st.markdown(f"**Identified Issue:** {r['issue']}")
                    st.markdown(f"**Supporting Data:** {r['supporting_data']}")
                    st.markdown(f"**Explanation:** {r['explanation']}")
                with c_b:
                    st.markdown(f"**Proposed Action:** {r['proposed_action']}")
                    st.markdown(f"**Expected Proxy Effect:** {r['expected_objective_effect']}")
                    st.markdown(f"**Confidence Level:** {r['confidence_level']}")
                    st.caption(f"**Limitations:** {r['limitations']}")
