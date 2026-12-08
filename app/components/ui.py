"""Shared UI styling, caching wrappers, sidebar branding, and minimal chart helpers."""

from __future__ import annotations

from datetime import datetime
from html import escape
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.classification import evaluate_saved_classifiers
from src.clustering import build_clustering_analysis
from src.config import PALETTE
from src.coverage_analysis import analyze_stop_density_and_coverage
from src.data_loader import (
    get_dataset_inventory,
    load_clean_stops,
    load_master_routes,
    load_recommendations,
    load_trip_features,
)
from src.data_preprocessing import generate_data_quality_report
from src.explainability import compute_global_shap
from src.geospatial import build_representative_route_sequences
from src.recommendations import build_structured_recommendations
from src.route_overlap import build_route_stop_index, compute_network_high_overlap_pairs
from src.route_ranking import compute_routeranker_scores

STYLE_PATH = Path(__file__).resolve().parents[1] / "styles" / "theme.css"


def inject_theme() -> None:
    if STYLE_PATH.exists():
        css = STYLE_PATH.read_text(encoding="utf-8")
        st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def render_page_header(title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="rr-page-header">
            <div class="rr-page-title">{escape(title)}</div>
            <div class="rr-page-sub">{escape(subtitle)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_row(items: list[dict[str, str]]) -> None:
    """Render a clean horizontal row of minimal KPI cards."""
    cols = st.columns(len(items))
    for col, item in zip(cols, items):
        meta = item.get("meta", "")
        tone = item.get("tone", "")
        meta_html = f'<div class="rr-kpi-meta {escape(tone)}">{escape(meta)}</div>' if meta else ""
        col.markdown(
            f"""
            <div class="rr-kpi-card">
                <div class="rr-kpi-label">{escape(item["label"])}</div>
                <div class="rr-kpi-value">{escape(str(item["value"]))}</div>
                {meta_html}
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_sidebar() -> None:
    """Minimal branding and dataset health summary in the sidebar."""
    with st.sidebar:
        st.markdown(
            """
            <div class="rr-brand-box">
                <div style="display:flex;align-items:center;gap:10px;">
                    <svg width="26" height="26" viewBox="0 0 28 28" fill="none" xmlns="http://www.w3.org/2000/svg">
                        <rect width="28" height="28" rx="7" fill="#0F172A"/>
                        <path d="M7 19L12 10L17 15L21 8" stroke="#60A5FA" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"/>
                        <circle cx="7" cy="19" r="2" fill="#FFFFFF"/>
                        <circle cx="21" cy="8" r="2" fill="#FFFFFF"/>
                    </svg>
                    <div>
                        <div style="font-size:1.02rem;font-weight:700;color:#0F172A;line-height:1.1;">RouteRanker</div>
                        <div style="font-size:0.74rem;color:#64748B;">Transit Intelligence Platform</div>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        inv = cached_inventory()
        df = cached_master_routes()
        stops = cached_stops()
        ts = (
            datetime.fromtimestamp(inv["latest_mtime"]).strftime("%Y-%m-%d %H:%M")
            if inv.get("latest_mtime")
            else "N/A"
        )
        n_routes = f"{len(df):,}" if not df.empty else "0"
        n_trips = f"{int(df['trip_count'].sum()):,}" if not df.empty else "0"
        n_stops = f"{len(stops):,}" if not stops.empty else "0"

        st.markdown(
            f"""
            <div class="rr-sidebar-meta">
                <div style="font-weight:600;color:#0F172A;margin-bottom:4px;">MTC GTFS Feed</div>
                Routes modeled: <strong>{n_routes}</strong><br/>
                Valid trips: <strong>{n_trips}</strong><br/>
                Unique stops: <strong>{n_stops}</strong><br/>
                Artifacts updated: {escape(ts)}
            </div>
            """,
            unsafe_allow_html=True,
        )

        if inv.get("missing"):
            st.warning("Missing artifacts: " + ", ".join(inv["missing"]))

        ppt_path = Path(__file__).resolve().parents[2] / "RouteRanker_Presentation.pptx"
        if ppt_path.exists():
            st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)
            st.download_button(
                "Download Deck (.pptx)",
                data=ppt_path.read_bytes(),
                file_name="RouteRanker_Presentation.pptx",
                mime="application/vnd.openxmlformats-officedocument.presentationml.presentation",
                use_container_width=True,
            )


def style_plotly(fig: go.Figure, height: int = 340, show_legend: bool = True) -> go.Figure:
    """Apply clean, minimal white-card Plotly styling."""
    fig.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=16, r=16, t=34, b=16),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(family="Inter, sans-serif", size=12, color=PALETTE["ink"]),
        showlegend=show_legend,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1.0,
            font=dict(size=11),
        ),
        xaxis=dict(showgrid=False, linecolor="#E2E8F0", tickfont=dict(color="#475569")),
        yaxis=dict(gridcolor="#F1F5F9", zerolinecolor="#E2E8F0", tickfont=dict(color="#475569")),
        title=dict(font=dict(size=14, color=PALETTE["ink"]), x=0.01, xanchor="left"),
    )
    return fig


# --- Cached Dataset & Computation Wrappers ---

@st.cache_data(show_spinner=False)
def cached_inventory() -> dict[str, Any]:
    return get_dataset_inventory()


@st.cache_data(show_spinner=False)
def cached_master_routes() -> pd.DataFrame:
    df = load_master_routes()
    if df.empty:
        return df
    return compute_routeranker_scores(df)


@st.cache_data(show_spinner=False)
def cached_trip_features() -> pd.DataFrame:
    return load_trip_features()


@st.cache_data(show_spinner=False)
def cached_stops() -> pd.DataFrame:
    return load_clean_stops()


@st.cache_data(show_spinner=False)
def cached_quality_report() -> dict[str, Any]:
    return generate_data_quality_report()


@st.cache_data(show_spinner=False)
def cached_clustering() -> dict[str, Any]:
    df = cached_master_routes()
    return build_clustering_analysis(df)


@st.cache_data(show_spinner=False)
def cached_classification() -> dict[str, Any]:
    df = cached_master_routes()
    return evaluate_saved_classifiers(df)


@st.cache_data(show_spinner=False)
def cached_global_shap(model_choice: str) -> dict[str, Any]:
    df = cached_master_routes()
    return compute_global_shap(df, model_choice=model_choice, sample_size=250)


@st.cache_data(show_spinner=False)
def cached_rep_sequences() -> pd.DataFrame:
    return build_representative_route_sequences()


@st.cache_data(show_spinner=False)
def cached_route_stop_index() -> dict[str, set[str]]:
    return build_route_stop_index()


@st.cache_data(show_spinner=False)
def cached_overlap_pairs(min_shared: int = 8, min_jaccard: float = 0.50) -> pd.DataFrame:
    idx = cached_route_stop_index()
    routes = cached_master_routes()
    return compute_network_high_overlap_pairs(
        idx, route_meta=routes, min_shared_stops=min_shared, min_jaccard=min_jaccard, max_pairs=250
    )


@st.cache_data(show_spinner=False)
def cached_coverage(buffer_meters: float = 500.0) -> dict[str, Any]:
    stops = cached_stops()
    return analyze_stop_density_and_coverage(stops, buffer_meters=buffer_meters, grid_step_km=1.5)


@st.cache_data(show_spinner=False)
def cached_recommendations() -> pd.DataFrame:
    df = cached_master_routes()
    saved = load_recommendations()
    pairs = cached_overlap_pairs(min_shared=8, min_jaccard=0.55)
    return build_structured_recommendations(df, saved_recs=saved, overlap_pairs=pairs)
