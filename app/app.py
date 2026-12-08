"""RouteRanker — AI-Powered Public Transit Route Intelligence and Optimization Platform."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
APP_DIR = ROOT / "app"
for p in (str(ROOT), str(APP_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from components.ui import inject_theme, render_sidebar

st.set_page_config(
    page_title="RouteRanker",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_theme()
render_sidebar()

pages = [
    st.Page("pages/1_Network_Overview.py", title="Network Overview", default=True),
    st.Page("pages/2_Route_Intelligence.py", title="Route Intelligence"),
    st.Page("pages/3_ML_Intelligence.py", title="ML Intelligence"),
    st.Page("pages/4_Geospatial_Intelligence.py", title="Geospatial Intelligence"),
    st.Page("pages/5_Optimization_Recommendations.py", title="Optimization & Recommendations"),
]

nav = st.navigation(pages)
nav.run()
