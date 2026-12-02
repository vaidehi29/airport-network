"""
COMPONENT : Streamlit app — entry point
PURPOSE   : Page setup, navigation, and the historical-data notice shown on
            every page.
INPUTS    : app_pages/*.py; saved results in artifacts/ and figures/
OUTPUTS   : The interactive web app
DEPENDS ON: streamlit, app_pages
WHY       : Week 3 deliverable: let anyone explore the measured results.
            Expensive computations (betweenness, the closure simulation) are
            never run here; pages load precomputed results (CLAUDE.md 9).

Usage:
    streamlit run app.py
"""

import streamlit as st

from app_pages.common import SNAPSHOT_NOTE

st.set_page_config(page_title="Airline Network Resilience", page_icon="✈️", layout="wide")

pages = [
    # Home page: the interactive "what if" page is the app's main attraction.
    st.Page("app_pages/what_if.py", title="Close airports yourself", icon="🛑", default=True),
    st.Page("app_pages/overview.py", title="Overview", icon="🏠"),
    st.Page("app_pages/rankings.py", title="Airport rankings", icon="🏆"),
    st.Page("app_pages/closures.py", title="Closure simulation", icon="📉"),
]
nav = st.navigation(pages)

with st.sidebar:
    st.caption(SNAPSHOT_NOTE)
    st.caption("Source code, method, and full report: see the project README and "
               "notebooks/analysis.ipynb.")

nav.run()
