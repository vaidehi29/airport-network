"""
COMPONENT : Streamlit app — shared page helpers
PURPOSE   : Cached data loaders and the error/notice blocks every page uses.
INPUTS    : src.app_data
OUTPUTS   : Streamlit elements; cached tables, summaries, and graph
DEPENDS ON: streamlit, src.app_data
WHY       : Load each saved result once per session (st.cache_*), and show
            the same clear message on any page if a result is missing.
"""

from __future__ import annotations

import time

import streamlit as st

from src import app_data

SNAPSHOT_NOTE = ("Data: OpenFlights airports and routes, a **historical snapshot**, not "
                 "today's airline network. Analytical exercise, not operational or safety guidance.")


@st.cache_data(show_spinner=False)
def airports():
    return app_data.load_airports()


@st.cache_data(show_spinner=False)
def routes():
    return app_data.load_routes()


@st.cache_data(show_spinner=False)
def summaries():
    return app_data.load_summaries()


@st.cache_resource(show_spinner=False)
def graph():
    return app_data.build_app_graph(airports(), routes())


def load_or_stop():
    """Load and check the core data; on failure show what to run and stop the page."""
    try:
        a, r, s = airports(), routes(), summaries()
        app_data.check_consistency(a, r, s)
        return a, r, s
    except app_data.MissingArtifact as err:
        st.error(f"**The app cannot load its saved results.** {err}")
        st.markdown("Regenerate them from the project folder with:")
        st.code(err.command, language="bash")
        st.stop()


@st.cache_data(show_spinner=False)
def simulation_curves():
    try:
        return app_data.load_simulation_curves()
    except app_data.MissingArtifact as err:
        st.error(f"**The app cannot load its saved results.** {err}")
        st.code(err.command, language="bash")
        st.stop()


@st.cache_data(show_spinner=False, max_entries=64)
def what_if_result(closed: tuple[int, ...], intact_efficiency: float) -> dict:
    """Live damage for one set of closed airports, cached by that set
    (callers pass a sorted tuple, so the same set is computed once).
    `seconds` is how long that first calculation took on this machine, so
    the deployed app reports its own speed (Day 18)."""
    U = graph()                       # built before timing starts
    start = time.perf_counter()
    result = app_data.what_if(U, list(closed), intact_efficiency)
    return {**result, "seconds": time.perf_counter() - start}
