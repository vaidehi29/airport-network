"""
COMPONENT : Tests — Streamlit app
PURPOSE   : Render every page with Streamlit's built-in AppTest and check it
            shows no exception; check a missing artifact gives a clear message
            with the regenerate command instead of a stack trace.
INPUTS    : app.py, app_pages/, artifacts/
OUTPUTS   : pytest results
DEPENDS ON: streamlit (AppTest ships with it)
WHY       : CLAUDE.md section 9: the app must never show a blank page or an
            unexplained stack trace.
"""

from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from src.export_app_data import APP_AIRPORTS_PATH

ROOT = Path(__file__).resolve().parent.parent
APP = str(ROOT / "app.py")


@pytest.fixture(autouse=True)
def fresh_cache():
    # Cached loaders persist across AppTest runs in one process.
    st.cache_data.clear()
    st.cache_resource.clear()
    yield
    st.cache_data.clear()
    st.cache_resource.clear()


@pytest.mark.skipif(not APP_AIRPORTS_PATH.exists(), reason="run the pipeline first")
def test_overview_renders_measured_numbers():
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    assert not at.error
    labels = {m.label: m.value for m in at.metric}
    assert len(labels) == 4
    assert any("Headline finding" in i.value for i in at.info)
    assert all(v not in ("", "nan", "None") for v in labels.values())


def test_missing_artifacts_show_message_not_traceback(tmp_path, monkeypatch):
    monkeypatch.setenv("AIRPORT_ARTIFACTS_DIR", str(tmp_path))   # empty folder
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    assert at.error and "cannot load its saved results" in at.error[0].value
    assert any("python -m src." in c.value for c in at.code)
