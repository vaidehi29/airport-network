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
    at.switch_page("app_pages/overview.py").run()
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


@pytest.mark.skipif(not APP_AIRPORTS_PATH.exists(), reason="run the pipeline first")
@pytest.mark.parametrize("page", ["app_pages/rankings.py", "app_pages/closures.py"])
def test_explore_pages_render(page):
    at = AppTest.from_file(APP, default_timeout=120).run()
    at.switch_page(page).run()
    assert not at.exception
    assert not at.error
    assert len(at.get("plotly_chart")) >= 1


@pytest.mark.skipif(not APP_AIRPORTS_PATH.exists(), reason="run the pipeline first")
def test_rankings_page_measure_selector_changes_top_airport():
    at = AppTest.from_file(APP, default_timeout=120).run()
    at.switch_page("app_pages/rankings.py").run()
    expected = {"degree": "AMS", "betweenness": "CDG", "pagerank": "ATL"}
    for metric, iata in expected.items():
        at.radio(key="metric").set_value(metric).run()
        assert not at.exception
        assert at.dataframe[0].value["iata"].iloc[0] == iata
    at.text_input(key="search").set_value("ANC").run()
    assert at.dataframe[0].value["iata"].tolist() == ["ANC"]


@pytest.mark.skipif(not APP_AIRPORTS_PATH.exists(), reason="run the pipeline first")
def test_closures_page_strategy_toggles():
    at = AppTest.from_file(APP, default_timeout=120).run()
    at.switch_page("app_pages/closures.py").run()
    at.radio(key="measure").set_value("efficiency").run()
    at.multiselect(key="strategies").set_value(["betweenness_static"]).run()
    at.checkbox(key="show_random").uncheck().run()
    assert not at.exception and not at.error


@pytest.mark.skipif(not APP_AIRPORTS_PATH.exists(), reason="run the pipeline first")
def test_what_if_page_responds_to_controls():
    at = AppTest.from_file(APP, default_timeout=180).run()   # home page
    assert not at.exception and not at.error
    assert at.title[0].value == "Close airports yourself"
    assert all(m.value not in ("", "nan", "None") for m in at.metric)
    at.slider(key="preset_n").set_value(202).run()
    assert not at.exception and not at.error
    values = {m.label: m.value for m in at.metric}
    assert values["Largest connected group"] == "49.8%"
    assert values["Airports cut off"] == "1,437"
    at.slider(key="preset_n").set_value(0).run()
    assert any("intact network" in i.value for i in at.info)
    at.radio(key="mode").set_value("custom").run()
    import pandas as pd
    a = pd.read_csv(APP_AIRPORTS_PATH, keep_default_na=False)
    anc, per = (int(a.loc[a["iata"] == c, "airport_id"].iloc[0]) for c in ("ANC", "PER"))
    at.multiselect(key="custom").set_value([anc, per]).run()
    assert not at.exception and not at.error
    values = {m.label: m.value for m in at.metric}
    assert (values["Largest connected group"], values["Airports cut off"]) == ("96.1%", "124")
    assert len(at.get("plotly_chart")) == 1
