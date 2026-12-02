"""
COMPONENT : Tests — app data export and access
PURPOSE   : Check the app-ready files are complete and match the results, the
            graph rebuilt from them matches the pipeline's graph, missing or
            mismatched files raise a clear MissingArtifact, and the headline
            numbers equal the saved summaries.
INPUTS    : artifacts/app_*.csv and summaries; temporary copies
OUTPUTS   : pytest results
DEPENDS ON: src.app_data, src.export_app_data
WHY       : The deployed app rebuilds the network from these files only; a
            silent mismatch would show numbers that differ from the README.
"""

import json
import shutil

import pandas as pd
import pytest

from src import app_data
from src.config import ARTIFACTS_DIR
from src.export_app_data import APP_AIRPORTS_PATH, APP_ROUTES_PATH

needs_app_data = pytest.mark.skipif(
    not (APP_AIRPORTS_PATH.exists() and APP_ROUTES_PATH.exists()),
    reason="run `python -m src.export_app_data` first",
)


@pytest.fixture
def artifacts_copy(tmp_path, monkeypatch):
    """A writable copy of the artifacts folder, used by app_data."""
    dst = tmp_path / "artifacts"
    shutil.copytree(ARTIFACTS_DIR, dst)
    monkeypatch.setenv("AIRPORT_ARTIFACTS_DIR", str(dst))
    return dst


def test_missing_artifact_names_file_and_command(tmp_path, monkeypatch):
    monkeypatch.setenv("AIRPORT_ARTIFACTS_DIR", str(tmp_path))
    with pytest.raises(app_data.MissingArtifact) as err:
        app_data.load_routes()
    assert "app_routes.csv" in str(err.value)
    assert err.value.command == "python -m src.export_app_data"
    with pytest.raises(app_data.MissingArtifact) as err:
        app_data.load_summaries()
    assert err.value.command.startswith("python -m src.")


@needs_app_data
def test_app_files_match_results():
    a, r, s = app_data.load_airports(), app_data.load_routes(), app_data.load_summaries()
    app_data.check_consistency(a, r, s)                       # does not raise
    assert a["airport_id"].is_unique and len(a) == s["simulation"]["nodes"]
    assert (r["airport_a"] < r["airport_b"]).all()            # each route once
    assert not r.duplicated(["airport_a", "airport_b"]).any()
    assert a[["latitude", "longitude"]].notna().all().all()
    assert not (a[["iata", "name", "city", "country"]] == "nan").any().any()
    assert r["reciprocal"].sum() == s["graph"]["undirected_edges_reciprocal"]


@needs_app_data
def test_app_graph_matches_pipeline_graph():
    from src.build_graph import build_graph, load_clean_tables, to_undirected

    U = app_data.build_app_graph(app_data.load_airports(), app_data.load_routes())
    try:
        P = to_undirected(build_graph(*load_clean_tables()))
    except FileNotFoundError:
        pytest.skip("processed data not built")
    assert set(U.nodes()) == set(P.nodes())
    assert {frozenset(e) for e in U.edges()} == {frozenset(e) for e in P.edges()}


@needs_app_data
def test_mismatched_files_are_rejected(artifacts_copy):
    routes = pd.read_csv(artifacts_copy / "app_routes.csv")
    routes.iloc[:-1].to_csv(artifacts_copy / "app_routes.csv", index=False)
    with pytest.raises(app_data.MissingArtifact):
        app_data.check_consistency(app_data.load_airports(), app_data.load_routes(),
                                   app_data.load_summaries())


@needs_app_data
def test_headline_numbers_equal_summaries():
    s = app_data.load_summaries()
    h = app_data.headline_numbers(s)
    sim = json.loads((ARTIFACTS_DIR / "simulation_summary.json").read_text(encoding="utf-8"))
    assert h.btw_closures_to_half == sim["targeted"]["betweenness_static"]["closures_to_lcc_below_threshold"]
    assert h.random_final_min == sim["random"]["final"]["lcc_fraction"]["min"]
    assert h.btw_eff_5pct == pytest.approx(
        sim["targeted"]["betweenness_static"]["at"]["5%"]["efficiency"] / sim["intact"]["efficiency"])
    assert h.overlap_degree_betweenness == s["centrality"]["top_20_overlap"]["degree_vs_betweenness"]
