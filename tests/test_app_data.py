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


# --- Explore pages (Day 16) -------------------------------------------------

@needs_app_data
def test_rankings_top_airport_per_measure_matches_saved_results():
    a, s = app_data.load_airports(), app_data.load_summaries()
    bridges = app_data.bridge_ids(s)
    top20 = pd.read_csv(ARTIFACTS_DIR / "top20_comparison.csv", keep_default_na=False)
    for metric in app_data.METRICS:
        t = app_data.rankings_table(a, metric, 20, bridges)
        assert len(t) == 20
        assert t["iata"].tolist() == top20[f"{metric}_iata"].tolist()
    # Bridges flagged exactly as in centrality_summary.json.
    flagged = app_data.rankings_table(a, "betweenness", 20, bridges)
    expected = {b["iata"] for b in s["centrality"]["top_20_betweenness_not_top_20_degree"]}
    assert set(flagged.loc[flagged["bridge"], "iata"]) == expected


@needs_app_data
def test_rankings_search_and_country_filter():
    a, s = app_data.load_airports(), app_data.load_summaries()
    hit = app_data.rankings_table(a, "betweenness", 10, app_data.bridge_ids(s), search="anchorage")
    assert hit["iata"].tolist() == ["ANC"]
    assert (hit.loc[0, "betweenness_rank"], hit.loc[0, "degree_rank"]) == (3, 290)
    assert bool(hit.loc[0, "bridge"])
    assert app_data.rankings_table(a, "degree", 10, search="anc")["iata"].tolist() == ["ANC"]
    paris = app_data.rankings_table(a, "degree", 10, search="paris")      # not an IATA code
    assert "CDG" in paris["iata"].tolist() and (paris["city"] == "Paris").any()
    au = app_data.rankings_table(a, "degree", 100, country="Australia")
    assert set(au["country"]) == {"Australia"}
    assert au["degree_rank"].is_monotonic_increasing
    assert app_data.rankings_table(a, "degree", 10, search="zzzz-no-such-airport").empty


def test_rankings_rejects_unknown_metric():
    with pytest.raises(ValueError):
        app_data.rankings_table(pd.DataFrame(), "closeness", 10)


@needs_app_data
def test_curve_table_closed_airport_matches_saved_order():
    a, s = app_data.load_airports(), app_data.load_summaries()
    lcc, eff = app_data.load_simulation_curves()
    eff0 = s["simulation"]["intact"]["efficiency"]
    c = app_data.curve_table(lcc, eff, a, "lcc", eff0)
    assert len(c) == len(lcc)
    iata = a.set_index("airport_id")["iata"]
    for run in s["simulation"]["targeted"]:
        first = c[(c["run"] == run) & c["n_removed"].between(1, 10)].sort_values("n_removed")
        assert first["closed_iata"].tolist() == s["simulation"]["targeted"][run]["first_10_closed"]
    start = c[c["n_removed"] == 0]
    assert (start["closed_iata"] == "").all()
    assert start["value"].iloc[0] == pytest.approx(100 * s["simulation"]["intact"]["lcc_fraction"])
    e = app_data.curve_table(lcc, eff, a, "efficiency", eff0)
    assert e.loc[e["n_removed"] == 0, "value"].eq(100).all()       # % of intact
    assert e["closed_iata"].notna().all() and len(e) == len(eff)
    del iata


@needs_app_data
def test_rank_scatter_leaves_out_zero_betweenness():
    a, s = app_data.load_airports(), app_data.load_summaries()
    sc = app_data.rank_scatter_table(a, app_data.bridge_ids(s))
    assert len(sc) == len(a) - s["centrality"]["airports_with_zero_betweenness"]
    assert sc["bridge"].sum() == len(app_data.bridge_ids(s))


# --- "Close airports yourself" (Day 17) ---------------------------------------

@pytest.fixture(scope="module")
def live():
    if not (APP_AIRPORTS_PATH.exists() and APP_ROUTES_PATH.exists()):
        pytest.skip("run `python -m src.export_app_data` first")
    a, r, s = app_data.load_airports(), app_data.load_routes(), app_data.load_summaries()
    lcc, eff = app_data.load_simulation_curves()
    return a, app_data.build_app_graph(a, r), s, lcc, eff


def test_live_preset_equals_saved_simulation(live):
    a, U, s, lcc, eff = live
    eff0 = s["simulation"]["intact"]["efficiency"]
    sim = s["simulation"]["targeted"]["betweenness_static"]
    n = sim["closures_to_lcc_below_threshold"]                 # 202 (Measured, Day 11)
    r = app_data.what_if(U, app_data.preset_closures(a, "betweenness", n), eff0)
    saved = lcc[(lcc["run"] == "betweenness_static") & (lcc["n_removed"] == n)]["lcc_fraction"]
    assert r["lcc_fraction"] == saved.iloc[0]
    assert (r["cut_off"], r["cut_off_groups"], r["no_routes_left"]) == (1437, 881, 710)
    # Efficiency at a checkpoint equals the saved value exactly.
    r200 = app_data.what_if(U, app_data.preset_closures(a, "betweenness", 200), eff0)
    saved_e = eff[(eff["run"] == "betweenness_static") & (eff["n_removed"] == 200)]["efficiency"]
    assert r200["efficiency_share"] * eff0 == pytest.approx(saved_e.iloc[0], abs=1e-12)
    # The preset follows the saved closing order.
    assert [a.set_index("airport_id").loc[i, "iata"] for i in
            app_data.preset_closures(a, "betweenness", 10)] == sim["first_10_closed"]


def test_live_nothing_closed_is_intact(live):
    a, U, s, *_ = live
    intact = s["simulation"]["intact"]
    r = app_data.what_if(U, [], intact["efficiency"])
    assert r["lcc_fraction"] == intact["lcc_fraction"]
    assert r["efficiency_share"] == pytest.approx(1.0, abs=1e-12)
    assert r["n_closed"] == 0 and r["closed_ids"] == []
    assert len(r["main_ids"]) + r["cut_off"] == U.number_of_nodes()


def test_live_rejects_unknown_airport_and_ignores_duplicates(live):
    a, U, s, *_ = live
    eff0 = s["simulation"]["intact"]["efficiency"]
    with pytest.raises(Exception):
        app_data.what_if(U, [-1], eff0)
    anc = int(a.loc[a["iata"] == "ANC", "airport_id"].iloc[0])
    assert app_data.what_if(U, [anc, anc], eff0)["n_closed"] == 1


def test_random_comparison_matches_saved_runs(live):
    *_, lcc, _ = live
    rc = app_data.random_comparison(lcc, 202)
    at = lcc[(lcc["strategy"] == "random") & (lcc["n_removed"] == 202)]["lcc_fraction"]
    assert rc["runs"] == 20 and rc["mean"] == pytest.approx(at.mean())
    assert rc["min"] == at.min() and rc["max"] == at.max()
    assert app_data.random_comparison(lcc, 10_000) is None


def test_preset_rejects_unknown_metric():
    with pytest.raises(ValueError):
        app_data.preset_closures(pd.DataFrame(), "closeness", 5)
