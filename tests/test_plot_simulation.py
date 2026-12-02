"""
COMPONENT : Tests — collapse curves and disconnection map
PURPOSE   : Check the band, median-run rule, closing-order replay, and that
            both figures are written; check the replay against the saved
            Day 11 results when they exist.
INPUTS    : Toy runs from src.simulate; artifacts/simulation_*.{csv,json}
OUTPUTS   : pytest results
DEPENDS ON: src.plot_simulation, src.run_simulation, src.simulate
WHY       : The map must show exactly the network state Day 11 measured;
            a replay that disagreed with the saved LCC would mean the map
            and the curves describe different things.
"""

import networkx as nx
import numpy as np
import pandas as pd
import pytest

from src.plot_simulation import (
    caption,
    check_inputs_match,
    closing_order,
    load_runs,
    median_seed,
    plot_curves,
    plot_disconnection_map,
    random_band,
    replay,
    stranded_stats,
)
from src.run_simulation import EFFICIENCY_PATH, LCC_PATH, SUMMARY_PATH, summarize, to_frames
from src.simulate import simulate


def _toy():
    U = nx.barabasi_albert_graph(80, 2, seed=3)
    rng = np.random.default_rng(0)
    for n in U:
        U.nodes[n].update(iata=f"A{n}", country="X" if n % 2 else "Y",
                          latitude=float(rng.uniform(-50, 70)),
                          longitude=float(rng.uniform(-170, 170)))
    G = U.to_directed()
    runs = [simulate(G, U, s, 30, 5, mode=m)
            for s, m in [("degree", "static"), ("betweenness", "static"),
                         ("pagerank", "static"), ("degree", "adaptive")]]
    runs += [simulate(G, U, "random", 30, 5, seed=s) for s in (1, 2, 3, 4, 5)]
    lcc, eff = to_frames(runs)
    summary = {"nodes": 80, "max_removals": 30, "lcc_threshold": 0.5,
               "random_seeds": [1, 2, 3, 4, 5], "efficiency_method": "exact",
               "intact": {"lcc_fraction": 1.0,
                          "efficiency": float(eff.loc[eff["n_removed"] == 0, "efficiency"].iloc[0])},
               **summarize(runs, U, 0.5, {"5%": 5})}   # 5 = a measured checkpoint
    return U, lcc, eff, summary


def test_random_band_known_values():
    df = pd.DataFrame({
        "run": ["r1", "r2", "r3", "r1", "r2", "r3", "d"],
        "strategy": ["random"] * 6 + ["degree"],
        "n_removed": [0, 0, 0, 1, 1, 1, 1],
        "lcc_fraction": [1.0, 1.0, 1.0, 0.9, 0.6, 0.75, 0.1],
    })
    band = random_band(df, "lcc_fraction")
    assert band["n_removed"].tolist() == [0, 1]
    row = band.iloc[1]
    assert (row["mean"], row["min"], row["max"]) == (pytest.approx(0.75), 0.6, 0.9)


def test_median_seed_rule():
    df = pd.DataFrame({
        "strategy": "random", "n_removed": 10,
        "seed": [1, 2, 3, 4],
        "lcc_fraction": [0.9, 0.7, 0.6, 0.8],
    })
    # Median of four values = 0.75; 0.7 (seed 2) and 0.8 (seed 4) tie -> lower seed.
    assert median_seed(df, 10) == 2
    assert median_seed(df.iloc[:3], 10) == 2       # median 0.7 exactly


def test_replay_star():
    U = nx.star_graph(4)
    U.add_edge(10, 11)                              # a separate pair
    parts = replay(U, [0])
    assert parts["closed"] == {0}
    assert parts["main"] == {10, 11}               # largest remaining group
    assert parts["cut_off"] == {1, 2, 3, 4}


def test_stranded_stats_known_values():
    # Star 0 with leaves 1..4; leaf 4 also links to 5. Separate big group 10..14.
    U = nx.Graph([(0, 1), (0, 2), (0, 3), (0, 4), (4, 5),
                  (10, 11), (11, 12), (12, 13), (13, 14)])
    parts = replay(U, [0])
    assert parts["main"] == {10, 11, 12, 13, 14}
    # Cut off: {1}, {2}, {3} (no routes left) and {4, 5} (still one route).
    assert stranded_stats(U, parts) == {"groups": 4, "largest_group": 2, "no_routes_left": 3}


def test_replay_matches_simulated_lcc_on_toy():
    U, lcc, _, _ = _toy()
    for run in ("betweenness_static", "random_seed3"):
        order = closing_order(lcc, run, 20)
        saved = lcc[(lcc["run"] == run) & (lcc["n_removed"] == 20)]["lcc_fraction"].iloc[0]
        assert len(replay(U, order)["main"]) / 80 == pytest.approx(saved)


def test_figures_written(tmp_path):
    U, lcc, eff, summary = _toy()
    curves = plot_curves(lcc, eff, summary, tmp_path / "c.png")
    assert curves.stat().st_size > 10_000
    if summary["targeted"]["betweenness_static"]["closures_to_lcc_below_threshold"] is not None:
        info = plot_disconnection_map(U, lcc, summary, tmp_path / "m.png")
        assert info["random_seed"] in summary["random_seeds"]
        assert sum(info["betweenness"].values()) == 80   # every airport in one state


@pytest.mark.skipif(not (LCC_PATH.exists() and EFFICIENCY_PATH.exists() and SUMMARY_PATH.exists()),
                    reason="run `python -m src.run_simulation` first")
def test_replay_matches_saved_day11_results():
    from src.build_graph import build_graph, load_clean_tables, to_undirected

    lcc, _, summary = load_runs()
    U = to_undirected(build_graph(*load_clean_tables()))
    n = summary["targeted"]["betweenness_static"]["closures_to_lcc_below_threshold"]
    seed = median_seed(lcc, n)
    for run in ("betweenness_static", f"random_seed{seed}"):
        parts = replay(U, closing_order(lcc, run, n))
        saved = lcc[(lcc["run"] == run) & (lcc["n_removed"] == n)]["lcc_fraction"].iloc[0]
        assert len(parts["main"]) / summary["nodes"] == pytest.approx(saved)
        assert len(parts["closed"]) + len(parts["main"]) + len(parts["cut_off"]) == summary["nodes"]


def test_replay_rejects_airports_not_in_graph():
    with pytest.raises(ValueError):
        replay(nx.path_graph(3), [0, 99])


def test_check_inputs_match(tmp_path):
    manifest = tmp_path / "MANIFEST.json"
    manifest.write_text('{"files": {"routes.dat": {"sha256": "abc"}}}', encoding="utf-8")
    check_inputs_match({"input_sha256": {"routes.dat": "abc"}}, manifest)   # same data: fine
    with pytest.raises(RuntimeError):
        check_inputs_match({"input_sha256": {"routes.dat": "old"}}, manifest)


def test_caption_discloses_sampling():
    assert "exact betweenness and efficiency" in caption(10, "exact", "exact")
    text = caption(10, "sampled", "exact")
    assert "exact efficiency" in text and "APPROXIMATE (sampled) betweenness" in text
