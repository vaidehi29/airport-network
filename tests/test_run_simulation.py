"""
COMPONENT : Tests — full-network simulation runs
PURPOSE   : Check the headline-number helpers on hand-made curves, a tiny
            end-to-end run, and the saved artifacts when they exist.
INPUTS    : Toy graphs and tables; artifacts/simulation_*.{csv,json}
OUTPUTS   : pytest results
DEPENDS ON: src.run_simulation, src.simulate
WHY       : The README's findings are read from these artifacts, so they must
            be complete (every run, every closure), reproducible (seeds
            recorded), and free of NaN/inf.
"""

import json
import math

import networkx as nx
import numpy as np
import pandas as pd
import pytest

from src.run_simulation import (
    EFFICIENCY_PATH,
    LCC_PATH,
    SUMMARY_PATH,
    check_plan,
    closures_to_threshold,
    report_counts,
    run_label,
    summarize,
    to_frames,
    value_at,
)
from src.simulate import simulate


def test_run_labels():
    assert run_label("degree", "adaptive", None) == "degree_adaptive"
    assert run_label("random", "static", 42) == "random_seed42"


def test_report_counts_for_full_network():
    assert report_counts(3264, [0.01, 0.05, 0.10]) == {"1%": 33, "5%": 163, "10%": 326}


def test_closures_to_threshold():
    steps = pd.DataFrame({"n_removed": [0, 1, 2, 3], "lcc_fraction": [1.0, 0.7, 0.5, 0.2]})
    assert closures_to_threshold(steps, 0.5) == 3       # strictly below 0.5
    assert closures_to_threshold(steps, 0.8) == 1
    assert closures_to_threshold(steps, 0.1) is None    # never below


def test_value_at_requires_measured_point():
    df = pd.DataFrame({"n_removed": [0, 10], "efficiency": [0.3, 0.2]})
    assert value_at(df, 10, "efficiency") == 0.2
    with pytest.raises(KeyError):
        value_at(df, 5, "efficiency")


def _toy_results():
    U = nx.barabasi_albert_graph(60, 2, seed=1)
    for n in U:
        U.nodes[n]["iata"] = f"A{n}"
    G = U.to_directed()
    runs = [simulate(G, U, "degree", 20, 5, extra_checkpoints=[3])]
    runs += [simulate(G, U, "random", 20, 5, seed=s, extra_checkpoints=[3]) for s in (1, 2, 3)]
    return U, runs


def test_frames_and_summary_on_toy_runs():
    U, runs = _toy_results()
    lcc, eff = to_frames(runs)
    assert set(lcc["run"]) == {"degree_static", "random_seed1", "random_seed2", "random_seed3"}
    assert len(lcc) == 4 * 21                           # 0..20 closures per run
    assert lcc["seed"].isna().sum() == 21               # only the targeted run has no seed

    s = summarize(runs, U, 0.5, {"5%": 3})
    deg = s["targeted"]["degree_static"]
    assert deg["first_10_closed"][0] == f"A{runs[0].steps['removed_id'].iloc[1]}"
    assert deg["at"]["5%"]["lcc_fraction"] == value_at(runs[0].steps, 3, "lcc_fraction")
    spread = s["random"]["at"]["5%"]["lcc_fraction"]
    vals = [value_at(r.steps, 3, "lcc_fraction") for r in runs[1:]]
    assert spread == {"mean": pytest.approx(np.mean(vals)), "min": min(vals), "max": max(vals)}
    assert s["random"]["seeds"] == [1, 2, 3]


# --- Saved full-network artifacts (skipped until `python -m src.run_simulation`) ---

needs_artifacts = pytest.mark.skipif(
    not (LCC_PATH.exists() and EFFICIENCY_PATH.exists() and SUMMARY_PATH.exists()),
    reason="run `python -m src.run_simulation` first",
)


@needs_artifacts
def test_saved_runs_complete_and_clean():
    s = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    lcc = pd.read_csv(LCC_PATH)
    eff = pd.read_csv(EFFICIENCY_PATH)
    n_runs = len(s["targeted_runs"]) + len(s["random_seeds"])
    assert lcc["run"].nunique() == eff["run"].nunique() == n_runs
    assert len(lcc) == n_runs * (s["max_removals"] + 1)
    for df, col in ((lcc, "lcc_fraction"), (eff, "efficiency")):
        assert np.isfinite(df[col]).all()
        assert df[col].between(0, 1).all()
        # Damage never reverses within a run.
        for _, g in df.sort_values("n_removed").groupby("run"):
            assert (np.diff(g[col]) <= 1e-12).all()
    # Every run measured efficiency at the headline closure counts.
    for n in s["report_counts"].values():
        assert (eff["n_removed"] == n).sum() == n_runs


@needs_artifacts
def test_saved_random_runs_seeded_and_distinct():
    s = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    lcc = pd.read_csv(LCC_PATH)
    rnd = lcc[lcc["strategy"] == "random"]
    assert sorted(rnd["seed"].unique().astype(int)) == sorted(s["random_seeds"])
    orders = rnd[rnd["n_removed"] > 0].groupby("seed")["removed_id"].apply(tuple)
    assert orders.nunique() == len(s["random_seeds"])
    # Each run closes distinct airports.
    for order in orders:
        assert len(set(order)) == len(order)


@needs_artifacts
def test_saved_summary_starts_from_intact_network():
    s = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    graph = json.loads((SUMMARY_PATH.parent / "graph_summary.json").read_text(encoding="utf-8"))
    assert s["nodes"] == graph["nodes"]
    assert s["intact"]["lcc_fraction"] == pytest.approx(graph["lcc_fraction"], abs=1e-6)
    assert math.isfinite(s["intact"]["efficiency"])


def test_check_plan_fails_before_running():
    check_plan({"1%": 33, "10%": 326}, max_removals=500, checkpoint_every=10)
    with pytest.raises(ValueError):
        check_plan({"20%": 653}, max_removals=500, checkpoint_every=10)
    with pytest.raises(ValueError):
        check_plan({"1%": 33}, max_removals=500, checkpoint_every=0)
