"""
COMPONENT : Tests — full-network PageRank run
PURPOSE   : Check the scores table and chart helpers on a toy graph, and the
            saved full-network artifacts when they exist.
INPUTS    : Toy graph; artifacts/pagerank_scores.csv, pagerank_summary.json
OUTPUTS   : pytest results
DEPENDS ON: src.run_pagerank, src.pagerank
WHY       : The saved scores feed the map (Day 9) and the app (Week 3); they
            must be complete, sum to 1, and have clean ranks.
"""

import json

import networkx as nx
import pandas as pd
import pytest

from src.config import PAGERANK_VALIDATION_TOP_K
from src.pagerank import pagerank
from src.run_pagerank import (
    SCORES_PATH,
    SUMMARY_PATH,
    plot_convergence,
    scores_table,
    validate_against_networkx,
)


def _toy_graph():
    G = nx.DiGraph([(1, 2), (2, 1), (1, 3), (3, 1), (1, 4), (4, 1), (2, 3), (4, 5)])
    for n in G:
        G.nodes[n].update(iata=f"A{n}", name=f"Airport {n}", city="c", country="X")
    return G


def test_scores_table_ranks_and_labels():
    G = _toy_graph()
    table = scores_table(G, pagerank(G))
    assert list(table["rank"]) == [1, 2, 3, 4, 5]
    assert table.loc[0, "airport_id"] == 1                 # the hub
    assert table["pagerank"].is_monotonic_decreasing
    assert table.loc[0, "iata"] == "A1"


def test_scores_table_breaks_ties_by_id():
    G = _toy_graph()
    table = scores_table(G, pagerank(G))
    # Airports 2 and 4 are symmetric (same score): lower id ranks first.
    tied = table[table["airport_id"].isin([2, 4])]
    assert tied["pagerank"].iloc[0] == pytest.approx(tied["pagerank"].iloc[1], abs=1e-15)
    assert list(tied["airport_id"]) == [2, 4]


def test_validation_passes_on_toy_graph():
    G = _toy_graph()
    v = validate_against_networkx(G, pagerank(G))
    assert v["passed"]
    assert v[f"top_{PAGERANK_VALIDATION_TOP_K}_same_order"]


def test_plot_writes_file(tmp_path):
    G = _toy_graph()
    out = plot_convergence(pagerank(G), G.number_of_nodes(), tmp_path / "conv.png")
    assert out.exists() and out.stat().st_size > 0


# --- saved full-network artifacts (skipped until generated) ----------------

needs_artifacts = pytest.mark.skipif(
    not (SCORES_PATH.exists() and SUMMARY_PATH.exists()),
    reason="Run `python -m src.run_pagerank` first.",
)


@needs_artifacts
def test_saved_scores_are_complete():
    table = pd.read_csv(SCORES_PATH, keep_default_na=False, na_values=[""])
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    assert len(table) == summary["nodes"]
    assert table["airport_id"].is_unique
    assert list(table["rank"]) == list(range(1, len(table) + 1))
    assert table["pagerank"].sum() == pytest.approx(1.0, abs=1e-9)
    assert (table["pagerank"] > 0).all()


@needs_artifacts
def test_saved_summary_shows_validation_passed():
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    assert summary["validation"]["passed"] is True
    assert summary["final_residual"] < summary["stopping_threshold"]
    assert summary["iterations"] == len(summary["residual_history"])
