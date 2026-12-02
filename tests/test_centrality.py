"""
COMPONENT : Tests — centrality
PURPOSE   : Check degree, betweenness, ranking, and comparison helpers against
            hand-computed answers on toy graphs, and the saved full-network
            artifacts when they exist.
INPUTS    : Toy graphs; artifacts/centrality_*.{csv,json}
OUTPUTS   : pytest results
DEPENDS ON: src.centrality
WHY       : The comparison table and bridge list are reported as findings, so
            the helpers that build them must give known answers.
"""

import json

import networkx as nx
import pandas as pd
import pytest

from src.centrality import (
    COMPARISON_PATH,
    SCORES_PATH,
    SUMMARY_PATH,
    betweenness_scores,
    centrality_table,
    degree_scores,
    mismatches,
    overlaps,
    rank_correlations,
    top_n_comparison,
)
from src.config import CENTRALITY_TOP_N


def _label(G):
    for n in G:
        G.nodes[n].update(iata=f"A{n}", name=f"Airport {n}", city="c", country="X")
    return G


def test_star_center_has_all_betweenness():
    U = nx.star_graph(5)                       # center 0, leaves 1..5
    b = betweenness_scores(U)
    assert b[0] == pytest.approx(1.0)          # every leaf-leaf path goes through 0
    assert all(b[leaf] == 0 for leaf in range(1, 6))
    assert degree_scores(U) == {0: 5, 1: 1, 2: 1, 3: 1, 4: 1, 5: 1}


def test_path_middle_scores_highest():
    U = nx.path_graph(5)                       # 0-1-2-3-4
    b = betweenness_scores(U, k=None)
    # Node 2 is on 4 of the 6 pairs not involving it (normalized: 4/6).
    assert b[2] == pytest.approx(4 / 6)
    assert b[1] == pytest.approx(3 / 6)
    assert b[0] == b[4] == 0


def test_sampled_betweenness_is_deterministic_with_seed():
    U = nx.barabasi_albert_graph(60, 2, seed=1)
    assert betweenness_scores(U, k=20, seed=7) == betweenness_scores(U, k=20, seed=7)


def _bridge_graph():
    """Two dense clusters joined only through airport 9 (few routes, a bridge).

    Cluster A: 1 is a hub linked to 2..5, 2-3 and 4-5 also linked.
    Cluster B: 10 is a hub linked to 11..14.
    Bridge: 1 - 9 - 10.
    """
    edges = [(1, 2), (1, 3), (1, 4), (1, 5), (2, 3), (4, 5),
             (10, 11), (10, 12), (10, 13), (10, 14),
             (1, 9), (9, 10)]
    return _label(nx.Graph(edges))


def _table(U):
    return centrality_table(U, {"degree": degree_scores(U), "betweenness": betweenness_scores(U)})


def test_table_ranks_break_ties_by_id():
    t = _table(_bridge_graph())
    assert sorted(t["degree_rank"]) == list(range(1, len(t) + 1))
    # Airports 11..14 all have degree 1: lower id gets the better rank.
    leaves = t[t["airport_id"].isin([11, 12, 13, 14])].sort_values("airport_id")
    assert leaves["degree_rank"].is_monotonic_increasing


def test_table_rejects_missing_scores():
    U = _bridge_graph()
    with pytest.raises(ValueError):
        centrality_table(U, {"degree": {1: 3}})


def test_bridge_found_by_mismatch():
    t = _table(_bridge_graph())
    # Top 3 by degree: 1 (deg 5), 10 (deg 5), then 2 (deg 2, lowest id among
    # ties). Top 3 by betweenness: 1, 10, 9. Airport 9 is the bridge.
    found = mismatches(t, "betweenness", "degree", n=3)
    assert [r["airport_id"] for r in found] == [9]
    assert found[0]["degree"] == 2


def test_overlap_and_correlation_known_values():
    t = pd.DataFrame({
        "airport_id": [1, 2, 3, 4],
        "a": [4.0, 3.0, 2.0, 1.0],
        "b": [4.0, 3.0, 2.0, 1.0],      # same order as a
        "c": [1.0, 2.0, 3.0, 4.0],      # reverse order
    })
    for m in "abc":
        t[f"{m}_rank"] = t[m].rank(ascending=False).astype(int)
    assert overlaps(t, 2, metrics=["a", "b", "c"]) == {"a_vs_b": 2, "a_vs_c": 0, "b_vs_c": 0}
    corr = rank_correlations(t, metrics=["a", "b", "c"])
    assert corr["a_vs_b"] == pytest.approx(1.0)
    assert corr["a_vs_c"] == pytest.approx(-1.0)


def test_top_n_comparison_shape():
    t = _table(_bridge_graph())
    comp = top_n_comparison(t, 3, metrics=["degree", "betweenness"])
    assert list(comp["position"]) == [1, 2, 3]
    # Hand count of shortest paths through each airport (11 airports):
    # 10: 4 leaves x 6 others + 6 leaf pairs = 30; 1: 4 x 6 + 4 cross pairs
    # (2/3 to 4/5) = 28; 9: 5 x 5 = 25. So 10 ranks above 1.
    assert list(comp["betweenness_iata"]) == ["A10", "A1", "A9"]


# --- Saved full-network artifacts (skipped until `python -m src.centrality`) ---

needs_artifacts = pytest.mark.skipif(
    not (SCORES_PATH.exists() and SUMMARY_PATH.exists() and COMPARISON_PATH.exists()),
    reason="run `python -m src.centrality` first",
)


@needs_artifacts
def test_saved_scores_complete_and_clean():
    t = pd.read_csv(SCORES_PATH, keep_default_na=False, na_values=[""])
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    assert len(t) == summary["nodes"]
    assert t["airport_id"].is_unique
    for m in ("degree", "betweenness", "pagerank"):
        assert t[m].notna().all()
        assert sorted(t[f"{m}_rank"]) == list(range(1, len(t) + 1))
    assert t["degree"].min() >= 1                         # no isolated nodes
    assert t["betweenness"].between(0, 1).all()
    assert t["pagerank"].sum() == pytest.approx(1.0)


@needs_artifacts
def test_saved_comparison_has_top_n_rows():
    comp = pd.read_csv(COMPARISON_PATH, keep_default_na=False, na_values=[""])
    assert len(comp) == CENTRALITY_TOP_N
    assert comp["betweenness_score"].is_monotonic_decreasing
