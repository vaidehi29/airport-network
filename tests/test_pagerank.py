"""
COMPONENT : Tests — custom PageRank
PURPOSE   : Check the from-scratch PageRank against known answers and against
            networkx.pagerank on toy graphs.
INPUTS    : Small hand-written and seeded random directed graphs
OUTPUTS   : pytest results
DEPENDS ON: src.pagerank, networkx
WHY       : CLAUDE.md section 5, tests 3 and 4: match NetworkX within a stated
            tolerance, scores sum to 1, and edge cases (dangling nodes,
            disconnected graph, single node) are handled.
"""

import networkx as nx
import pytest

from src.config import PAGERANK_VALIDATION_ATOL as NX_ATOL
from src.pagerank import PageRankNotConverged, pagerank

# NX_ATOL is the stated tolerance for agreement with networkx. Both
# implementations run the same algorithm with the same stopping rule, so
# differences should be at floating-point rounding level, far below it.


def _assert_matches_networkx(G):
    ours = pagerank(G).scores
    theirs = nx.pagerank(G, alpha=0.85, tol=1e-6, max_iter=100)
    assert set(ours) == set(theirs)
    max_diff = max(abs(ours[n] - theirs[n]) for n in G)
    assert max_diff < NX_ATOL, f"max |ours - networkx| = {max_diff:.3e}"
    return ours


# --- known answers ---------------------------------------------------------

def test_two_node_round_trip_is_half_each():
    G = nx.DiGraph([("A", "B"), ("B", "A")])
    s = pagerank(G).scores
    assert s["A"] == pytest.approx(0.5, abs=1e-12)
    assert s["B"] == pytest.approx(0.5, abs=1e-12)


def test_directed_cycle_is_uniform():
    G = nx.cycle_graph(4, create_using=nx.DiGraph)
    s = pagerank(G).scores
    for n in G:
        assert s[n] == pytest.approx(0.25, abs=1e-12)


def test_hub_scores_highest():
    # Four spokes all fly to and from the hub.
    G = nx.DiGraph()
    for spoke in "BCDE":
        G.add_edge("HUB", spoke)
        G.add_edge(spoke, "HUB")
    s = pagerank(G).scores
    assert s["HUB"] > max(s[x] for x in "BCDE")
    assert len({round(s[x], 12) for x in "BCDE"}) == 1   # symmetric spokes tie


def test_five_airport_worked_example():
    # The example explained to the project owner on Day 5.
    G = nx.DiGraph([("A", "B"), ("B", "A"), ("A", "C"), ("C", "A"),
                    ("A", "D"), ("D", "A"), ("B", "C"), ("D", "E")])
    r = pagerank(G)
    expected = {"A": 0.3637, "B": 0.1525, "C": 0.2172, "D": 0.1525, "E": 0.1142}
    for n, v in expected.items():
        assert r.scores[n] == pytest.approx(v, abs=5e-5)
    assert r.iterations == 22
    _assert_matches_networkx(G)


# --- properties ------------------------------------------------------------

def test_scores_sum_to_one_and_are_positive():
    G = nx.gnp_random_graph(50, 0.08, seed=1, directed=True)
    s = pagerank(G).scores
    assert sum(s.values()) == pytest.approx(1.0, abs=1e-12)
    assert min(s.values()) > 0


def test_convergence_details_recorded():
    G = nx.gnp_random_graph(30, 0.1, seed=2, directed=True)
    r = pagerank(G)
    assert r.iterations == len(r.residual_history)
    assert r.residual == r.residual_history[-1]
    assert r.residual < G.number_of_nodes() * r.tol


# --- edge cases (CLAUDE.md test 4) -----------------------------------------

def test_dangling_node_handled():
    # C has no outbound routes.
    G = nx.DiGraph([("A", "B"), ("B", "A"), ("A", "C"), ("B", "C")])
    s = _assert_matches_networkx(G)
    assert sum(s.values()) == pytest.approx(1.0, abs=1e-12)


def test_all_nodes_dangling():
    # No edges at all: every node is dangling, so scores are uniform.
    G = nx.DiGraph()
    G.add_nodes_from(range(4))
    s = pagerank(G).scores
    for n in G:
        assert s[n] == pytest.approx(0.25, abs=1e-12)


def test_disconnected_graph():
    G = nx.DiGraph([(1, 2), (2, 1), (3, 4), (4, 5), (5, 3)])
    s = _assert_matches_networkx(G)
    assert sum(s.values()) == pytest.approx(1.0, abs=1e-12)


def test_single_node():
    G = nx.DiGraph()
    G.add_node("ONLY")
    r = pagerank(G)
    assert r.scores == {"ONLY": pytest.approx(1.0)}


def test_empty_graph():
    assert pagerank(nx.DiGraph()).scores == {}


# --- validation against networkx on random graphs --------------------------

@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("n,p", [(20, 0.1), (100, 0.03), (300, 0.01)])
def test_matches_networkx_on_random_graphs(n, p, seed):
    # Sparse random graphs: several have dangling and disconnected nodes.
    G = nx.gnp_random_graph(n, p, seed=seed, directed=True)
    _assert_matches_networkx(G)


@pytest.mark.parametrize("damping", [0.5, 0.7, 0.95])
def test_matches_networkx_with_other_damping(damping):
    G = nx.gnp_random_graph(60, 0.05, seed=7, directed=True)
    ours = pagerank(G, damping=damping, max_iter=1000).scores
    theirs = nx.pagerank(G, alpha=damping, max_iter=1000)
    assert max(abs(ours[n] - theirs[n]) for n in G) < NX_ATOL


# --- failure cases ---------------------------------------------------------

def test_not_converging_raises():
    G = nx.gnp_random_graph(50, 0.1, seed=3, directed=True)
    with pytest.raises(PageRankNotConverged):
        pagerank(G, max_iter=2)


def test_invalid_damping_rejected():
    with pytest.raises(ValueError):
        pagerank(nx.DiGraph([(1, 2)]), damping=1.0)


def test_undirected_graph_rejected():
    with pytest.raises(TypeError):
        pagerank(nx.Graph([(1, 2)]))
