"""
COMPONENT : Tests — disruption simulation
PURPOSE   : Check the damage measures and closing orders against known
            answers on toy graphs (CLAUDE.md section 5, tests 5-7).
INPUTS    : Toy graphs
OUTPUTS   : pytest results
DEPENDS ON: src.simulate
WHY       : Day 11's collapse curves are only as trustworthy as these
            functions; every check here compares with a hand-computed or
            NetworkX value, not with output that "looks right".
"""

import math

import networkx as nx
import numpy as np
import pytest

from src.simulate import (
    global_efficiency,
    lcc_fraction,
    order_by_score,
    random_order,
    simulate,
    static_order,
)


def _pair(U: nx.Graph) -> tuple[nx.DiGraph, nx.Graph]:
    """Directed graph with both directions of every undirected edge."""
    return U.to_directed(), U


def _bridge_graph() -> nx.Graph:
    """Hub 1 with leaves 2..5; hub 10 with leaves 11..14; bridge 1 - 9 - 10."""
    return nx.Graph([(1, 2), (1, 3), (1, 4), (1, 5), (2, 3), (4, 5),
                     (10, 11), (10, 12), (10, 13), (10, 14), (1, 9), (9, 10)])


# --- Damage measures ---------------------------------------------------------

def test_efficiency_chain_worked_example():
    U = nx.path_graph(["A", "B", "C"])
    # Ordered pairs: AB, BA, BC, CB = 1 each; AC, CA = 1/2 each -> 5 / 6.
    assert global_efficiency(U, 3) == pytest.approx(5 / 6)
    U.remove_node("B")
    # A and C can no longer reach each other; normalized by the original 3.
    assert global_efficiency(U, 3) == 0.0


@pytest.mark.parametrize("U", [
    nx.karate_club_graph(),
    nx.barabasi_albert_graph(120, 2, seed=3),
    nx.disjoint_union(nx.cycle_graph(7), nx.path_graph(5)),   # disconnected
])
def test_efficiency_matches_networkx(U):
    assert global_efficiency(U, U.number_of_nodes()) == pytest.approx(nx.global_efficiency(U))


def test_efficiency_normalized_by_original_count():
    U = nx.complete_graph(4)                    # efficiency 1 with 4 airports
    assert global_efficiency(U, 4) == pytest.approx(1.0)
    # Same 4 airports, but the network originally had 8: 12 of 56 pairs.
    assert global_efficiency(U, 8) == pytest.approx(12 / 56)


def test_efficiency_sampled_is_deterministic_and_close():
    U = nx.barabasi_albert_graph(400, 2, seed=5)
    a = global_efficiency(U, 400, sources=150, seed=1)
    assert a == global_efficiency(U, 400, sources=150, seed=1)
    assert a == pytest.approx(nx.global_efficiency(U), rel=0.05)


def test_lcc_fraction_star_and_disconnected():
    U = nx.star_graph(5)                        # 6 airports
    assert lcc_fraction(U, 6) == 1.0
    U.remove_node(0)                            # close the centre
    assert lcc_fraction(U, 6) == pytest.approx(1 / 6)
    assert lcc_fraction(nx.Graph(), 6) == 0.0


def test_measures_no_nan_or_inf_on_disconnected_and_tiny_graphs():
    graphs = [nx.empty_graph(5), nx.Graph([(0, 1)]), nx.empty_graph(1),
              nx.disjoint_union(nx.star_graph(3), nx.empty_graph(2))]
    for U in graphs:
        for value in (lcc_fraction(U, 6), global_efficiency(U, 6)):
            assert math.isfinite(value) and 0.0 <= value <= 1.0


# --- Closing orders ----------------------------------------------------------

def test_order_breaks_ties_by_id():
    assert order_by_score({5: 1.0, 2: 3.0, 9: 3.0, 1: 1.0}) == [2, 9, 1, 5]


def test_random_order_same_seed_same_order():
    nodes = range(50)
    assert random_order(nodes, 7) == random_order(nodes, 7)
    assert random_order(nodes, 7) != random_order(nodes, 8)
    assert sorted(random_order(nodes, 7)) == list(nodes)


def test_each_strategy_targets_the_right_airport_first():
    G, U = _pair(_bridge_graph())
    # Degree: hubs 1 and 10 both have 5 routes; lower id first.
    assert static_order(G, U, "degree")[:2] == [1, 10]
    # Betweenness: 10 lies on the most shortest paths (30 vs 28 for 1, 25 for 9).
    assert static_order(G, U, "betweenness")[:3] == [10, 1, 9]
    assert static_order(G, U, "pagerank")[0] in (1, 10)
    with pytest.raises(ValueError):
        static_order(G, U, "random")            # needs a seed


# --- Simulation --------------------------------------------------------------

def test_removing_star_center_disconnects_all_leaves():
    G, U = _pair(nx.star_graph(5))
    r = simulate(G, U, "degree", n_remove=1, checkpoint_every=1)
    assert r.steps["removed_id"].tolist()[1] == 0
    assert r.steps["lcc_fraction"].tolist() == [1.0, pytest.approx(1 / 6)]
    assert r.steps["components"].tolist() == [1, 5]
    assert r.efficiency["efficiency"].tolist() == [pytest.approx(1 - 20 / 30 * 0.5), 0.0]


def test_removing_nothing_leaves_metrics_unchanged():
    G, U = _pair(_bridge_graph())
    r = simulate(G, U, "betweenness", n_remove=0, checkpoint_every=5)
    assert len(r.steps) == 1 and len(r.efficiency) == 1
    assert r.steps["lcc_fraction"].iloc[0] == 1.0
    assert r.efficiency["efficiency"].iloc[0] == pytest.approx(nx.global_efficiency(U))


def test_simulation_does_not_modify_input_graphs():
    G, U = _pair(_bridge_graph())
    before = (sorted(U.edges()), sorted(G.edges()))
    simulate(G, U, "degree", n_remove=4, checkpoint_every=2)
    assert (sorted(U.edges()), sorted(G.edges())) == before


def test_same_seed_gives_same_random_results():
    G, U = _pair(nx.barabasi_albert_graph(80, 2, seed=2))
    a = simulate(G, U, "random", n_remove=30, checkpoint_every=10, seed=11)
    b = simulate(G, U, "random", n_remove=30, checkpoint_every=10, seed=11)
    c = simulate(G, U, "random", n_remove=30, checkpoint_every=10, seed=12)
    assert a.steps.equals(b.steps) and a.efficiency.equals(b.efficiency)
    assert not a.steps["removed_id"].equals(c.steps["removed_id"])


def test_checkpoints_include_start_every_k_and_end():
    G, U = _pair(nx.barabasi_albert_graph(60, 2, seed=4))
    r = simulate(G, U, "degree", n_remove=25, checkpoint_every=10)
    assert r.efficiency["n_removed"].tolist() == [0, 10, 20, 25]
    r2 = simulate(G, U, "degree", n_remove=25, checkpoint_every=10, extra_checkpoints=[3, 20, 99])
    assert r2.efficiency["n_removed"].tolist() == [0, 3, 10, 20, 25]   # 99 > n_remove ignored
    assert r.steps["n_removed"].tolist() == list(range(26))
    # Damage never reverses: both measures are non-increasing.
    assert np.all(np.diff(r.steps["lcc_fraction"]) <= 1e-12)
    assert np.all(np.diff(r.efficiency["efficiency"]) <= 1e-12)


def test_adaptive_matches_static_first_closure_then_reranks():
    # Hub 0 (degree 4) links 1, 2, 3, 10. Airport 1 (degree 3) links 0, 4, 5.
    # Airport 6 (degree 3) links 7, 8, 9 and does not touch the hub.
    U = nx.Graph([(0, 1), (0, 2), (0, 3), (0, 10), (1, 4), (1, 5), (6, 7), (6, 8), (6, 9)])
    G, U = _pair(U)
    static = simulate(G, U, "degree", n_remove=2, checkpoint_every=1)
    adaptive = simulate(G, U, "degree", n_remove=2, checkpoint_every=1, mode="adaptive")
    s, a = static.steps["removed_id"].tolist(), adaptive.steps["removed_id"].tolist()
    # Static: original ranking 0, then 1 and 6 tie at degree 3 -> lower id 1.
    assert s[1:] == [0, 1]
    # Adaptive: after 0 closes, airport 1 drops to degree 2 and 6 keeps 3.
    assert a[1:] == [0, 6]


def test_invalid_arguments_rejected():
    G, U = _pair(nx.path_graph(4))
    with pytest.raises(ValueError):
        simulate(G, U, "closeness", n_remove=1, checkpoint_every=1)
    with pytest.raises(ValueError):
        simulate(G, U, "random", n_remove=1, checkpoint_every=1, mode="adaptive", seed=1)
    with pytest.raises(ValueError):
        simulate(G, U, "degree", n_remove=10, checkpoint_every=1)


def test_sampled_adaptive_betweenness_survives_shrinking_graph(monkeypatch):
    import src.simulate as sim
    monkeypatch.setattr(sim, "BETWEENNESS_K", 8)          # more than will remain
    G, U = _pair(nx.path_graph(10))
    r = simulate(G, U, "betweenness", n_remove=6, checkpoint_every=3, mode="adaptive")
    assert len(r.steps) == 7
