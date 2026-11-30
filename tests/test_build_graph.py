"""
COMPONENT : Tests — graph construction
PURPOSE   : Check that a tiny hand-written route table produces exactly the
            expected nodes, edges, and connectivity counts.
INPUTS    : Small in-memory DataFrames
OUTPUTS   : pytest results
DEPENDS ON: src.build_graph
WHY       : CLAUDE.md section 5, test 2: a tiny route table produces the
            expected nodes and edges.
"""

import pandas as pd
import pytest

from src.build_graph import build_graph, split_airports, summarize, to_undirected


def _airports() -> pd.DataFrame:
    # 1-2-3 form one connected group, 4-5 a second group, 6 has no routes.
    return pd.DataFrame(
        {
            "airport_id": [1, 2, 3, 4, 5, 6],
            "name": ["A", "B", "C", "D", "E", "F"],
            "city": ["ca", "cb", "cc", "cd", "ce", "cf"],
            "country": ["X"] * 6,
            "iata": ["AAA", "BBB", "NA", None, "EEE", "FFF"],
            "icao": ["KAAA", "KBBB", "KCCC", "KDDD", "KEEE", "KFFF"],
            "latitude": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "longitude": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
        }
    )


def _routes() -> pd.DataFrame:
    rows = [
        # source, dest, n_airlines_operating, codeshare_only
        (1, 2, 3, False),
        (2, 1, 2, False),   # reciprocal with 1->2
        (2, 3, 1, False),   # one-way: 3 has no outgoing route
        (4, 5, 0, True),    # codeshare-only
        (5, 4, 1, False),
    ]
    return pd.DataFrame(
        rows, columns=["source_id", "dest_id", "n_airlines_operating", "codeshare_only"]
    )


@pytest.fixture
def graphs():
    G = build_graph(_routes(), _airports())
    return G, to_undirected(G)


def test_directed_nodes_and_edges(graphs):
    G, U = graphs
    assert set(G.nodes) == {1, 2, 3, 4, 5}      # airport 6 (no routes) left out
    assert set(U.nodes) == {1, 2, 3, 4, 5}
    assert set(G.edges) == {(1, 2), (2, 1), (2, 3), (4, 5), (5, 4)}


def test_airports_without_routes_are_kept_separately():
    with_routes, without_routes = split_airports(_routes(), _airports())
    assert set(with_routes["airport_id"]) == {1, 2, 3, 4, 5}
    assert set(without_routes["airport_id"]) == {6}
    assert without_routes.iloc[0]["name"] == "F"     # full details preserved
    assert len(with_routes) + len(without_routes) == len(_airports())


def test_undirected_merges_both_directions(graphs):
    _, U = graphs
    assert {frozenset(e) for e in U.edges} == {
        frozenset({1, 2}), frozenset({2, 3}), frozenset({4, 5})
    }
    assert U.edges[1, 2]["reciprocal"] is True
    assert U.edges[2, 3]["reciprocal"] is False


def test_edge_and_node_attributes(graphs):
    G, U = graphs
    assert G.edges[1, 2]["n_airlines_operating"] == 3
    assert G.edges[4, 5]["codeshare_only"] is True
    assert G.nodes[1]["name"] == "A"
    assert G.nodes[1]["latitude"] == 1.0
    assert G.nodes[3]["iata"] == "NA"      # real code, not missing
    assert G.nodes[4]["iata"] is None      # missing becomes None
    assert U.nodes[1]["name"] == "A"       # attributes carried to undirected view


def test_summary_counts(graphs):
    G, U = graphs
    s = summarize(G, U)
    assert s["nodes"] == 5
    assert s["isolated_nodes"] == 0
    assert s["directed_edges"] == 5
    assert s["undirected_edges"] == 3
    assert s["undirected_edges_reciprocal"] == 2
    assert s["undirected_edges_one_way"] == 1
    assert s["self_loops"] == 0
    assert s["dangling_nodes_directed"] == 1          # 3 (inbound only)
    assert s["connected_components"] == 2            # {1,2,3}, {4,5}
    assert s["lcc_size"] == 3
    assert s["lcc_fraction"] == pytest.approx(3 / 5)
    assert s["second_component_size"] == 2
    assert s["largest_strongly_connected_component_size"] == 2   # {1,2} or {4,5}


def test_self_loop_rejected():
    routes = pd.DataFrame(
        [(1, 1, 1, False)],
        columns=["source_id", "dest_id", "n_airlines_operating", "codeshare_only"],
    )
    with pytest.raises(ValueError, match="self-loop"):
        build_graph(routes, _airports())


def test_unknown_endpoint_rejected():
    routes = pd.DataFrame(
        [(1, 99, 1, False)],
        columns=["source_id", "dest_id", "n_airlines_operating", "codeshare_only"],
    )
    with pytest.raises(ValueError, match="not in the airports table"):
        build_graph(routes, _airports())
