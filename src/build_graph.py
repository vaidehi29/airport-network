"""
COMPONENT : Graph construction
PURPOSE   : Build the airport network from the cleaned tables: a directed
            graph (for PageRank) and an undirected view (for degree,
            betweenness, and the closure simulation), and record their size
            and connectivity.
INPUTS    : data/processed/routes_clean.csv, data/processed/airports_clean.csv
            (written by `python -m src.clean_data`)
OUTPUTS   : networkx.DiGraph / networkx.Graph objects;
            artifacts/graph_summary.json (node, edge, component counts);
            data/processed/airports_without_routes.csv (airports left out)
DEPENDS ON: networkx, pandas, src.config, src.clean_data
WHY       : Every analysis step (Days 5-12) runs on this graph, so its
            construction rules must be fixed, documented, and tested once.

Decisions (agreed with the project owner on Day 4):
  1. BOTH graphs are built from the same cleaned pairs.
     - Directed graph G: edge A->B if any airline flies A->B. Used for
       PageRank, which depends on direction.
     - Undirected view U: edge A-B if A->B OR B->A exists. Used for degree,
       betweenness, and connectivity in the simulation, where "can these
       airports still reach each other?" is easier to define and explain.
     INTERVIEW: Why undirected for connectivity? Most pairs are flown in
       both directions (see graph_summary.json: reciprocal vs one-way), so
       ignoring direction changes little, and it avoids counting an airport
       with only inbound flights as "disconnected".
  2. UNWEIGHTED for shortest paths: distance = number of flight legs.
     n_airlines_operating is stored on edges as information only.
  3. Only airports with at least one route are nodes. Airports with no
     routes are not discarded: they are written to
     data/processed/airports_without_routes.csv and counted in the summary.
     WHY: isolated nodes would make the network look disconnected before any
     closure, and would add thousands of zero-score nodes to PageRank.

Usage:
    python -m src.build_graph
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import networkx as nx
import pandas as pd

from src.clean_data import AIRPORTS_CLEAN_PATH, CLEANING_REPORT_PATH, ROUTES_CLEAN_PATH
from src.config import ARTIFACTS_DIR, PROCESSED_DIR

logger = logging.getLogger(__name__)

GRAPH_SUMMARY_PATH = ARTIFACTS_DIR / "graph_summary.json"
AIRPORTS_WITHOUT_ROUTES_PATH = PROCESSED_DIR / "airports_without_routes.csv"

# Node attributes copied from the airports table (used for labels and maps).
NODE_ATTRIBUTES = ["name", "city", "country", "iata", "icao", "latitude", "longitude"]


def _clean_value(value):
    """Convert pandas missing values to None so node attributes are plain Python."""
    return None if pd.isna(value) else value


def load_clean_tables(
    routes_path: Path = ROUTES_CLEAN_PATH,
    airports_path: Path = AIRPORTS_CLEAN_PATH,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read the cleaned CSVs written by src.clean_data.

    keep_default_na=False matters: otherwise pandas would read a real IATA
    code such as "NA" as a missing value.
    """
    for p in (routes_path, airports_path):
        if not p.exists():
            raise FileNotFoundError(f"{p} not found; run `python -m src.clean_data` first")
    routes = pd.read_csv(routes_path)
    airports = pd.read_csv(airports_path, keep_default_na=False, na_values=[""])
    return routes, airports


def split_airports(
    routes: pd.DataFrame, airports: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split airports into (with at least one route, without any route).

    Route membership is computed from `routes` itself, not from a stored
    flag, so the split always matches the edges actually added to the graph.
    """
    used = set(routes["source_id"]) | set(routes["dest_id"])
    unknown = used - set(airports["airport_id"])
    if unknown:
        # Cleaning guarantees this cannot happen; fail loudly if it does.
        raise ValueError(f"{len(unknown)} route endpoints are not in the airports table")
    has_route = airports["airport_id"].isin(used)
    return airports[has_route].copy(), airports[~has_route].copy()


def build_graph(routes: pd.DataFrame, airports: pd.DataFrame) -> nx.DiGraph:
    """Build the directed airport graph.

    Nodes: airports that appear in at least one route (airports with no
    routes are left out; get them with split_airports()).
    Edges: one per row of `routes` (already one row per directed pair).
    """
    with_routes, _ = split_airports(routes, airports)
    G = nx.DiGraph()
    for row in with_routes.itertuples(index=False):
        attrs = {col: _clean_value(getattr(row, col)) for col in NODE_ATTRIBUTES}
        G.add_node(int(row.airport_id), **attrs)

    for row in routes.itertuples(index=False):
        if row.source_id == row.dest_id:
            raise ValueError(f"self-loop at airport {row.source_id}; cleaning should remove these")
        G.add_edge(
            int(row.source_id),
            int(row.dest_id),
            n_airlines_operating=int(row.n_airlines_operating),
            codeshare_only=bool(row.codeshare_only),
        )
    return G


def to_undirected(G: nx.DiGraph) -> nx.Graph:
    """Undirected view: edge A-B if A->B or B->A exists in G.

    Each edge records `reciprocal` (True if both directions exist), so the
    effect of dropping direction can be measured. Node attributes are kept.
    """
    U = nx.Graph()
    U.add_nodes_from(G.nodes(data=True))
    for a, b in G.edges():
        U.add_edge(a, b, reciprocal=G.has_edge(b, a))
    return U


def summarize(G: nx.DiGraph, U: nx.Graph) -> dict:
    """Measure size and connectivity of both graphs."""
    components = sorted(nx.connected_components(U), key=len, reverse=True)
    lcc = components[0] if components else set()
    sccs = sorted(nx.strongly_connected_components(G), key=len, reverse=True)
    n_reciprocal = sum(1 for _, _, r in U.edges(data="reciprocal") if r)

    return {
        "nodes": G.number_of_nodes(),
        "isolated_nodes": sum(1 for n in U if U.degree(n) == 0),   # expected 0
        "directed_edges": G.number_of_edges(),
        "undirected_edges": U.number_of_edges(),
        "undirected_edges_reciprocal": n_reciprocal,
        "undirected_edges_one_way": U.number_of_edges() - n_reciprocal,
        "self_loops": nx.number_of_selfloops(G),
        # Directed graph: airports with inbound but no outbound routes
        # ("dangling" for PageRank, Day 5).
        "dangling_nodes_directed": sum(1 for n in G if G.out_degree(n) == 0),
        # Undirected connectivity (= weak connectivity of G).
        "connected_components": len(components),
        "lcc_size": len(lcc),
        "lcc_fraction": round(len(lcc) / U.number_of_nodes(), 6) if len(U) else 0.0,
        "second_component_size": len(components[1]) if len(components) > 1 else 0,
        # Directed connectivity, for information.
        "largest_strongly_connected_component_size": len(sccs[0]) if sccs else 0,
    }


def main() -> tuple[nx.DiGraph, nx.Graph, dict]:
    """Build both graphs from the cleaned tables and write the summary."""
    routes, airports = load_clean_tables()
    _, without_routes = split_airports(routes, airports)
    G = build_graph(routes, airports)
    U = to_undirected(G)
    summary = {
        "airports_total": len(airports),
        "airports_without_routes_excluded": len(without_routes),
        **summarize(G, U),
    }

    # Cross-check against Day 3's report: the graph must contain exactly the
    # pairs and airports that cleaning produced.
    if CLEANING_REPORT_PATH.exists():
        cleaning = json.loads(CLEANING_REPORT_PATH.read_text(encoding="utf-8"))
        assert summary["directed_edges"] == cleaning["directed_pairs"]
        assert summary["undirected_edges"] == cleaning["undirected_pairs"]
        assert summary["nodes"] == cleaning["airports_with_routes"]
        assert summary["airports_without_routes_excluded"] == cleaning["airports_without_routes"]
        summary["matches_cleaning_report"] = True

    # Airports left out of the graph are kept here, not thrown away.
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    without_routes.to_csv(AIRPORTS_WITHOUT_ROUTES_PATH, index=False)
    logger.info("wrote %s (%d airports)", AIRPORTS_WITHOUT_ROUTES_PATH.name, len(without_routes))

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    GRAPH_SUMMARY_PATH.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    for key, value in summary.items():
        logger.info("%s: %s", key, value)
    logger.info("wrote %s", GRAPH_SUMMARY_PATH.name)
    return G, U, summary


if __name__ == "__main__":
    from src.logging_setup import configure_logging

    configure_logging()
    main()
