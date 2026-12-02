"""
COMPONENT : Streamlit app — data export
PURPOSE   : Write the two compact files the app needs to rebuild the network
            without the (uncommitted) processed data: one row per airport
            with coordinates and every score, and the undirected route list.
INPUTS    : artifacts/centrality_scores.csv (python -m src.centrality);
            data/processed/*.csv (via src.build_graph)
OUTPUTS   : artifacts/app_airports.csv, artifacts/app_routes.csv
DEPENDS ON: pandas, src.build_graph, src.centrality, src.config
WHY       : data/processed/ is regenerated locally and not committed, so a
            deployed app could not build the graph. Committing these small
            files keeps the app's startup instant and offline, and makes it
            show exactly the data the results were computed on
            (agreed with the project owner on Day 15).

Usage:
    python -m src.export_app_data
"""

from __future__ import annotations

import logging

import pandas as pd

from src.build_graph import build_graph, load_clean_tables, to_undirected
from src.centrality import SCORES_PATH as CENTRALITY_SCORES_PATH
from src.config import ARTIFACTS_DIR

logger = logging.getLogger(__name__)

APP_AIRPORTS_PATH = ARTIFACTS_DIR / "app_airports.csv"
APP_ROUTES_PATH = ARTIFACTS_DIR / "app_routes.csv"

AIRPORT_COLUMNS = ["airport_id", "iata", "name", "city", "country", "latitude", "longitude",
                   "degree", "degree_rank", "betweenness", "betweenness_rank",
                   "pagerank", "pagerank_rank"]


def airports_table(U, scores: pd.DataFrame) -> pd.DataFrame:
    """Scores joined with coordinates from the graph; one row per airport in U."""
    coords = pd.DataFrame(
        [(n, d["latitude"], d["longitude"]) for n, d in U.nodes(data=True)],
        columns=["airport_id", "latitude", "longitude"],
    )
    table = scores.merge(coords, on="airport_id", how="inner", validate="one_to_one")
    if len(table) != U.number_of_nodes() or len(table) != len(scores):
        raise ValueError("centrality scores and graph contain different airports")
    return table[AIRPORT_COLUMNS].sort_values("airport_id").reset_index(drop=True)


def routes_table(U) -> pd.DataFrame:
    """Undirected route list (lower id first) with the reciprocal flag."""
    rows = [(min(a, b), max(a, b), bool(r)) for a, b, r in U.edges(data="reciprocal")]
    return (pd.DataFrame(rows, columns=["airport_a", "airport_b", "reciprocal"])
            .sort_values(["airport_a", "airport_b"]).reset_index(drop=True))


def main() -> dict:
    if not CENTRALITY_SCORES_PATH.exists():
        raise FileNotFoundError(f"{CENTRALITY_SCORES_PATH} not found; run `python -m src.centrality` first")
    U = to_undirected(build_graph(*load_clean_tables()))
    scores = pd.read_csv(CENTRALITY_SCORES_PATH, keep_default_na=False, na_values=[""])
    airports = airports_table(U, scores)
    routes = routes_table(U)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    airports.to_csv(APP_AIRPORTS_PATH, index=False)
    routes.to_csv(APP_ROUTES_PATH, index=False)
    info = {"airports": len(airports), "routes": len(routes),
            "airports_kb": round(APP_AIRPORTS_PATH.stat().st_size / 1024),
            "routes_kb": round(APP_ROUTES_PATH.stat().st_size / 1024)}
    logger.info("app data: %s", info)
    return info


if __name__ == "__main__":
    from src.logging_setup import configure_logging

    configure_logging()
    main()
