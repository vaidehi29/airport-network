"""
COMPONENT : Centrality
PURPOSE   : Rank airports by degree and betweenness (NetworkX) next to the
            custom PageRank, and measure where the three rankings agree and
            disagree.
INPUTS    : data/processed/*.csv (via src.build_graph.load_clean_tables)
OUTPUTS   : artifacts/centrality_scores.csv   (one row per airport: all three
                                               scores and ranks)
            artifacts/top20_comparison.csv    (top N per metric, side by side)
            artifacts/centrality_summary.json (method, runtime, overlaps,
                                               rank correlations, bridges)
DEPENDS ON: networkx, pandas, scipy, src.build_graph, src.pagerank, src.config
WHY       : Key question 1: do the busiest airports (most routes) match the
            most critical ones (on the most shortest paths)? The places where
            the rankings disagree are a core finding of the project.

Decisions (agreed with the project owner on Day 8):
  1. Degree and betweenness use the UNDIRECTED view (as documented in
     build_graph). PageRank uses the directed graph, as on Day 6.
  2. Degree = number of distinct airports with a direct route (either
     direction). It counts neighbours, not airlines or flights.
  3. Betweenness is EXACT by default (BETWEENNESS_K = None): ~22 s on the
     full network (Measured). Normalized by NetworkX, so values are the
     fraction of airport pairs whose shortest paths pass through the airport
     (shared equally when there are several shortest paths). Unweighted:
     path length = number of flight legs.
  4. Ranks are 1 = most important; ties are broken by airport_id so the
     output is identical on every run. Degree has many ties, so the exact
     order inside a tie carries no meaning.
  5. Disagreement is measured two ways: overlap of the top-N sets, and
     Spearman rank correlation over all airports (scipy; ties get averaged
     ranks there, unlike the display ranks).

Usage:
    python -m src.centrality
"""

from __future__ import annotations

import json
import logging
import time
from itertools import combinations

import networkx as nx
import pandas as pd
from scipy.stats import spearmanr

from src.build_graph import build_graph, load_clean_tables, to_undirected
from src.config import (
    ARTIFACTS_DIR,
    BETWEENNESS_K,
    BETWEENNESS_SEED,
    CENTRALITY_TOP_N,
    MANIFEST_PATH,
    PAGERANK_DAMPING,
    PAGERANK_MAX_ITER,
    PAGERANK_TOL,
)
from src.pagerank import pagerank

logger = logging.getLogger(__name__)

SCORES_PATH = ARTIFACTS_DIR / "centrality_scores.csv"
COMPARISON_PATH = ARTIFACTS_DIR / f"top{CENTRALITY_TOP_N}_comparison.csv"
SUMMARY_PATH = ARTIFACTS_DIR / "centrality_summary.json"

METRICS = ["degree", "betweenness", "pagerank"]
LABELS = ["iata", "name", "city", "country"]


def degree_scores(U: nx.Graph) -> dict[int, int]:
    """Number of distinct neighbouring airports in the undirected view."""
    return dict(U.degree())


def betweenness_scores(U: nx.Graph, k: int | None = None, seed: int | None = None) -> dict:
    """Normalized shortest-path betweenness on the undirected, unweighted view.

    k=None computes it exactly. An integer k samples k source airports.
    APPROX: with k set, scores are an estimate and must be labelled as such.
    """
    return nx.betweenness_centrality(U, k=k, normalized=True, seed=seed)


def add_rank(df: pd.DataFrame, metric: str) -> pd.DataFrame:
    """Add `<metric>_rank` (1 = highest score, ties broken by airport_id)."""
    order = df.sort_values([metric, "airport_id"], ascending=[False, True]).index
    df.loc[order, f"{metric}_rank"] = range(1, len(df) + 1)
    df[f"{metric}_rank"] = df[f"{metric}_rank"].astype(int)
    return df


def centrality_table(U: nx.Graph, scores: dict[str, dict]) -> pd.DataFrame:
    """One row per airport with labels, every metric's score, and its rank.

    `scores` maps metric name -> {airport_id: score}; every airport in U must
    have a score for every metric.
    """
    nodes = sorted(U.nodes())
    df = pd.DataFrame({"airport_id": nodes})
    for attr in LABELS:
        df[attr] = [U.nodes[n].get(attr) for n in nodes]
    for metric, values in scores.items():
        missing = set(nodes) - set(values)
        if missing:
            raise ValueError(f"{metric}: {len(missing)} airports have no score")
        df[metric] = [values[n] for n in nodes]
        add_rank(df, metric)
    return df.sort_values("airport_id").reset_index(drop=True)


def top_n_comparison(table: pd.DataFrame, n: int, metrics=METRICS) -> pd.DataFrame:
    """Side-by-side top-n lists: one row per position, one column group per metric."""
    out = pd.DataFrame({"position": range(1, n + 1)})
    for metric in metrics:
        top = table.nsmallest(n, f"{metric}_rank")
        out[f"{metric}_iata"] = top["iata"].to_list()
        out[f"{metric}_name"] = top["name"].to_list()
        out[f"{metric}_score"] = top[metric].to_list()
    return out


def top_set(table: pd.DataFrame, metric: str, n: int) -> set[int]:
    """Airport ids ranked 1..n by `metric`."""
    return set(table.loc[table[f"{metric}_rank"] <= n, "airport_id"])


def overlaps(table: pd.DataFrame, n: int, metrics=METRICS) -> dict[str, int]:
    """For every pair of metrics: how many airports their top-n lists share."""
    return {
        f"{a}_vs_{b}": len(top_set(table, a, n) & top_set(table, b, n))
        for a, b in combinations(metrics, 2)
    }


def rank_correlations(table: pd.DataFrame, metrics=METRICS) -> dict[str, float]:
    """Spearman correlation of every pair of metrics over all airports."""
    return {
        f"{a}_vs_{b}": float(spearmanr(table[a], table[b]).statistic)
        for a, b in combinations(metrics, 2)
    }


def mismatches(table: pd.DataFrame, in_metric: str, not_in_metric: str, n: int) -> list[dict]:
    """Airports in the top n by `in_metric` but outside the top n by `not_in_metric`.

    With in_metric="betweenness", not_in_metric="degree" these are bridges:
    on many shortest paths despite relatively few routes.
    """
    ids = top_set(table, in_metric, n) - top_set(table, not_in_metric, n)
    rows = table[table["airport_id"].isin(ids)].sort_values(f"{in_metric}_rank")
    cols = ["airport_id", "iata", "name", "country",
            f"{in_metric}_rank", f"{not_in_metric}_rank", "degree"]
    return rows[cols].to_dict(orient="records")


def main() -> dict:
    """Compute all three metrics, compare them, and write the artifacts."""
    routes, airports = load_clean_tables()
    G = build_graph(routes, airports)
    U = to_undirected(G)

    start = time.perf_counter()
    btw = betweenness_scores(U, k=BETWEENNESS_K, seed=BETWEENNESS_SEED)
    btw_runtime = time.perf_counter() - start

    # PageRank is recomputed (it takes ~0.01 s) rather than read from
    # pagerank_scores.csv, so this step can never use stale scores.
    pr = pagerank(G, damping=PAGERANK_DAMPING, tol=PAGERANK_TOL, max_iter=PAGERANK_MAX_ITER)

    table = centrality_table(
        U, {"degree": degree_scores(U), "betweenness": btw, "pagerank": pr.scores}
    )
    n = CENTRALITY_TOP_N
    comparison = top_n_comparison(table, n)

    summary = {
        "nodes": U.number_of_nodes(),
        "undirected_edges": U.number_of_edges(),
        "top_n": n,
        "graphs": {"degree": "undirected", "betweenness": "undirected", "pagerank": "directed"},
        "betweenness_method": "exact" if BETWEENNESS_K is None else "sampled",
        "betweenness_k": BETWEENNESS_K,
        "betweenness_seed": BETWEENNESS_SEED if BETWEENNESS_K is not None else None,
        "betweenness_normalized": True,
        # Machine-dependent, measured on the developer's laptop.
        "betweenness_runtime_seconds": round(btw_runtime, 1),
        "airports_with_zero_betweenness": int((table["betweenness"] == 0).sum()),
        "max_degree": int(table["degree"].max()),
        "median_degree": float(table["degree"].median()),
        f"top_{n}_overlap": overlaps(table, n),
        "spearman_all_airports": rank_correlations(table),
        f"top_{n}_betweenness_not_top_{n}_degree": mismatches(table, "betweenness", "degree", n),
        f"top_{n}_degree_not_top_{n}_betweenness": mismatches(table, "degree", "betweenness", n),
    }
    if MANIFEST_PATH.exists():
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        summary["input_sha256"] = {k: v["sha256"] for k, v in manifest["files"].items()}

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    table.sort_values("betweenness_rank").to_csv(SCORES_PATH, index=False)
    comparison.to_csv(COMPARISON_PATH, index=False)
    SUMMARY_PATH.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    logger.info("betweenness: %s, %.1f s", summary["betweenness_method"], btw_runtime)
    logger.info("top-%d overlap: %s", n, summary[f"top_{n}_overlap"])
    logger.info("Spearman (all airports): %s",
                {k: round(v, 3) for k, v in summary["spearman_all_airports"].items()})
    logger.info("top %d side by side:\n%s", n, comparison[
        ["position"] + [f"{m}_iata" for m in METRICS]].to_string(index=False))
    logger.info("bridges (top-%d betweenness, not top-%d degree):\n%s", n, n, pd.DataFrame(
        summary[f"top_{n}_betweenness_not_top_{n}_degree"]).to_string(index=False))
    logger.info("wrote %s, %s, %s", SCORES_PATH.name, COMPARISON_PATH.name, SUMMARY_PATH.name)
    return summary


if __name__ == "__main__":
    from src.logging_setup import configure_logging

    configure_logging()
    main()
