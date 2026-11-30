"""
COMPONENT : Custom PageRank — full-network run
PURPOSE   : Run the from-scratch PageRank on the full directed airport graph,
            validate it against networkx.pagerank on the same graph, record
            convergence, save scores, and draw the convergence chart.
INPUTS    : data/processed/*.csv (via src.build_graph.load_clean_tables)
OUTPUTS   : artifacts/pagerank_scores.csv   (one row per airport, committed)
            artifacts/pagerank_summary.json (convergence + validation)
            figures/pagerank_convergence.png
DEPENDS ON: src.build_graph, src.pagerank, networkx, pandas, matplotlib
WHY       : CLAUDE.md 4.4 requires validation on the full network (not only
            toy graphs) and a record of iterations and final residual.

Usage:
    python -m src.run_pagerank
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # file output only; no display needed
import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd

from src.build_graph import build_graph, load_clean_tables
from src.config import (
    ARTIFACTS_DIR,
    FIGURES_DIR,
    MANIFEST_PATH,
    PAGERANK_DAMPING,
    PAGERANK_MAX_ITER,
    PAGERANK_TOL,
    PAGERANK_VALIDATION_ATOL,
    PAGERANK_VALIDATION_TOP_K,
)
from src.pagerank import PageRankResult, pagerank

logger = logging.getLogger(__name__)

SCORES_PATH = ARTIFACTS_DIR / "pagerank_scores.csv"
SUMMARY_PATH = ARTIFACTS_DIR / "pagerank_summary.json"
FIGURE_PATH = FIGURES_DIR / "pagerank_convergence.png"

# Chart colors: reference palette from the dataviz skill (light mode).
SURFACE = "#fcfcfb"
TEXT_PRIMARY = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
GRID = "#e4e3df"
SERIES_1 = "#2a78d6"


def scores_table(G: nx.DiGraph, result: PageRankResult) -> pd.DataFrame:
    """One row per airport: rank (1 = highest), id, labels, score.

    Ties (equal scores) are broken by airport_id so ranks are reproducible.
    """
    df = pd.DataFrame(
        {
            "airport_id": list(result.scores),
            "pagerank": list(result.scores.values()),
        }
    )
    for attr in ("iata", "name", "city", "country"):
        df[attr] = [G.nodes[n][attr] for n in df["airport_id"]]
    df = df.sort_values(["pagerank", "airport_id"], ascending=[False, True])
    df.insert(0, "rank", range(1, len(df) + 1))
    return df.reset_index(drop=True)


def plot_convergence(result: PageRankResult, n_nodes: int, path: Path) -> Path:
    """Save a log-scale chart of the L1 change per round, with the threshold."""
    threshold = n_nodes * result.tol
    rounds = range(1, len(result.residual_history) + 1)

    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)

    ax.plot(rounds, result.residual_history, color=SERIES_1, linewidth=2,
            marker="o", markersize=4, zorder=3)
    ax.axhline(threshold, color=TEXT_SECONDARY, linewidth=1.2, linestyle="--", zorder=2)
    # Threshold label sits at the left end of the line, away from the curve.
    ax.annotate(
        f"stopping threshold  N × tol = {threshold:.2e}",
        xy=(0.01, threshold), xycoords=("axes fraction", "data"),
        xytext=(0, 5), textcoords="offset points",
        ha="left", va="bottom", fontsize=9, color=TEXT_SECONDARY,
    )
    ax.annotate(
        f"converged in {result.iterations} rounds",
        xy=(result.iterations, result.residual),
        xytext=(-6, -8), textcoords="offset points",
        ha="right", va="top", fontsize=9, color=TEXT_PRIMARY,
    )

    ax.set_yscale("log")
    # Extra room below the last point so its label clears the x-axis.
    ax.set_ylim(bottom=min(result.residual_history[-1], threshold) / 4)
    ax.set_xlabel("Power-iteration round", color=TEXT_PRIMARY)
    ax.set_ylabel("L1 change in scores (log scale)", color=TEXT_PRIMARY)
    ax.set_title(
        f"PageRank convergence on the airport network "
        f"({n_nodes:,} airports, damping {result.damping})",
        color=TEXT_PRIMARY, fontsize=11, loc="left",
    )
    ax.grid(True, which="major", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_SECONDARY)

    fig.text(0.01, 0.01, "Data: OpenFlights historical snapshot (not the current network).",
             fontsize=8, color=TEXT_SECONDARY)
    fig.tight_layout(rect=(0, 0.03, 1, 1))

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)
    return path


def validate_against_networkx(G: nx.DiGraph, result: PageRankResult) -> dict:
    """Compare custom scores with networkx.pagerank run with the same settings."""
    theirs = nx.pagerank(G, alpha=result.damping, tol=result.tol, max_iter=PAGERANK_MAX_ITER)
    ours = result.scores
    max_diff = max(abs(ours[n] - theirs[n]) for n in G)

    def top(scores):
        return [n for n, _ in sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))]

    k = PAGERANK_VALIDATION_TOP_K
    return {
        "max_abs_diff_vs_networkx": max_diff,
        "tolerance": PAGERANK_VALIDATION_ATOL,
        "passed": max_diff < PAGERANK_VALIDATION_ATOL,
        f"top_{k}_same_order": top(ours)[:k] == top(theirs)[:k],
    }


def main() -> dict:
    """Run, validate, save, and plot. Raises if validation fails."""
    routes, airports = load_clean_tables()
    G = build_graph(routes, airports)

    start = time.perf_counter()
    result = pagerank(G, damping=PAGERANK_DAMPING, tol=PAGERANK_TOL, max_iter=PAGERANK_MAX_ITER)
    runtime_s = time.perf_counter() - start

    validation = validate_against_networkx(G, result)
    if not validation["passed"]:
        raise AssertionError(f"Custom PageRank does not match networkx: {validation}")

    table = scores_table(G, result)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(SCORES_PATH, index=False)
    plot_convergence(result, G.number_of_nodes(), FIGURE_PATH)

    summary = {
        "nodes": G.number_of_nodes(),
        "edges": G.number_of_edges(),
        "dangling_nodes": sum(1 for n in G if G.out_degree(n) == 0),
        "damping": result.damping,
        "tol": result.tol,
        "max_iter": PAGERANK_MAX_ITER,
        "stopping_threshold": G.number_of_nodes() * result.tol,
        "iterations": result.iterations,
        "final_residual": result.residual,
        "residual_history": result.residual_history,
        "score_sum": float(table["pagerank"].sum()),
        "validation": validation,
        # Machine-dependent: measured on the developer's laptop, not a
        # property of the algorithm.
        "runtime_seconds_custom": round(runtime_s, 4),
    }
    if MANIFEST_PATH.exists():
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        summary["input_sha256"] = {k: v["sha256"] for k, v in manifest["files"].items()}
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    logger.info("iterations: %d, final residual: %.3e (threshold %.3e)",
                result.iterations, result.residual, summary["stopping_threshold"])
    logger.info("validation: %s", validation)
    logger.info("runtime (custom PageRank): %.4f s", runtime_s)
    logger.info("top 10 by PageRank:\n%s",
                table.head(10)[["rank", "iata", "name", "country", "pagerank"]].to_string(index=False))
    logger.info("wrote %s, %s, %s", SCORES_PATH.name, SUMMARY_PATH.name, FIGURE_PATH.name)
    return summary


if __name__ == "__main__":
    from src.logging_setup import configure_logging

    configure_logging()
    main()
