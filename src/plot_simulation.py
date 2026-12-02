"""
COMPONENT : Visualization — collapse curves and disconnection map
PURPOSE   : Turn Day 11's saved simulation runs into (1) collapse curves for
            every strategy against the random baseline and (2) a map of which
            airports are cut off after the same number of random vs.
            betweenness closures.
INPUTS    : artifacts/simulation_lcc.csv, simulation_efficiency.csv,
            simulation_summary.json (written by `python -m src.run_simulation`);
            data/processed/*.csv for the graph and coordinates
OUTPUTS   : figures/collapse_curves.png
            figures/disconnection_map.png
DEPENDS ON: pandas, numpy, networkx, matplotlib, src.run_simulation,
            src.build_graph, src.config
WHY       : Key question 3 (targeted vs. random closures) answered at a
            glance, and where on the map the damage lands.

Decisions (agreed with the project owner on Day 12):
  1. Two side-by-side panels (LCC, efficiency) sharing the x-axis; never two
     y-axes on one chart. Efficiency is shown as % of the intact network's
     value so both panels read as "% still working".
  2. Strategies differ by colour AND line style/marker; degree static and
     adaptive share a colour (same measure), solid vs. dashed. Random is a
     grey band (lowest to highest of the runs) with its mean as a line.
  3. A dashed 50% line on the LCC panel, with a marker where each strategy
     crosses it; the crossing closure count is in the legend.
  4. The map compares random vs. betweenness after the SAME number of
     closures: the point where betweenness first pushes the LCC below 50%
     (read from the summary, not chosen by eye).
  5. The random run shown is the one whose LCC at that point is closest to
     the median of all random runs (ties: lower seed), a typical run rather
     than a hand-picked one.
  6. Nothing is re-simulated: the map replays the saved closing order on the
     graph, and a test checks the replay matches the saved LCC values.

Usage:
    python -m src.plot_simulation
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # file output only; no display needed
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from src.build_graph import build_graph, load_clean_tables, to_undirected
from src.config import FIGURES_DIR, MANIFEST_PATH
from src.run_simulation import EFFICIENCY_PATH, LCC_PATH, SUMMARY_PATH

logger = logging.getLogger(__name__)

CURVES_PATH = FIGURES_DIR / "collapse_curves.png"
MAP_PATH = FIGURES_DIR / "disconnection_map.png"

# Colours: reference palette from the dataviz skill (light mode), categorical
# slots 1-3, documented as colour-blind-safe even all-pairs. Orange and aqua
# are below 3:1 contrast on white, so every series is also told apart by line
# style/marker and named in the legend (relief rule).
SURFACE = "#fcfcfb"
TEXT_PRIMARY = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
GRID = "#e4e3df"
BASELINE_GREY = "#8d8b85"
BAND_GREY = "#dcdad5"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"

# run label -> (legend name, colour, line style, marker)
STYLES = {
    "degree_static": ("Degree", BLUE, "-", None),
    "degree_adaptive": ("Degree, re-ranked after each closure", BLUE, "--", None),
    "betweenness_static": ("Betweenness", ORANGE, "-", "o"),
    "pagerank_static": ("PageRank", AQUA, "-", "s"),
}
def caption(n_nodes: int, betweenness_method: str, efficiency_method: str) -> str:
    """Chart caption; discloses any sampled measure (CLAUDE.md 4.3, 4.6)."""
    methods = (("betweenness", betweenness_method), ("efficiency", efficiency_method))
    exact = [m for m, how in methods if how == "exact"]
    approx = [m for m, how in methods if how != "exact"]
    parts = []
    if exact:
        parts.append(f"exact {' and '.join(exact)}")
    if approx:
        parts.append(f"APPROXIMATE (sampled) {' and '.join(approx)}")
    return ("Data: OpenFlights historical snapshot (not the current network). "
            f"Undirected, unweighted network of {n_nodes:,} airports; {'; '.join(parts)}. "
            "Rankings computed once on the intact network unless re-ranked.")


# --- Data -------------------------------------------------------------------

def load_runs(lcc_path: Path = LCC_PATH, eff_path: Path = EFFICIENCY_PATH,
              summary_path: Path = SUMMARY_PATH) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Read Day 11's artifacts; fail clearly if they are missing."""
    for p in (lcc_path, eff_path, summary_path):
        if not p.exists():
            raise FileNotFoundError(f"{p} not found; run `python -m src.run_simulation` first")
    lcc = pd.read_csv(lcc_path)
    eff = pd.read_csv(eff_path)
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    return lcc, eff, summary


def check_inputs_match(summary: dict, manifest_path: Path = MANIFEST_PATH) -> None:
    """Fail if the simulation was run on different raw data than the current files.

    `pipeline --skip-simulation` keeps old simulation results while rebuilding
    the graph; if the data changed, replaying the old closing order on the new
    graph would draw a map that disagrees with the curves.
    """
    if "input_sha256" not in summary or not manifest_path.exists():
        return
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    current = {k: v["sha256"] for k, v in manifest["files"].items()}
    if current != summary["input_sha256"]:
        raise RuntimeError("simulation results were computed from different raw data; "
                           "rerun `python -m src.run_simulation`")


def random_band(df: pd.DataFrame, column: str) -> pd.DataFrame:
    """Mean, lowest, and highest of `column` over the random runs, per closure count."""
    rnd = df[df["strategy"] == "random"]
    if rnd.empty:
        raise ValueError("no random runs in the table")
    band = rnd.groupby("n_removed")[column].agg(["mean", "min", "max"]).reset_index()
    counts = rnd.groupby("n_removed")["run"].nunique()
    if counts.nunique() != 1:
        raise ValueError("random runs were measured at different closure counts")
    return band


def median_seed(lcc: pd.DataFrame, n_removed: int) -> int:
    """Random seed whose LCC at `n_removed` is closest to the median (ties: lower seed)."""
    at = lcc[(lcc["strategy"] == "random") & (lcc["n_removed"] == n_removed)]
    if at.empty:
        raise ValueError(f"no random runs measured at {n_removed} closures")
    med = at["lcc_fraction"].median()
    at = at.assign(_dist=(at["lcc_fraction"] - med).abs())
    return int(at.sort_values(["_dist", "seed"]).iloc[0]["seed"])


def closing_order(lcc: pd.DataFrame, run: str, n_removed: int) -> list[int]:
    """First `n_removed` airports closed in a saved run."""
    steps = lcc[(lcc["run"] == run) & (lcc["n_removed"].between(1, n_removed))]
    order = steps.sort_values("n_removed")["removed_id"].astype(int).tolist()
    if len(order) != n_removed:
        raise ValueError(f"run {run} has only {len(order)} closures saved")
    return order


def replay(U: nx.Graph, closed: list[int]) -> dict[str, set]:
    """Split airports into closed / main group (largest component) / cut off."""
    unknown = set(closed) - set(U)
    if unknown:
        raise ValueError(f"{len(unknown)} closed airports are not in the graph; "
                         "the saved run does not match this network")
    H = U.copy()
    H.remove_nodes_from(closed)
    comps = sorted(nx.connected_components(H), key=lambda c: (-len(c), min(c)))
    main = comps[0] if comps else set()
    return {"closed": set(closed), "main": set(main), "cut_off": set(H.nodes()) - set(main),
            "cut_off_groups": comps[1:]}


# --- Collapse curves ------------------------------------------------------------

def _crossing(df: pd.DataFrame, threshold: float) -> tuple[int, float] | None:
    below = df[df["lcc_fraction"] < threshold]
    if below.empty:
        return None
    row = below.sort_values("n_removed").iloc[0]
    return int(row["n_removed"]), float(row["lcc_fraction"])


def plot_curves(lcc: pd.DataFrame, eff: pd.DataFrame, summary: dict, path: Path) -> Path:
    """Two panels: LCC (% of airports) and efficiency (% of intact) vs. closures."""
    threshold = summary["lcc_threshold"]
    intact_eff = summary["intact"]["efficiency"]
    n_max = summary["max_removals"]
    n_rand = len(summary["random_seeds"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5.4), dpi=150, sharex=True)
    fig.patch.set_facecolor(SURFACE)

    panels = [
        (ax1, lcc, "lcc_fraction", 1.0, "Largest connected group (% of all airports)",
         "Airports that can still reach each other"),
        (ax2, eff, "efficiency", intact_eff, "Global efficiency (% of intact network)",
         "How easy trips are (1 / flights needed, averaged over pairs)"),
    ]
    for ax, df, col, scale, ylabel, title in panels:
        band = random_band(df, col)
        ax.fill_between(band["n_removed"], 100 * band["min"] / scale, 100 * band["max"] / scale,
                        color=BAND_GREY, linewidth=0, zorder=1)
        ax.plot(band["n_removed"], 100 * band["mean"] / scale, color=BASELINE_GREY,
                linewidth=2, zorder=2)
        for run, (name, colour, ls, marker) in STYLES.items():
            g = df[df["run"] == run].sort_values("n_removed")
            if g.empty:
                continue
            ax.plot(g["n_removed"], 100 * g[col] / scale, color=colour, linestyle=ls,
                    linewidth=2, marker=marker, markersize=5, markevery=0.1,
                    markeredgecolor=SURFACE, zorder=3)

        ax.set_facecolor(SURFACE)
        ax.set_xlim(0, n_max)
        ax.set_ylim(0, 102)
        ax.set_xlabel(f"Airports closed (out of {summary['nodes']:,})", color=TEXT_PRIMARY)
        ax.set_ylabel(ylabel, color=TEXT_PRIMARY)
        ax.set_title(title, color=TEXT_PRIMARY, fontsize=10.5, loc="left")
        ax.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)
        ax.tick_params(colors=TEXT_SECONDARY)

    # 50% threshold and where each strategy crosses it.
    ax1.axhline(100 * threshold, color=TEXT_SECONDARY, linewidth=1, linestyle=(0, (4, 3)), zorder=2)
    ax1.annotate(f"{threshold:.0%} of airports", xy=(n_max, 100 * threshold),
                 xytext=(-4, 4), textcoords="offset points", ha="right", va="bottom",
                 fontsize=8.5, color=TEXT_SECONDARY)
    crossings = {}
    for run, (name, colour, _, _) in STYLES.items():
        c = _crossing(lcc[lcc["run"] == run], threshold)
        if c:
            crossings[run] = c[0]
            ax1.plot(c[0], 100 * c[1], marker="o", markersize=7, color=colour,
                     markeredgecolor=TEXT_PRIMARY, markeredgewidth=0.8, zorder=5)

    handles = []
    for run, (name, colour, ls, marker) in STYLES.items():
        x = crossings.get(run)
        label = f"{name} (below {threshold:.0%} after {x})" if x is not None else name
        handles.append(Line2D([], [], color=colour, linestyle=ls, linewidth=2, marker=marker,
                              markersize=5, markeredgecolor=SURFACE, label=label))
    rnd_never = summary["random"]["runs_never_below_threshold"]
    handles.append(Line2D([], [], color=BASELINE_GREY, linewidth=2,
                          label=f"Random closures, mean of {n_rand} runs"
                                + (f" (never below {threshold:.0%})" if rnd_never == n_rand else "")))
    handles.append(Patch(facecolor=BAND_GREY, label="Random closures, lowest to highest run"))
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.01, 0.935), ncol=3,
               fontsize=8.5, frameon=False, labelcolor=TEXT_PRIMARY)

    fig.suptitle("Targeted closures break the airline network far faster than random ones",
                 x=0.01, ha="left", color=TEXT_PRIMARY, fontsize=13, fontweight="bold")
    fig.text(0.01, 0.012, caption(summary["nodes"], summary.get("betweenness_method", "exact"),
                                  summary["efficiency_method"]) +
             f"\nIntact efficiency = {intact_eff:.4f}. Marker on the dashed line = first closure "
             f"with under {threshold:.0%} of airports connected.", fontsize=7.5, color=TEXT_SECONDARY)
    fig.tight_layout(rect=(0, 0.05, 1, 0.87))

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)
    return path


# --- Disconnection map ------------------------------------------------------------

def _map_panel(ax, U: nx.Graph, parts: dict, title: str) -> None:
    def coords(nodes):
        nodes = sorted(nodes)
        return ([U.nodes[n]["longitude"] for n in nodes], [U.nodes[n]["latitude"] for n in nodes])

    ax.set_facecolor(SURFACE)
    x, y = coords(parts["main"])
    ax.scatter(x, y, s=4, c=BLUE, alpha=0.55, linewidths=0, zorder=2)
    x, y = coords(parts["cut_off"])
    ax.scatter(x, y, s=16, c=ORANGE, edgecolors=TEXT_PRIMARY, linewidths=0.4, zorder=3)
    x, y = coords(parts["closed"])
    ax.scatter(x, y, s=14, marker="x", c=TEXT_PRIMARY, linewidths=0.9, zorder=4)

    # No labels on stranded groups: the cut-off airports are spread over
    # hundreds of small groups (Day 12: 881 groups, the largest 39 airports),
    # so naming a few would misrepresent the damage. Counts go in the title.

    ax.set_xlim(-180, 180)
    ax.set_ylim(-60, 80)
    ax.set_aspect("equal")
    ax.set_xticks(range(-180, 181, 60))
    ax.set_yticks(range(-60, 81, 30))
    ax.xaxis.set_major_formatter(lambda v, _: f"{abs(v):.0f}°{'E' if v > 0 else 'W' if v < 0 else ''}")
    ax.yaxis.set_major_formatter(lambda v, _: f"{abs(v):.0f}°{'N' if v > 0 else 'S' if v < 0 else ''}")
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_color(GRID)
    ax.tick_params(colors=TEXT_SECONDARY, labelsize=7.5)
    ax.set_title(title, color=TEXT_PRIMARY, fontsize=10.5, loc="left")


def stranded_stats(U: nx.Graph, parts: dict) -> dict:
    """How the cut-off airports are split: number of groups, largest group,
    and how many have no routes left at all (every neighbour closed)."""
    open_graph = U.subgraph(set(U) - parts["closed"])
    groups = parts["cut_off_groups"]
    return {"groups": len(groups),
            "largest_group": max((len(g) for g in groups), default=0),
            "no_routes_left": sum(1 for n in parts["cut_off"] if open_graph.degree(n) == 0)}


def _panel_title(name: str, U: nx.Graph, parts: dict, n_total: int) -> str:
    main = len(parts["main"])
    st = stranded_stats(U, parts)
    return (f"{name}\nLargest group {main:,} airports ({main / n_total:.1%}); "
            f"{len(parts['cut_off']):,} cut off in {st['groups']:,} separate groups "
            f"(largest {st['largest_group']}); {st['no_routes_left']:,} have no routes left")


def plot_disconnection_map(U: nx.Graph, lcc: pd.DataFrame, summary: dict, path: Path) -> dict:
    """Random (median run) vs. betweenness after the same number of closures."""
    n = summary["targeted"]["betweenness_static"]["closures_to_lcc_below_threshold"]
    if n is None:
        raise ValueError("betweenness never pushed the LCC below the threshold")
    if U.number_of_nodes() != summary["nodes"]:
        raise ValueError(f"graph has {U.number_of_nodes()} airports but the simulation "
                         f"ran on {summary['nodes']}; rerun `python -m src.run_simulation`")
    seed = median_seed(lcc, n)
    n_total = summary["nodes"]
    random_parts = replay(U, closing_order(lcc, f"random_seed{seed}", n))
    btw_parts = replay(U, closing_order(lcc, "betweenness_static", n))

    fig, axes = plt.subplots(2, 1, figsize=(11, 11), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    _map_panel(axes[0], U, random_parts,
               _panel_title(f"Random closures (seed {seed}, the median of "
                            f"{len(summary['random_seeds'])} runs)", U, random_parts, n_total))
    _map_panel(axes[1], U, btw_parts,
               _panel_title("Highest-betweenness airports closed first", U, btw_parts, n_total))

    intact = summary["intact"]["lcc_fraction"]
    fig.suptitle(f"After closing {n} airports: random vs. targeted",
                 x=0.01, ha="left", color=TEXT_PRIMARY, fontsize=13, fontweight="bold")
    legend = [
        Line2D([], [], linestyle="none", marker="o", markersize=5, markerfacecolor=BLUE,
               markeredgecolor="none", alpha=0.7, label="Still in the largest connected group"),
        Line2D([], [], linestyle="none", marker="o", markersize=6, markerfacecolor=ORANGE,
               markeredgecolor=TEXT_PRIMARY, markeredgewidth=0.5,
               label="Cut off (open, but cannot reach the largest group)"),
        Line2D([], [], linestyle="none", marker="x", markersize=6, color=TEXT_PRIMARY,
               label="Closed"),
    ]
    fig.legend(handles=legend, loc="upper left", bbox_to_anchor=(0.01, 0.962), ncol=3,
               fontsize=8.5, frameon=False, labelcolor=TEXT_PRIMARY)
    fig.text(0.01, 0.008,
             f"{n} = closures at which the betweenness strategy first left under "
             f"{summary['lcc_threshold']:.0%} of airports connected. Before any closure the "
             f"largest group holds {intact:.1%} of {n_total:,} airports. "
             "Data: OpenFlights historical snapshot. Plain longitude/latitude grid.",
             fontsize=7.5, color=TEXT_SECONDARY, wrap=True)
    fig.tight_layout(rect=(0, 0.04, 1, 0.95), h_pad=3.0)

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)
    return {"n_closed": n, "random_seed": seed,
            "random": {k: len(v) for k, v in random_parts.items() if k != "cut_off_groups"},
            "betweenness": {k: len(v) for k, v in btw_parts.items() if k != "cut_off_groups"},
            "random_stranded": stranded_stats(U, random_parts),
            "betweenness_stranded": stranded_stats(U, btw_parts)}


def main() -> dict:
    """Draw both figures from the saved simulation artifacts."""
    lcc, eff, summary = load_runs()
    check_inputs_match(summary)
    # The simulation ranks betweenness with the same config as the centrality
    # step, whose summary records whether it was exact or sampled.
    cen_path = SUMMARY_PATH.parent / "centrality_summary.json"
    if "betweenness_method" not in summary and cen_path.exists():
        summary = {**summary, "betweenness_method":
                   json.loads(cen_path.read_text(encoding="utf-8"))["betweenness_method"]}
    plot_curves(lcc, eff, summary, CURVES_PATH)
    U = to_undirected(build_graph(*load_clean_tables()))
    info = plot_disconnection_map(U, lcc, summary, MAP_PATH)
    logger.info("disconnection map: %s", info)
    logger.info("wrote %s, %s", CURVES_PATH.name, MAP_PATH.name)
    return info


if __name__ == "__main__":
    from src.logging_setup import configure_logging

    configure_logging()
    main()
