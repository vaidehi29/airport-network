"""
COMPONENT : Visualization — importance map
PURPOSE   : Draw every airport at its real location, sized by importance, so
            the gap between busy hubs (degree) and bridges (betweenness) can
            be seen on a map.
INPUTS    : artifacts/centrality_scores.csv, artifacts/centrality_summary.json
            (written by `python -m src.centrality`);
            data/processed/airports_clean.csv (coordinates)
OUTPUTS   : figures/importance_map.png  (static: degree and betweenness panels)
            figures/importance_map.html (interactive: dropdown for all three
                                         measures, hover with ranks)
DEPENDS ON: pandas, numpy, matplotlib, plotly, src.centrality, src.config
WHY       : Day 8's finding (only 10 of the top 20 by degree are also top 20
            by betweenness; bridges such as Anchorage) is easier to grasp on a
            map than in a table. The map also feeds the README and the app.

Decisions (agreed with the project owner on Day 9):
  1. No new dependencies. The PNG is Matplotlib on a plain longitude/latitude
     grid (no coastlines: cartopy is not in the stack; the airports themselves
     trace the continents). The interactive map uses Plotly's built-in world
     map ("natural earth" projection). Saving Plotly as PNG would need
     kaleido, which is not installed.
  2. Marker AREA is proportional to the score (plus a small floor so every
     airport is visible). The eye reads area, and scores are very skewed
     (median degree 3, max 248), so radius-proportional sizing would
     exaggerate the hubs.
  3. Airports with zero score (1,516 have zero betweenness) are shown as
     small grey dots, not hidden, so the network's shape stays visible.
  4. Bridges = top-N by betweenness but not top-N by degree (Day 8's list,
     read from centrality_summary.json). They get a second colour AND a dark
     outline AND a text label, never colour alone.
  5. No route lines: 18,965 lines would bury the dots.
  6. Equirectangular projection on the PNG stretches areas near the poles
     (e.g. Alaska, northern Canada, Siberia look larger than they are); the
     caption says so. Marker sizes are not affected, only the background.

Usage:
    python -m src.plot_map
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # file output only; no display needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from matplotlib.lines import Line2D

from src.centrality import SCORES_PATH as CENTRALITY_SCORES_PATH
from src.centrality import SUMMARY_PATH as CENTRALITY_SUMMARY_PATH
from src.clean_data import AIRPORTS_CLEAN_PATH
from src.config import CENTRALITY_TOP_N, FIGURES_DIR

logger = logging.getLogger(__name__)

PNG_PATH = FIGURES_DIR / "importance_map.png"
HTML_PATH = FIGURES_DIR / "importance_map.html"

# Number of top airports labelled per panel (bridges are always labelled).
LABEL_TOP = 8
# Marker area range in points^2 (Matplotlib) for the PNG.
AREA_MIN_PT2, AREA_MAX_PT2 = 1.5, 900.0
# Marker diameter range in pixels for the Plotly map.
DIAM_MIN_PX, DIAM_MAX_PX = 2.0, 34.0

# Colours: reference palette from the dataviz skill (light mode), categorical
# slots 1 (blue) and 2 (orange), which are documented as colour-blind-safe as
# a pair. Orange is below 3:1 contrast on white, so bridges are always
# direct-labelled and outlined (relief rule).
SURFACE = "#fcfcfb"
TEXT_PRIMARY = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
GRID = "#e4e3df"
ZERO_GREY = "#b4b2ac"
SERIES_1 = "#257de0"   # airports
SERIES_2 = "#f47230"   # bridges

LABELS = ["iata", "name", "city", "country"]

METRIC_TITLES = {
    "degree": "Degree: number of airports with a direct route",
    "betweenness": "Betweenness: share of shortest trips passing through the airport",
    "pagerank": "PageRank: connected to other important airports",
}
def caption(betweenness_method: str = "exact", k: int | None = None) -> str:
    """Chart caption; discloses sampled betweenness (CLAUDE.md 4.3, 4.6)."""
    btw = ("Exact betweenness" if betweenness_method == "exact"
           else f"APPROXIMATE betweenness (sampled from {k} source airports)")
    return ("Data: OpenFlights historical snapshot (not the current network). "
            f"{btw} on the undirected, unweighted network (path length = flight legs). "
            "Marker area is proportional to the score. Plain longitude/latitude grid: "
            "regions near the poles look stretched.")


# --- Data ------------------------------------------------------------------

def load_map_table(
    scores_path: Path = CENTRALITY_SCORES_PATH,
    summary_path: Path = CENTRALITY_SUMMARY_PATH,
    airports_path: Path = AIRPORTS_CLEAN_PATH,
) -> tuple[pd.DataFrame, list[int]]:
    """Return (one row per airport with scores, ranks, and coordinates, bridge ids)."""
    for p in (scores_path, summary_path, airports_path):
        if not p.exists():
            raise FileNotFoundError(f"{p} not found; run `python -m src.pipeline` first")
    scores = pd.read_csv(scores_path, keep_default_na=False, na_values=[""])
    airports = pd.read_csv(airports_path, keep_default_na=False, na_values=[""])
    table = add_coordinates(scores, airports)
    # Airports without an IATA code (or city) are read as NaN, which is truthy
    # and would print as "nan" in labels and hover text: use empty strings.
    table[LABELS] = table[LABELS].fillna("")

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    n = summary["top_n"]
    bridges = [r["airport_id"] for r in summary[f"top_{n}_betweenness_not_top_{n}_degree"]]
    return table, bridges


def add_coordinates(scores: pd.DataFrame, airports: pd.DataFrame) -> pd.DataFrame:
    """Join latitude/longitude onto the scores; fail if any airport lacks them."""
    coords = airports[["airport_id", "latitude", "longitude"]]
    table = scores.merge(coords, on="airport_id", how="left", validate="one_to_one")
    missing = table[["latitude", "longitude"]].isna().any(axis=1).sum()
    if missing:
        raise ValueError(f"{missing} airports have no coordinates")
    return table


def marker_sizes(scores: pd.Series, size_min: float, size_max: float) -> np.ndarray:
    """Linear in the score: 0 -> size_min, max score -> size_max.

    Used as marker AREA (Matplotlib `s`, Plotly sizemode="area"), so area
    grows in proportion to the score. Negative scores are not expected.
    """
    values = scores.to_numpy(dtype=float)
    if (values < 0).any():
        raise ValueError("scores must be non-negative")
    top = values.max()
    if top == 0:
        return np.full(len(values), size_min)
    return size_min + (size_max - size_min) * values / top


def labelled_ids(table: pd.DataFrame, metric: str, bridges: list[int], top: int) -> list[int]:
    """Airports to label on a panel: the top `top` by `metric`, then the bridges."""
    ids = list(table.nsmallest(top, f"{metric}_rank")["airport_id"])
    return ids + [b for b in bridges if b not in ids]


# --- Static PNG (Matplotlib) -------------------------------------------------

# Label offsets (points) tried in order until a label overlaps nothing.
_OFFSETS = [(6, 6, "left", "bottom"), (6, -6, "left", "top"),
            (-6, 6, "right", "bottom"), (-6, -6, "right", "top"),
            (12, 0, "left", "center"), (-12, 0, "right", "center"),
            (0, 12, "center", "bottom"), (0, -12, "center", "top"),
            (22, 18, "left", "bottom"), (-22, 18, "right", "bottom"),
            (22, -18, "left", "top"), (-22, -18, "right", "top"),
            (34, 4, "left", "center"), (-34, 4, "right", "center")]


def _place_labels(ax, fig, rows: pd.DataFrame, bridges: set[int]) -> None:
    """Greedy label placement: first offset whose text box overlaps no other."""
    renderer = fig.canvas.get_renderer()
    placed = []
    for row in rows.itertuples(index=False):
        is_bridge = row.airport_id in bridges
        for i, (dx, dy, ha, va) in enumerate(_OFFSETS):
            far = abs(dx) > 12 or abs(dy) > 12
            ann = ax.annotate(
                row.iata or str(row.airport_id), xy=(row.longitude, row.latitude),
                xytext=(dx, dy), textcoords="offset points", ha=ha, va=va,
                fontsize=7.5, fontweight="bold" if is_bridge else "normal",
                color=TEXT_PRIMARY, zorder=6,
                bbox=dict(boxstyle="round,pad=0.12", fc=SURFACE, ec="none", alpha=0.8),
                arrowprops=dict(arrowstyle="-", color=TEXT_SECONDARY, lw=0.5) if far else None,
            )
            box = ann.get_window_extent(renderer).expanded(1.05, 1.1)
            if not any(box.overlaps(b) for b in placed) or i == len(_OFFSETS) - 1:
                placed.append(box)
                break
            ann.remove()


def _draw_panel(ax, fig, table: pd.DataFrame, metric: str, bridges: list[int],
                size_keys: list[float], key_fmt: str) -> None:
    sizes = marker_sizes(table[metric], AREA_MIN_PT2, AREA_MAX_PT2)
    t = table.assign(_size=sizes)
    is_bridge = t["airport_id"].isin(bridges)
    zero = t[metric] == 0

    ax.set_facecolor(SURFACE)
    # Every airport as a faint grey point: the network's shape.
    ax.scatter(t["longitude"], t["latitude"], s=AREA_MIN_PT2, c=ZERO_GREY,
               linewidths=0, zorder=1)
    # Scored airports, biggest first so smaller ones stay visible on top.
    main = t[~zero & ~is_bridge].sort_values("_size", ascending=False)
    ax.scatter(main["longitude"], main["latitude"], s=main["_size"], c=SERIES_1,
               alpha=0.45, edgecolors=SURFACE, linewidths=0.4, zorder=2)
    br = t[is_bridge].sort_values("_size", ascending=False)
    ax.scatter(br["longitude"], br["latitude"], s=br["_size"], c=SERIES_2,
               alpha=0.85, edgecolors=TEXT_PRIMARY, linewidths=1.0, zorder=4)

    ids = labelled_ids(t, metric, bridges, LABEL_TOP)
    rows = t.set_index("airport_id").loc[ids].reset_index()
    _place_labels(ax, fig, rows, set(bridges))

    ax.set_xlim(-180, 180)
    ax.set_ylim(-60, 80)        # no airports with routes near the poles
    ax.set_aspect("equal")
    ax.set_xticks(range(-180, 181, 60))
    ax.set_yticks(range(-60, 81, 30))
    ax.xaxis.set_major_formatter(lambda v, _: f"{abs(v):.0f}°{'E' if v > 0 else 'W' if v < 0 else ''}")
    ax.yaxis.set_major_formatter(lambda v, _: f"{abs(v):.0f}°{'N' if v > 0 else 'S' if v < 0 else ''}")
    ax.set_xlabel("Longitude", color=TEXT_SECONDARY, fontsize=8)
    ax.set_ylabel("Latitude", color=TEXT_SECONDARY, fontsize=8)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_color(GRID)
    ax.tick_params(colors=TEXT_SECONDARY, labelsize=7.5)
    ax.set_title(METRIC_TITLES[metric], color=TEXT_PRIMARY, fontsize=10.5, loc="left")

    # Size key: reference circles with the same scaling as the data.
    top = t[metric].max()
    handles = [
        Line2D([], [], linestyle="none", marker="o", markerfacecolor=SERIES_1, alpha=0.45,
               markeredgecolor=SURFACE,
               markersize=np.sqrt(AREA_MIN_PT2 + (AREA_MAX_PT2 - AREA_MIN_PT2) * k / top),
               label=key_fmt.format(k))
        for k in size_keys
    ]
    leg = ax.legend(handles=handles, title="Marker size", loc="lower left", fontsize=7.5,
                    title_fontsize=7.5, frameon=True, labelspacing=1.6, borderpad=1.0,
                    handletextpad=1.4)
    leg.get_frame().set_facecolor(SURFACE)
    leg.get_frame().set_edgecolor(GRID)
    ax.add_artist(leg)


def plot_static(table: pd.DataFrame, bridges: list[int], path: Path, top_n: int,
                caption_text: str | None = None) -> Path:
    """Two stacked panels (degree, betweenness) sharing the bridge highlight."""
    fig, axes = plt.subplots(2, 1, figsize=(11, 9.9), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    _draw_panel(axes[0], fig, table, "degree", bridges, [10, 100, 250], "{:.0f} airports")
    _draw_panel(axes[1], fig, table, "betweenness", bridges, [0.005, 0.02, 0.06], "{:.1%} of trips")

    fig.suptitle("Busy hubs vs. bridges in the global airline network",
                 x=0.01, ha="left", color=TEXT_PRIMARY, fontsize=13, fontweight="bold")
    legend = [
        Line2D([], [], linestyle="none", marker="o", markersize=8, markerfacecolor=SERIES_1,
               alpha=0.6, markeredgecolor=SURFACE, label="Airport (size = score)"),
        Line2D([], [], linestyle="none", marker="o", markersize=8, markerfacecolor=SERIES_2,
               markeredgecolor=TEXT_PRIMARY, markeredgewidth=1.0,
               label=f"Bridge: top {top_n} by betweenness, not top {top_n} by degree (bold label)"),
        Line2D([], [], linestyle="none", marker="o", markersize=3, markerfacecolor=ZERO_GREY,
               markeredgecolor="none", label="Zero score (betweenness only)"),
    ]
    fig.legend(handles=legend, loc="upper left", bbox_to_anchor=(0.01, 0.962), ncol=3,
               fontsize=8, frameon=False, labelcolor=TEXT_PRIMARY)
    fig.text(0.01, 0.008, caption_text or caption(), fontsize=7, color=TEXT_SECONDARY, wrap=True)
    fig.tight_layout(rect=(0, 0.025, 1, 0.935), h_pad=1.5)

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)
    return path


# --- Interactive HTML (Plotly) ----------------------------------------------

def _hover_text(t: pd.DataFrame) -> list[str]:
    return [
        f"<b>{r.iata or '—'}</b> {r.name}<br>{r.city}, {r.country}<br>"
        f"Degree: {r.degree} (rank {r.degree_rank})<br>"
        f"Betweenness: {r.betweenness:.4f} (rank {r.betweenness_rank})<br>"
        f"PageRank: {r.pagerank:.5f} (rank {r.pagerank_rank})"
        for r in t.itertuples(index=False)
    ]


def build_interactive(table: pd.DataFrame, bridges: list[int], top_n: int,
                      caption_text: str | None = None,
                      initial_metric: str = "degree") -> go.Figure:
    """Scatter-geo map with a dropdown switching the sizing measure.

    initial_metric sets which measure sizes the dots when the map opens
    (the app passes the page's selected measure).
    """
    metrics = ["degree", "betweenness", "pagerank"]
    if initial_metric not in metrics:
        raise ValueError(f"initial_metric must be one of {metrics}")
    t = table.assign(_hover=_hover_text(table), _bridge=table["airport_id"].isin(bridges))
    # sizemode="area" with sizeref=1: marker diameter in px = sqrt(size), so
    # size values from DIAM_MIN_PX**2 to DIAM_MAX_PX**2 give 2-34 px dots
    # whose area grows linearly with the score.

    # Two data traces (other airports, bridges), each storing its points and
    # hover text ONCE. The menu only swaps marker sizes and colours, which
    # keeps the file small. Largest hubs (by degree) are drawn first.
    t = t.sort_values(["degree", "airport_id"], ascending=[False, True])
    parts = [t[~t["_bridge"]], t[t["_bridge"]]]
    blue = "rgba(37,125,224,0.5)"      # SERIES_1 at 50% opacity
    grey = "rgba(180,178,172,0.8)"     # ZERO_GREY

    def style(metric: str) -> tuple[list, list]:
        size = pd.Series(marker_sizes(t[metric], DIAM_MIN_PX ** 2, DIAM_MAX_PX ** 2),
                         index=t.index).round(1)
        sizes = [size[p.index].tolist() for p in parts]
        colours = [np.where(parts[0][metric] == 0, grey, blue).tolist(), SERIES_2]
        return sizes, colours

    sizes, colours = style(initial_metric)
    fig = go.Figure()
    fig.add_trace(go.Scattergeo(
        lon=parts[0]["longitude"].round(4), lat=parts[0]["latitude"].round(4),
        hovertext=parts[0]["_hover"], hoverinfo="text", mode="markers",
        marker=dict(size=sizes[0], sizemode="area", sizeref=1.0, color=colours[0],
                    line=dict(width=0.5, color=SURFACE)),
        name="Airport (size = score)",
    ))
    fig.add_trace(go.Scattergeo(
        lon=parts[1]["longitude"].round(4), lat=parts[1]["latitude"].round(4),
        hovertext=parts[1]["_hover"], hoverinfo="text",
        # Bridges carry a visible IATA label (identity not by colour alone).
        text=parts[1]["iata"], mode="markers+text", textposition="top right",
        textfont=dict(size=10, color=TEXT_PRIMARY),
        marker=dict(size=sizes[1], sizemode="area", sizeref=1.0, color=colours[1],
                    opacity=0.9, line=dict(width=1.2, color=TEXT_PRIMARY)),
        name=f"Bridge: top {top_n} betweenness, not top {top_n} degree",
    ))
    # Legend-only entry for the grey zero-score dots (betweenness).
    fig.add_trace(go.Scattergeo(lon=[None], lat=[None], mode="markers",
                                marker=dict(size=6, color=grey),
                                name="Zero score (betweenness only)", hoverinfo="skip"))

    buttons = []
    for metric in metrics:
        sizes, colours = style(metric)
        buttons.append(dict(
            label=metric.capitalize(), method="update",
            args=[{"marker.size": sizes, "marker.color": colours}, {"title.text": _plotly_title(metric)}, [0, 1]],
        ))

    fig.update_layout(
        title=dict(text=_plotly_title(initial_metric), x=0.01, font=dict(size=15, color=TEXT_PRIMARY)),
        updatemenus=[dict(buttons=buttons, active=metrics.index(initial_metric),
                          direction="down", x=0.01, xanchor="left",
                          y=1.0, yanchor="bottom", showactive=True,
                          bgcolor=SURFACE, bordercolor=GRID)],
        geo=dict(projection_type="natural earth", showland=True, landcolor="#f1f0ec",
                 showcountries=True, countrycolor=GRID, showocean=True, oceancolor=SURFACE,
                 coastlinecolor="#cfcdc7", bgcolor=SURFACE, lataxis_range=[-60, 85]),
        legend=dict(orientation="h", x=0.01, y=-0.02, yanchor="top", font=dict(size=11)),
        paper_bgcolor=SURFACE, margin=dict(l=10, r=10, t=90, b=70),
        annotations=[dict(text=(caption_text or caption()).replace("Plain longitude/latitude grid: regions near "
                                               "the poles look stretched.", "Hover for details."),
                          x=0.01, y=-0.14, xref="paper", yref="paper", showarrow=False,
                          xanchor="left", font=dict(size=10, color=TEXT_SECONDARY))],
        height=720,
    )
    return fig


def _plotly_title(metric: str) -> str:
    return f"Airports sized by {metric}<br><sup>{METRIC_TITLES[metric]} (use the menu to switch)</sup>"


def plot_interactive(table: pd.DataFrame, bridges: list[int], path: Path, top_n: int,
                     caption_text: str | None = None) -> Path:
    """Write the interactive map; plotly.js loads from the CDN to keep the file small."""
    fig = build_interactive(table, bridges, top_n, caption_text)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Fixed div_id so the file is identical on every run.
    fig.write_html(path, include_plotlyjs="cdn", full_html=True, div_id="importance-map")
    return path


def main() -> dict:
    """Load Day 8's scores, draw both maps, and report what was drawn."""
    table, bridges = load_map_table()
    top_n = CENTRALITY_TOP_N
    cen = json.loads(CENTRALITY_SUMMARY_PATH.read_text(encoding="utf-8"))
    text = caption(cen["betweenness_method"], cen.get("betweenness_k"))
    plot_static(table, bridges, PNG_PATH, top_n, text)
    plot_interactive(table, bridges, HTML_PATH, top_n, text)
    info = {
        "airports_plotted": len(table),
        "bridges_highlighted": len(bridges),
        "zero_betweenness": int((table["betweenness"] == 0).sum()),
        "png_kb": round(PNG_PATH.stat().st_size / 1024),
        "html_kb": round(HTML_PATH.stat().st_size / 1024),
    }
    logger.info("map: %s", info)
    logger.info("wrote %s, %s", PNG_PATH.name, HTML_PATH.name)
    return info


if __name__ == "__main__":
    from src.logging_setup import configure_logging

    configure_logging()
    main()
