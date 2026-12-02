"""
COMPONENT : Streamlit app — data access
PURPOSE   : Load the saved results the app shows, check they belong together,
            and turn a missing file into a clear message with the command
            that regenerates it. No Streamlit code here, so it is testable.
INPUTS    : artifacts/*.csv, artifacts/*.json, figures/*.png
OUTPUTS   : pandas tables, summary dicts, the undirected airport graph
DEPENDS ON: pandas, networkx, src.config
WHY       : CLAUDE.md section 9: the app loads precomputed results only and
            must show a clear message, never a blank page or stack trace,
            when an artifact is missing.

The artifacts folder can be overridden with the AIRPORT_ARTIFACTS_DIR
environment variable (used by the tests).
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

import networkx as nx
import pandas as pd

from src.config import ARTIFACTS_DIR, FIGURES_DIR

# file name -> command that regenerates it
ARTIFACTS = {
    "app_airports.csv": "python -m src.export_app_data",
    "app_routes.csv": "python -m src.export_app_data",
    "graph_summary.json": "python -m src.build_graph",
    "pagerank_summary.json": "python -m src.run_pagerank",
    "centrality_summary.json": "python -m src.centrality",
    "simulation_summary.json": "python -m src.run_simulation",
    "simulation_lcc.csv": "python -m src.run_simulation",
    "simulation_efficiency.csv": "python -m src.run_simulation",
}
SUMMARIES = ["graph_summary.json", "pagerank_summary.json",
             "centrality_summary.json", "simulation_summary.json"]


class MissingArtifact(Exception):
    """A saved result the app needs is missing or inconsistent."""

    def __init__(self, message: str, command: str = "python -m src.pipeline"):
        super().__init__(message)
        self.command = command


def artifacts_dir() -> Path:
    return Path(os.environ.get("AIRPORT_ARTIFACTS_DIR", ARTIFACTS_DIR))


def artifact_path(name: str) -> Path:
    """Path of a required artifact; raises MissingArtifact if it does not exist."""
    path = artifacts_dir() / name
    if not path.exists():
        raise MissingArtifact(f"Missing saved result: artifacts/{name}",
                              ARTIFACTS.get(name, "python -m src.pipeline"))
    return path


def figure_path(name: str) -> Path | None:
    """Path of a saved figure, or None if it has not been generated."""
    path = FIGURES_DIR / name
    return path if path.exists() else None


def load_airports() -> pd.DataFrame:
    # keep_default_na=False: a real IATA code such as "NA" must not become NaN;
    # empty labels stay empty strings, never "nan".
    df = pd.read_csv(artifact_path("app_airports.csv"), keep_default_na=False, na_values=[""])
    for col in ("iata", "name", "city", "country"):
        df[col] = df[col].fillna("")
    return df


def load_routes() -> pd.DataFrame:
    return pd.read_csv(artifact_path("app_routes.csv"))


def load_summaries() -> dict[str, dict]:
    """All JSON summaries, keyed by short name (graph, pagerank, centrality, simulation)."""
    out = {}
    for name in SUMMARIES:
        out[name.replace("_summary.json", "")] = json.loads(
            artifact_path(name).read_text(encoding="utf-8"))
    return out


def load_simulation_curves() -> tuple[pd.DataFrame, pd.DataFrame]:
    return (pd.read_csv(artifact_path("simulation_lcc.csv")),
            pd.read_csv(artifact_path("simulation_efficiency.csv")))


def build_app_graph(airports: pd.DataFrame, routes: pd.DataFrame) -> nx.Graph:
    """Undirected airport graph with label and coordinate attributes."""
    U = nx.Graph()
    for row in airports.itertuples(index=False):
        U.add_node(int(row.airport_id), iata=row.iata, name=row.name, city=row.city,
                   country=row.country, latitude=float(row.latitude),
                   longitude=float(row.longitude))
    for a, b in zip(routes["airport_a"], routes["airport_b"]):
        U.add_edge(int(a), int(b))
    return U


def check_consistency(airports: pd.DataFrame, routes: pd.DataFrame, summaries: dict) -> None:
    """Fail clearly if the saved files come from different pipeline runs."""
    n = len(airports)
    expected = {
        "graph_summary.json": summaries["graph"]["nodes"],
        "centrality_summary.json": summaries["centrality"]["nodes"],
        "simulation_summary.json": summaries["simulation"]["nodes"],
    }
    wrong = {k: v for k, v in expected.items() if v != n}
    if wrong:
        raise MissingArtifact(f"app_airports.csv has {n} airports but {wrong}; "
                              "the saved results come from different runs")
    if len(routes) != summaries["graph"]["undirected_edges"]:
        raise MissingArtifact(f"app_routes.csv has {len(routes)} routes but graph_summary.json "
                              f"says {summaries['graph']['undirected_edges']}",
                              "python -m src.export_app_data")
    ids = set(airports["airport_id"])
    if not (set(routes["airport_a"]) | set(routes["airport_b"])) <= ids:
        raise MissingArtifact("app_routes.csv refers to airports missing from app_airports.csv",
                              "python -m src.export_app_data")


@dataclass(frozen=True)
class Headline:
    """Numbers shown on the Overview page, all read from the summaries."""
    n_airports: int
    n_routes: int
    btw_closures_to_half: int
    pagerank_closures_to_half: int
    degree_closures_to_half: int
    max_removals: int
    random_runs: int
    random_runs_never_half: int
    random_final_mean: float
    random_final_min: float
    n_5pct: int
    btw_lcc_5pct: float
    btw_eff_5pct: float           # share of intact efficiency
    random_lcc_5pct: float
    random_eff_5pct: float
    top_n: int
    overlap_degree_betweenness: int
    anc_betweenness_rank: int
    anc_degree_rank: int
    anc_degree: int


def headline_numbers(s: dict) -> Headline:
    sim, cen = s["simulation"], s["centrality"]
    t, r = sim["targeted"], sim["random"]
    eff0 = sim["intact"]["efficiency"]
    n = cen["top_n"]
    bridges = {b["iata"]: b for b in cen[f"top_{n}_betweenness_not_top_{n}_degree"]}
    anc = bridges.get("ANC", {"betweenness_rank": 0, "degree_rank": 0, "degree": 0})
    b5, r5 = t["betweenness_static"]["at"]["5%"], r["at"]["5%"]
    return Headline(
        n_airports=sim["nodes"], n_routes=sim["undirected_edges"],
        btw_closures_to_half=t["betweenness_static"]["closures_to_lcc_below_threshold"],
        pagerank_closures_to_half=t["pagerank_static"]["closures_to_lcc_below_threshold"],
        degree_closures_to_half=t["degree_static"]["closures_to_lcc_below_threshold"],
        max_removals=sim["max_removals"], random_runs=r["runs"],
        random_runs_never_half=r["runs_never_below_threshold"],
        random_final_mean=r["final"]["lcc_fraction"]["mean"],
        random_final_min=r["final"]["lcc_fraction"]["min"],
        n_5pct=b5["n_removed"],
        btw_lcc_5pct=b5["lcc_fraction"], btw_eff_5pct=b5["efficiency"] / eff0,
        random_lcc_5pct=r5["lcc_fraction"]["mean"], random_eff_5pct=r5["efficiency"]["mean"] / eff0,
        top_n=n, overlap_degree_betweenness=cen[f"top_{n}_overlap"]["degree_vs_betweenness"],
        anc_betweenness_rank=anc["betweenness_rank"], anc_degree_rank=anc["degree_rank"],
        anc_degree=anc["degree"],
    )


# --- Explore pages (Day 16) -------------------------------------------------

METRICS = {"degree": "Degree (routes)", "betweenness": "Betweenness (bridges)",
           "pagerank": "PageRank"}
STRATEGY_LABELS = {
    "betweenness_static": "Betweenness",
    "pagerank_static": "PageRank",
    "degree_static": "Degree",
    "degree_adaptive": "Degree, re-ranked after each closure",
}


def bridge_ids(summaries: dict) -> list[int]:
    """Top-N by betweenness but not top-N by degree (Day 8), in betweenness order."""
    cen = summaries["centrality"]
    n = cen["top_n"]
    return [b["airport_id"] for b in cen[f"top_{n}_betweenness_not_top_{n}_degree"]]


def rankings_table(airports: pd.DataFrame, metric: str, top: int, bridges=(),
                   country: str | None = None, search: str = "") -> pd.DataFrame:
    """Airports ordered by `metric` rank, with all three ranks side by side.

    A non-empty `search` returns every match regardless of `top`: an exact
    IATA code (any case) returns just that airport; anything else matches
    part of the name or city. Otherwise the first `top` rows.
    """
    if metric not in METRICS:
        raise ValueError(f"metric must be one of {list(METRICS)}")
    df = airports.sort_values(f"{metric}_rank")
    if country:
        df = df[df["country"] == country]
    query = search.strip().lower()
    if query:
        exact = df["iata"].str.lower() == query
        # "ANC" must find Anchorage, not every name containing "anc".
        df = df[exact] if exact.any() else df[
            df["name"].str.lower().str.contains(query, regex=False)
            | df["city"].str.lower().str.contains(query, regex=False)]
    else:
        df = df.head(top)
    out = df[["iata", "name", "city", "country", f"{metric}_rank", "degree_rank",
              "betweenness_rank", "pagerank_rank", "degree"]].copy()
    out = out.loc[:, ~out.columns.duplicated()]
    out.insert(0, "bridge", df["airport_id"].isin(set(bridges)).to_numpy())
    return out.reset_index(drop=True)


def curve_table(lcc: pd.DataFrame, eff: pd.DataFrame, airports: pd.DataFrame,
                measure: str, intact_efficiency: float) -> pd.DataFrame:
    """Long table for the interactive collapse curves.

    measure "lcc": every closure; "efficiency": checkpoints, as % of the
    intact value. Each row carries the airport closed at that step.
    """
    names = airports.set_index("airport_id")
    closed = lcc[["run", "n_removed", "removed_id"]]
    if measure == "lcc":
        df = lcc[["run", "strategy", "mode", "seed", "n_removed", "lcc_fraction"]].copy()
        df["value"] = 100 * df["lcc_fraction"]
    elif measure == "efficiency":
        df = eff[["run", "strategy", "mode", "seed", "n_removed", "efficiency"]].copy()
        df["value"] = 100 * df["efficiency"] / intact_efficiency
    else:
        raise ValueError("measure must be 'lcc' or 'efficiency'")
    df = df.merge(closed, on=["run", "n_removed"], how="left", validate="one_to_one")
    ids = df["removed_id"]
    known = ids.notna()
    df["closed_iata"] = ""
    df["closed_name"] = ""
    df.loc[known, "closed_iata"] = names.loc[ids[known].astype(int), "iata"].to_numpy()
    df.loc[known, "closed_name"] = names.loc[ids[known].astype(int), "name"].to_numpy()
    return df[["run", "strategy", "mode", "seed", "n_removed", "value",
               "removed_id", "closed_iata", "closed_name"]]


def rank_scatter_table(airports: pd.DataFrame, bridges=()) -> pd.DataFrame:
    """Degree rank vs. betweenness rank, leaving out zero-betweenness airports.

    Airports with zero betweenness share the bottom ranks (their order is
    only the airport-id tie-break), so they carry no ranking information.
    """
    df = airports[airports["betweenness"] > 0].copy()
    df["bridge"] = df["airport_id"].isin(set(bridges))
    return df[["airport_id", "iata", "name", "country", "degree", "degree_rank",
               "betweenness_rank", "bridge"]].reset_index(drop=True)


# --- "Close airports yourself" page (Day 17) ----------------------------------
# Live measures only: LCC (~2 ms) and exact efficiency (~1.2 s on the intact
# network, Day 10). Betweenness and the simulation are never run live.

def preset_closures(airports: pd.DataFrame, metric: str, n: int) -> list[int]:
    """The top `n` airports by `metric` (the simulation's static order)."""
    if metric not in METRICS:
        raise ValueError(f"metric must be one of {list(METRICS)}")
    return airports.nsmallest(n, f"{metric}_rank")["airport_id"].astype(int).tolist()


def what_if(U: nx.Graph, closed: list[int], intact_efficiency: float) -> dict:
    """Damage after closing `closed` (any order), measured on the app graph.

    Same definitions as the simulation: shares of the ORIGINAL airports;
    efficiency as a share of the intact network's value.
    """
    from src.plot_simulation import replay, stranded_stats
    from src.simulate import global_efficiency, lcc_fraction

    closed = sorted(set(int(a) for a in closed))
    parts = replay(U, closed)             # raises if an airport is not in U
    H = U.subgraph(set(U) - parts["closed"])
    n = U.number_of_nodes()
    stats = stranded_stats(U, parts)
    return {
        "n_closed": len(closed),
        "lcc_fraction": lcc_fraction(H, n),
        "efficiency_share": global_efficiency(H, n) / intact_efficiency,
        "cut_off": len(parts["cut_off"]),
        "cut_off_groups": stats["groups"],
        "largest_cut_off_group": stats["largest_group"],
        "no_routes_left": stats["no_routes_left"],
        "closed_ids": sorted(parts["closed"]),
        "main_ids": sorted(parts["main"]),
        "cut_off_ids": sorted(parts["cut_off"]),
    }


def random_comparison(lcc: pd.DataFrame, n_closed: int) -> dict | None:
    """LCC after `n_closed` random closures across the saved runs, or None
    if that many closures was not simulated (beyond SIM_MAX_REMOVALS)."""
    at = lcc[(lcc["strategy"] == "random") & (lcc["n_removed"] == n_closed)]["lcc_fraction"]
    if at.empty:
        return None
    return {"runs": int(at.size), "mean": float(at.mean()), "min": float(at.min()),
            "max": float(at.max())}
