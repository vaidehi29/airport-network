"""
COMPONENT : Disruption simulation — full-network runs
PURPOSE   : Run every closure strategy on the real airport network, save the
            full damage curves, and extract the headline numbers.
INPUTS    : data/processed/*.csv (via src.build_graph.load_clean_tables)
OUTPUTS   : artifacts/simulation_lcc.csv        (LCC after every closure, every run)
            artifacts/simulation_efficiency.csv (efficiency at checkpoints, every run)
            artifacts/simulation_summary.json   (parameters, seeds, runtimes,
                                                 headline numbers)
DEPENDS ON: src.simulate, src.build_graph, src.config, pandas
WHY       : Key questions 2 and 3. Saving every curve lets Day 12's charts
            and the Week 3 app use the results without rerunning ~20 minutes
            of simulation (CLAUDE.md 4.5, section 9).

Runs (agreed with the project owner on Day 11):
  - 4 targeted runs (SIM_TARGETED_RUNS): degree, betweenness, PageRank
    (static) and degree (adaptive). Each is fully determined by its ranking,
    so it runs once.
  - SIM_RANDOM_RUNS random runs with seeds SIM_RANDOM_BASE_SEED + i.
  - Every run closes SIM_MAX_REMOVALS airports; efficiency is measured every
    SIM_CHECKPOINT_EVERY closures and exactly at the SIM_REPORT_FRACTIONS
    closure counts.

Usage:
    python -m src.run_simulation
"""

from __future__ import annotations

import json
import logging
import time

import networkx as nx
import pandas as pd

from src.build_graph import build_graph, load_clean_tables, to_undirected
from src.config import (
    ARTIFACTS_DIR,
    MANIFEST_PATH,
    SIM_CHECKPOINT_EVERY,
    SIM_EFFICIENCY_SEED,
    SIM_EFFICIENCY_SOURCES,
    SIM_LCC_THRESHOLD,
    SIM_MAX_REMOVALS,
    SIM_RANDOM_BASE_SEED,
    SIM_RANDOM_RUNS,
    SIM_REPORT_FRACTIONS,
    SIM_TARGETED_RUNS,
)
from src.simulate import SimulationResult, simulate

logger = logging.getLogger(__name__)

LCC_PATH = ARTIFACTS_DIR / "simulation_lcc.csv"
EFFICIENCY_PATH = ARTIFACTS_DIR / "simulation_efficiency.csv"
SUMMARY_PATH = ARTIFACTS_DIR / "simulation_summary.json"

FIRST_CLOSED_SHOWN = 10


def run_label(strategy: str, mode: str, seed: int | None) -> str:
    """Stable run name, e.g. 'degree_static', 'random_seed42'."""
    return f"random_seed{seed}" if strategy == "random" else f"{strategy}_{mode}"


def report_counts(n_original: int, fractions=SIM_REPORT_FRACTIONS) -> dict[str, int]:
    """Closure counts for the headline shares, e.g. {'1%': 33, ...}."""
    return {f"{f:.0%}": int(round(f * n_original)) for f in fractions}


def check_plan(counts: dict[str, int], max_removals: int, checkpoint_every: int) -> None:
    """Fail BEFORE the ~20 min run if a headline count could never be measured."""
    if max_removals < 1 or checkpoint_every < 1:
        raise ValueError("SIM_MAX_REMOVALS and SIM_CHECKPOINT_EVERY must be at least 1")
    too_big = {share: n for share, n in counts.items() if n > max_removals}
    if too_big:
        raise ValueError(f"report counts {too_big} exceed SIM_MAX_REMOVALS={max_removals}")


def to_frames(results: list[SimulationResult]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stack all runs into two long tables with run identifiers."""
    lcc, eff = [], []
    for r in results:
        ids = {"run": run_label(r.strategy, r.mode, r.seed), "strategy": r.strategy,
               "mode": r.mode, "seed": r.seed}
        lcc.append(r.steps.assign(**ids))
        eff.append(r.efficiency.assign(**ids))
    cols = ["run", "strategy", "mode", "seed"]
    lcc_df = pd.concat(lcc, ignore_index=True)
    eff_df = pd.concat(eff, ignore_index=True)
    lcc_df = lcc_df[cols + ["n_removed", "removed_id", "lcc_fraction", "components"]]
    eff_df = eff_df[cols + ["n_removed", "efficiency"]]
    for df in (lcc_df, eff_df):
        df["seed"] = df["seed"].astype("Int64")
    return lcc_df, eff_df


def closures_to_threshold(steps: pd.DataFrame, threshold: float) -> int | None:
    """First closure count at which the LCC fraction drops below `threshold`.

    None means it never dropped below within the closures simulated.
    """
    below = steps.loc[steps["lcc_fraction"] < threshold, "n_removed"]
    return int(below.min()) if len(below) else None


def value_at(df: pd.DataFrame, n_removed: int, column: str) -> float:
    """Value of `column` at exactly `n_removed` closures (must have been measured)."""
    hit = df.loc[df["n_removed"] == n_removed, column]
    if len(hit) != 1:
        raise KeyError(f"{column} was not measured at {n_removed} closures")
    return float(hit.iloc[0])


def _spread(values: list[float]) -> dict:
    s = pd.Series(values, dtype=float)
    return {"mean": float(s.mean()), "min": float(s.min()), "max": float(s.max())}


def summarize(results: list[SimulationResult], U: nx.Graph, threshold: float,
              counts: dict[str, int]) -> dict:
    """Headline numbers per targeted run and spread over the random runs."""
    targeted, random_runs = {}, [r for r in results if r.strategy == "random"]
    for r in results:
        if r.strategy == "random":
            continue
        first = r.steps["removed_id"].dropna().astype(int).tolist()[:FIRST_CLOSED_SHOWN]
        targeted[run_label(r.strategy, r.mode, r.seed)] = {
            "closures_to_lcc_below_threshold": closures_to_threshold(r.steps, threshold),
            "at": {
                share: {"n_removed": n,
                        "lcc_fraction": value_at(r.steps, n, "lcc_fraction"),
                        "efficiency": value_at(r.efficiency, n, "efficiency")}
                for share, n in counts.items()
            },
            "final": {"n_removed": int(r.steps["n_removed"].max()),
                      "lcc_fraction": float(r.steps["lcc_fraction"].iloc[-1]),
                      "efficiency": float(r.efficiency["efficiency"].iloc[-1])},
            f"first_{FIRST_CLOSED_SHOWN}_closed": [U.nodes[a].get("iata") or str(a) for a in first],
        }

    random_summary = {}
    if random_runs:
        per_seed = {r.seed: closures_to_threshold(r.steps, threshold) for r in random_runs}
        random_summary = {
            "runs": len(random_runs),
            "seeds": [r.seed for r in random_runs],
            "closures_to_lcc_below_threshold_per_seed": per_seed,
            "runs_never_below_threshold": sum(v is None for v in per_seed.values()),
            "at": {
                share: {"n_removed": n,
                        "lcc_fraction": _spread([value_at(r.steps, n, "lcc_fraction") for r in random_runs]),
                        "efficiency": _spread([value_at(r.efficiency, n, "efficiency") for r in random_runs])}
                for share, n in counts.items()
            },
            "final": {
                "lcc_fraction": _spread([float(r.steps["lcc_fraction"].iloc[-1]) for r in random_runs]),
                "efficiency": _spread([float(r.efficiency["efficiency"].iloc[-1]) for r in random_runs]),
            },
        }
    return {"targeted": targeted, "random": random_summary}


def main() -> dict:
    """Run all strategies, save curves and summary."""
    routes, airports = load_clean_tables()
    G = build_graph(routes, airports)
    U = to_undirected(G)
    n_original = U.number_of_nodes()
    counts = report_counts(n_original)
    check_plan(counts, SIM_MAX_REMOVALS, SIM_CHECKPOINT_EVERY)
    seeds = [SIM_RANDOM_BASE_SEED + i for i in range(SIM_RANDOM_RUNS)]
    plan = list(SIM_TARGETED_RUNS) + [("random", "static", s) for s in seeds]

    results, runtimes = [], {}
    start_all = time.perf_counter()
    for i, run in enumerate(plan, start=1):
        strategy, mode = run[0], run[1]
        seed = run[2] if len(run) > 2 else None
        label = run_label(strategy, mode, seed)
        start = time.perf_counter()
        r = simulate(G, U, strategy, n_remove=SIM_MAX_REMOVALS,
                     checkpoint_every=SIM_CHECKPOINT_EVERY, mode=mode, seed=seed,
                     efficiency_sources=SIM_EFFICIENCY_SOURCES,
                     efficiency_seed=SIM_EFFICIENCY_SEED,
                     extra_checkpoints=counts.values())
        runtimes[label] = round(time.perf_counter() - start, 1)
        results.append(r)
        logger.info("[%2d/%d] %-22s %6.1f s  final LCC %.1f%%, efficiency %.4f",
                    i, len(plan), label, runtimes[label],
                    100 * r.steps["lcc_fraction"].iloc[-1], r.efficiency["efficiency"].iloc[-1])
    total = time.perf_counter() - start_all

    lcc_df, eff_df = to_frames(results)
    # Save the curves before summarizing, so a summary error never loses a run.
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    lcc_df.to_csv(LCC_PATH, index=False)
    eff_df.to_csv(EFFICIENCY_PATH, index=False)
    intact = results[0]
    summary = {
        "nodes": n_original,
        "undirected_edges": U.number_of_edges(),
        "graph": "undirected view; PageRank ranking on the directed graph",
        "normalization": "LCC and efficiency divided by the original airport count",
        "max_removals": SIM_MAX_REMOVALS,
        "checkpoint_every": SIM_CHECKPOINT_EVERY,
        "efficiency_method": "exact" if SIM_EFFICIENCY_SOURCES is None else "sampled",
        "efficiency_sources": SIM_EFFICIENCY_SOURCES,
        "lcc_threshold": SIM_LCC_THRESHOLD,
        "report_counts": counts,
        "targeted_runs": [run_label(s, m, None) for s, m in SIM_TARGETED_RUNS],
        "random_seeds": seeds,
        "intact": {"lcc_fraction": float(intact.steps["lcc_fraction"].iloc[0]),
                   "efficiency": float(intact.efficiency["efficiency"].iloc[0])},
        **summarize(results, U, SIM_LCC_THRESHOLD, counts),
        # Machine-dependent, measured on the developer's laptop.
        "runtime_seconds": {"total": round(total, 1), "per_run": runtimes},
    }
    if MANIFEST_PATH.exists():
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        summary["input_sha256"] = {k: v["sha256"] for k, v in manifest["files"].items()}

    SUMMARY_PATH.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    logger.info("total runtime %.1f s (%.1f min)", total, total / 60)
    for label, t in summary["targeted"].items():
        logger.info("%-20s LCC<%.0f%% at %s closures; first closed: %s", label,
                    100 * SIM_LCC_THRESHOLD, t["closures_to_lcc_below_threshold"],
                    ", ".join(t[f"first_{FIRST_CLOSED_SHOWN}_closed"]))
    logger.info("wrote %s, %s, %s", LCC_PATH.name, EFFICIENCY_PATH.name, SUMMARY_PATH.name)
    return summary


if __name__ == "__main__":
    from src.logging_setup import configure_logging

    configure_logging()
    main()
