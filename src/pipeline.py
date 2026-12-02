"""
COMPONENT : Pipeline
PURPOSE   : Rebuild every generated file from the raw data with one command,
            running each step in order and stopping at the first error.
INPUTS    : OpenFlights URLs (src.config); raw files if already downloaded
OUTPUTS   : Everything the individual steps write (data/processed/,
            artifacts/, figures/)
DEPENDS ON: src.download_data, src.clean_data, src.build_graph,
            src.run_pagerank, src.centrality, src.plot_map,
            src.run_simulation, src.plot_simulation, src.export_app_data
WHY       : Reproducibility: anyone can regenerate all results from raw data
            without knowing the order of the steps.

Usage:
    python -m src.pipeline           # reuse raw files if present
    python -m src.pipeline --force   # also re-download the raw files
    python -m src.pipeline --skip-simulation   # skip step 7 (~20 min)

Steps (each can also be run alone with `python -m src.<module>`):
    1. download_data  raw files + data/raw/MANIFEST.json
    2. clean_data     data/processed/*_clean.csv, artifacts/cleaning_report.json
    3. build_graph    artifacts/graph_summary.json, airports_without_routes.csv
    4. run_pagerank   artifacts/pagerank_*.{csv,json}, figures/pagerank_convergence.png
    5. centrality     artifacts/centrality_*.{csv,json}, artifacts/top20_comparison.csv
    6. plot_map       figures/importance_map.{png,html}
    7. run_simulation artifacts/simulation_*.{csv,json}
    8. plot_simulation figures/collapse_curves.png, figures/disconnection_map.png
                      (reads saved results, so it also runs with --skip-simulation)
    9. export_app_data artifacts/app_airports.csv, artifacts/app_routes.csv
"""

from __future__ import annotations

import argparse
import logging
import time

from src import (
    build_graph,
    centrality,
    clean_data,
    download_data,
    export_app_data,
    plot_map,
    plot_simulation,
    run_pagerank,
    run_simulation,
)
from src.logging_setup import configure_logging

logger = logging.getLogger(__name__)


def run(force_download: bool = False, skip_simulation: bool = False) -> None:
    """Run all steps in order. Any exception stops the pipeline."""
    steps = [
        ("download_data", lambda: download_data.main(force=force_download)),
        ("clean_data", clean_data.main),
        ("build_graph", build_graph.main),
        ("run_pagerank", run_pagerank.main),
        ("centrality", centrality.main),
        ("plot_map", plot_map.main),
    ]
    if not skip_simulation:
        steps.append(("run_simulation", run_simulation.main))
    else:
        logger.info("Skipping run_simulation; existing simulation artifacts are kept.")
    steps.append(("plot_simulation", plot_simulation.main))
    steps.append(("export_app_data", export_app_data.main))
    for i, (name, step) in enumerate(steps, start=1):
        logger.info("\n=== [%d/%d] %s ===", i, len(steps), name)
        start = time.perf_counter()
        step()
        logger.info("--- %s done in %.1f s", name, time.perf_counter() - start)
    logger.info("\nPipeline complete.")


if __name__ == "__main__":
    configure_logging()
    parser = argparse.ArgumentParser(description="Rebuild all generated files.")
    parser.add_argument("--force", action="store_true", help="re-download raw files")
    parser.add_argument("--skip-simulation", action="store_true",
                        help="skip the ~20 min closure simulation (step 7)")
    args = parser.parse_args()
    run(force_download=args.force, skip_simulation=args.skip_simulation)
