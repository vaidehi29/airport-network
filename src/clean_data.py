"""
COMPONENT : Cleaning
PURPOSE   : Turn loaded OpenFlights routes into one row per directed airport
            pair, where both airports exist in the airports table, and count
            every row dropped and why.
INPUTS    : DataFrames from src.load_data (load_airports, load_routes)
OUTPUTS   : data/processed/routes_clean.csv   (one row per directed pair)
            data/processed/airports_clean.csv (all airports + route counts)
            artifacts/cleaning_report.json    (every count, committed)
DEPENDS ON: pandas, src.config, src.load_data
WHY       : The graph (Day 4) must only contain real airports and real
            direct routes. Every decision here changes the network, so each
            one is counted and reported instead of applied silently.

Decisions (agreed with the project owner on Day 3):
  1. Airport matching: by OpenFlights airport ID. If the ID is MISSING, fall
     back to the route's airport code (IATA if 3 letters, ICAO if 4), only
     when that code maps to exactly one airport. If the ID is present but not
     in the airports table, the route is dropped (not re-matched by code).
  2. Routes with stops > 0 are dropped: they are not a single flight leg.
  3. Self-loops (origin == destination) are dropped.
  4. Duplicate rows for the same directed pair are collapsed into one row.
     n_airlines_operating = number of distinct airlines that list the pair
     WITHOUT the codeshare flag. A pair listed only by codeshare rows is kept
     (the flight exists) with n_airlines_operating = 0.
  Pairs stay DIRECTED here (A->B and B->A are separate rows); whether the
  graph is directed or undirected is decided on Day 4.

Usage:
    python -m src.clean_data
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from src.config import ARTIFACTS_DIR, MANIFEST_PATH, PROCESSED_DIR
from src.load_data import load_airports, load_routes

logger = logging.getLogger(__name__)

ROUTES_CLEAN_PATH = PROCESSED_DIR / "routes_clean.csv"
AIRPORTS_CLEAN_PATH = PROCESSED_DIR / "airports_clean.csv"
CLEANING_REPORT_PATH = ARTIFACTS_DIR / "cleaning_report.json"


@dataclass
class CleanResult:
    """Output of clean(): cleaned tables plus the counts behind them."""

    routes: pd.DataFrame
    airports: pd.DataFrame
    report: dict = field(default_factory=dict)


def _unique_code_map(airports: pd.DataFrame, column: str) -> dict[str, int]:
    """Map code -> airport_id for codes that occur exactly once.

    Codes shared by several airports are left out on purpose, so an
    ambiguous code can never be matched to the wrong airport.
    """
    codes = airports[["airport_id", column]].dropna(subset=[column])
    counts = codes[column].value_counts()
    unique = codes[codes[column].isin(counts[counts == 1].index)]
    return dict(zip(unique[column], unique["airport_id"].astype(int)))


def _resolve_endpoint(
    routes: pd.DataFrame,
    id_col: str,
    code_col: str,
    valid_ids: set[int],
    iata_map: dict[str, int],
    icao_map: dict[str, int],
) -> tuple[pd.Series, pd.Series]:
    """Resolve one route endpoint (source or destination) to an airport ID.

    Returns (resolved_id, status) where status is one of:
      "id"              matched by OpenFlights ID
      "code"            ID missing, matched by a unique IATA/ICAO code
      "missing_id_no_code_match"  ID missing and code did not match
      "unknown_id"      ID present but not in the airports table
    """
    ids = routes[id_col]
    codes = routes[code_col]

    resolved = pd.Series(pd.NA, index=routes.index, dtype="Int64")
    status = pd.Series("", index=routes.index, dtype="string")

    has_id = ids.notna()
    known = has_id & ids.isin(valid_ids)
    resolved[known] = ids[known]
    status[known] = "id"
    status[has_id & ~known] = "unknown_id"

    no_id = ~has_id
    by_code = codes[no_id].map(
        lambda c: iata_map.get(c) if isinstance(c, str) and len(c) == 3
        else icao_map.get(c) if isinstance(c, str) and len(c) == 4
        else None
    )
    matched = by_code.notna()
    resolved[by_code[matched].index] = by_code[matched].astype(int)
    status[by_code[matched].index] = "code"
    status[by_code[~matched].index] = "missing_id_no_code_match"
    return resolved, status


def clean(airports: pd.DataFrame, routes: pd.DataFrame) -> CleanResult:
    """Apply the cleaning decisions in the module docstring.

    Pure function: does not read or write files. Every input route row ends
    up either in a kept pair or in exactly one drop reason, and the report's
    `accounting_ok` field checks that.
    """
    rows_in = len(routes)
    valid_ids = set(airports["airport_id"].dropna().astype(int))
    iata_map = _unique_code_map(airports, "iata")
    icao_map = _unique_code_map(airports, "icao")

    r = routes.copy()
    r["source_id"], src_status = _resolve_endpoint(
        r, "source_airport_id", "source_airport", valid_ids, iata_map, icao_map)
    r["dest_id"], dst_status = _resolve_endpoint(
        r, "dest_airport_id", "dest_airport", valid_ids, iata_map, icao_map)

    matched_by_code = {
        "source": int((src_status == "code").sum()),
        "dest": int((dst_status == "code").sum()),
    }

    # --- Step 1: drop routes with an endpoint that could not be resolved.
    # A row is counted under ONE reason only, so the drop counts add up.
    # Priority: unknown ID first, then missing-ID-without-code-match.
    unknown = (src_status == "unknown_id") | (dst_status == "unknown_id")
    no_match = ~unknown & (
        (src_status == "missing_id_no_code_match")
        | (dst_status == "missing_id_no_code_match")
    )
    dropped = {
        "unknown_airport_id": int(unknown.sum()),
        "missing_id_and_no_unique_code_match": int(no_match.sum()),
    }
    r = r[~unknown & ~no_match]

    # --- Step 2: drop routes with stops (not a single flight leg).
    with_stops = r["stops"].fillna(0) > 0
    dropped["has_stops"] = int(with_stops.sum())
    r = r[~with_stops]

    # --- Step 3: drop self-loops.
    self_loop = r["source_id"] == r["dest_id"]
    dropped["self_loop"] = int(self_loop.sum())
    r = r[~self_loop]

    rows_kept = len(r)

    # --- Step 4: collapse to one row per directed pair.
    # Airlines are identified by their code, because airline_id is missing
    # in some rows while the code is always present.
    r = r.astype({"source_id": int, "dest_id": int})
    operating = r[~r["codeshare"]]
    pairs = (
        r.groupby(["source_id", "dest_id"])
        .agg(n_route_rows=("airline", "size"),
             n_codeshare_rows=("codeshare", "sum"))
        .reset_index()
    )
    n_operating = (
        operating.groupby(["source_id", "dest_id"])["airline"]
        .nunique()
        .rename("n_airlines_operating")
        .reset_index()
    )
    pairs = pairs.merge(n_operating, on=["source_id", "dest_id"], how="left")
    pairs["n_airlines_operating"] = pairs["n_airlines_operating"].fillna(0).astype(int)
    pairs["n_codeshare_rows"] = pairs["n_codeshare_rows"].astype(int)
    pairs["codeshare_only"] = pairs["n_airlines_operating"] == 0
    pairs = pairs.sort_values(["source_id", "dest_id"]).reset_index(drop=True)

    # --- Step 5: per-airport route counts (airports are not dropped here).
    out_deg = pairs.groupby("source_id").size()
    in_deg = pairs.groupby("dest_id").size()
    ap = airports.copy()
    ap["n_pairs_out"] = ap["airport_id"].map(out_deg).fillna(0).astype(int)
    ap["n_pairs_in"] = ap["airport_id"].map(in_deg).fillna(0).astype(int)
    ap["has_routes"] = (ap["n_pairs_out"] + ap["n_pairs_in"]) > 0

    # Undirected view, for information only (the graph choice is Day 4).
    undirected = {tuple(sorted(p)) for p in zip(pairs["source_id"], pairs["dest_id"])}

    report = {
        "route_rows_in": rows_in,
        "matched_by_code_when_id_missing": matched_by_code,
        "route_rows_dropped": dropped,
        "route_rows_kept": rows_kept,
        "accounting_ok": rows_in == rows_kept + sum(dropped.values()),
        "directed_pairs": len(pairs),
        "undirected_pairs": len(undirected),
        "codeshare_only_pairs": int(pairs["codeshare_only"].sum()),
        "airports_total": len(ap),
        "airports_with_routes": int(ap["has_routes"].sum()),
        "airports_without_routes": int((~ap["has_routes"]).sum()),
    }
    if not report["accounting_ok"]:
        raise AssertionError(f"Row accounting failed: {report}")
    return CleanResult(routes=pairs, airports=ap, report=report)


def main() -> CleanResult:
    """Load raw data, clean it, write outputs and the cleaning report."""
    result = clean(load_airports(), load_routes())

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    result.routes.to_csv(ROUTES_CLEAN_PATH, index=False)
    result.airports.to_csv(AIRPORTS_CLEAN_PATH, index=False)

    # Record which exact input files produced these numbers.
    report = dict(result.report)
    if MANIFEST_PATH.exists():
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        report["input_sha256"] = {k: v["sha256"] for k, v in manifest["files"].items()}
    CLEANING_REPORT_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    for key, value in report.items():
        if key != "input_sha256":
            logger.info("%s: %s", key, value)
    logger.info("wrote %s, %s, %s",
                ROUTES_CLEAN_PATH.name, AIRPORTS_CLEAN_PATH.name, CLEANING_REPORT_PATH.name)
    return result


if __name__ == "__main__":
    from src.logging_setup import configure_logging

    configure_logging()
    main()
