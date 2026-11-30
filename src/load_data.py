"""
COMPONENT : Data loading
PURPOSE   : Parse the raw OpenFlights airports.dat and routes.dat files into
            typed pandas DataFrames with named columns and proper missing
            values, and log row counts and missing-value counts.
INPUTS    : data/raw/airports.dat (14 fields, no header)
            data/raw/routes.dat   (9 fields, no header)
OUTPUTS   : pandas DataFrames (see AIRPORT_COLUMNS / ROUTE_COLUMNS);
            log lines with row counts and missing-value counts
DEPENDS ON: pandas, src.config; raw files from `python -m src.download_data`
WHY       : The raw files have no header, encode missing values as \\N, and
            mix numbers with \\N in ID columns. Every later step needs a
            reliably typed table. This module only READS and REPORTS; it does
            not drop or fix rows (that is the cleaning step, Day 3).

Usage:
    python -m src.load_data     # load both files and print the summary
"""

from __future__ import annotations

import csv
import logging
from pathlib import Path

import pandas as pd

from src.config import RAW_DIR

logger = logging.getLogger(__name__)

# Column names and meanings are Sourced from https://openflights.org/data.html.
# Field counts (14 and 9) were verified against the downloaded files.
AIRPORT_COLUMNS: dict[str, str] = {
    "airport_id": "Int64",     # OpenFlights unique ID
    "name": "string",
    "city": "string",
    "country": "string",
    "iata": "string",          # 3-letter code; missing for many small airports
    "icao": "string",          # 4-letter code
    "latitude": "float64",     # decimal degrees
    "longitude": "float64",    # decimal degrees
    "altitude_ft": "Int64",    # feet
    "utc_offset": "float64",   # hours; fractional for e.g. India (+5.5)
    "dst": "string",           # daylight-saving rule code (E, A, S, O, Z, N, U)
    "tz_database": "string",   # e.g. "America/New_York"
    "type": "string",          # airport / station / port / unknown
    "source": "string",        # where OpenFlights got the record
}

ROUTE_COLUMNS: dict[str, str] = {
    "airline": "string",            # 2-letter IATA or 3-letter ICAO code
    "airline_id": "Int64",
    "source_airport": "string",     # IATA or ICAO code of origin
    "source_airport_id": "Int64",   # OpenFlights airport ID of origin
    "dest_airport": "string",       # IATA or ICAO code of destination
    "dest_airport_id": "Int64",
    "codeshare": "string",          # "Y" if operated by another carrier
    "stops": "Int64",               # 0 = direct
    "equipment": "string",          # aircraft type codes, space-separated
}

# Missing-value markers. keep_default_na=False is set below so that real
# codes such as "NA" or "NAN" are NOT turned into missing values by pandas'
# default list; only these exact strings count as missing.
#   \N  -> OpenFlights' documented missing-value marker
#   ""  -> empty field (used e.g. in the codeshare column for "not a codeshare")
NA_VALUES = [r"\N", ""]


class FieldCountError(ValueError):
    """Raised when a raw file has rows with the wrong number of fields."""


def _check_field_count(path: Path, expected: int) -> int:
    """Fail loudly if any row does not have exactly `expected` fields.

    pandas would silently pad short rows with NaN, which would hide a
    corrupted or changed file. Returns the number of rows checked.
    """
    bad: list[tuple[int, int]] = []
    n_rows = 0
    with path.open(encoding="utf-8", newline="") as f:
        for line_no, row in enumerate(csv.reader(f), start=1):
            n_rows += 1
            if len(row) != expected:
                bad.append((line_no, len(row)))
    if bad:
        preview = ", ".join(f"line {ln}: {n} fields" for ln, n in bad[:5])
        raise FieldCountError(
            f"{path.name}: {len(bad)} row(s) do not have {expected} fields ({preview})"
        )
    return n_rows


def _read_dat(path: Path, columns: dict[str, str]) -> pd.DataFrame:
    """Read a headerless OpenFlights .dat file with the given column schema."""
    n_rows = _check_field_count(path, expected=len(columns))
    df = pd.read_csv(
        path,
        header=None,
        names=list(columns),
        dtype=columns,
        na_values=NA_VALUES,
        keep_default_na=False,
        encoding="utf-8",
    )
    # Guard against the CSV parser and the csv-module check disagreeing
    # (e.g. on embedded newlines inside quotes).
    if len(df) != n_rows:
        raise ValueError(f"{path.name}: parsed {len(df)} rows but counted {n_rows}")
    return df


def missing_summary(df: pd.DataFrame, columns: list[str]) -> dict[str, int]:
    """Return {column: number of missing values} for the given columns."""
    return {col: int(df[col].isna().sum()) for col in columns}


def load_airports(path: Path | None = None) -> pd.DataFrame:
    """Load airports.dat into a typed DataFrame (one row per airport).

    Missing values (\\N or empty) become <NA>/NaN. No rows are dropped.
    """
    path = path or RAW_DIR / "airports.dat"
    df = _read_dat(path, AIRPORT_COLUMNS)
    logger.info("airports: loaded %d rows from %s", len(df), path.name)
    logger.info(
        "airports: missing values %s",
        missing_summary(df, ["airport_id", "iata", "icao", "latitude", "longitude"]),
    )
    return df


def load_routes(path: Path | None = None) -> pd.DataFrame:
    """Load routes.dat into a typed DataFrame (one row per airline-route).

    The codeshare column is converted to a boolean: True where the raw value
    is "Y", False where it is empty. Any other value raises, so an unexpected
    code is never silently treated as False. No rows are dropped.
    """
    path = path or RAW_DIR / "routes.dat"
    df = _read_dat(path, ROUTE_COLUMNS)

    unexpected = set(df["codeshare"].dropna().unique()) - {"Y"}
    if unexpected:
        raise ValueError(f"routes: unexpected codeshare values {sorted(unexpected)}")
    df["codeshare"] = df["codeshare"].eq("Y").fillna(False).astype(bool)

    logger.info("routes: loaded %d rows from %s", len(df), path.name)
    logger.info(
        "routes: missing values %s",
        missing_summary(
            df,
            ["airline_id", "source_airport", "source_airport_id",
             "dest_airport", "dest_airport_id"],
        ),
    )
    logger.info("routes: codeshare=True in %d rows", int(df["codeshare"].sum()))
    return df


if __name__ == "__main__":
    from src.logging_setup import configure_logging

    configure_logging()
    load_airports()
    load_routes()
