"""
COMPONENT : Tests — cleaning
PURPOSE   : Check every cleaning rule on a hand-written route table whose
            correct output is known in advance.
INPUTS    : Small in-memory DataFrames
OUTPUTS   : pytest results
DEPENDS ON: src.clean_data, src.load_data (column schemas)
WHY       : Cleaning decides which routes exist in the graph; each rule and
            each drop count must be verified against known answers.
"""

import pandas as pd
import pytest

from src.clean_data import clean
from src.load_data import AIRPORT_COLUMNS, ROUTE_COLUMNS


def _airports() -> pd.DataFrame:
    rows = [
        # id, iata, icao
        (1, "AAA", "KAAA"),
        (2, "BBB", "KBBB"),
        (3, "CCC", "KCCC"),
        (4, None, "KDDD"),   # no IATA code
        (5, "EEE", "KEEE"),  # no routes at all
    ]
    df = pd.DataFrame(
        [{"airport_id": i, "iata": a, "icao": c} for i, a, c in rows]
    )
    for col, dtype in AIRPORT_COLUMNS.items():
        if col not in df:
            df[col] = pd.Series([None] * len(df), dtype=dtype)
    return df[list(AIRPORT_COLUMNS)].astype(AIRPORT_COLUMNS)


def _routes(rows) -> pd.DataFrame:
    """rows: (airline, src_code, src_id, dst_code, dst_id, codeshare, stops)."""
    df = pd.DataFrame(
        [
            {"airline": al, "airline_id": None, "source_airport": sc,
             "source_airport_id": si, "dest_airport": dc, "dest_airport_id": di,
             "codeshare": cs, "stops": st, "equipment": None}
            for al, sc, si, dc, di, cs, st in rows
        ]
    )
    dtypes = {**ROUTE_COLUMNS, "codeshare": bool}
    return df[list(ROUTE_COLUMNS)].astype(dtypes)


ROUTES = [
    # Three airlines fly 1->2, one of them twice, one as codeshare.
    ("XA", "AAA", 1, "BBB", 2, False, 0),
    ("XB", "AAA", 1, "BBB", 2, False, 0),
    ("XB", "AAA", 1, "BBB", 2, False, 0),   # exact duplicate of previous row
    ("XC", "AAA", 1, "BBB", 2, True, 0),    # codeshare: not counted as operating
    # Return direction 2->1, separate directed pair.
    ("XA", "BBB", 2, "AAA", 1, False, 0),
    # Missing source ID, matched by IATA code "CCC" -> 3.
    ("XA", "CCC", None, "AAA", 1, False, 0),
    # Missing dest ID, matched by ICAO code "KDDD" -> 4.
    ("XA", "AAA", 1, "KDDD", None, False, 0),
    # Missing source ID and unknown code -> dropped.
    ("XA", "ZZZ", None, "AAA", 1, False, 0),
    # Source ID present but not in airports table -> dropped.
    ("XA", "QQQ", 99, "AAA", 1, False, 0),
    # One stop -> dropped.
    ("XA", "AAA", 1, "CCC", 3, False, 1),
    # Self-loop -> dropped.
    ("XA", "BBB", 2, "BBB", 2, False, 0),
    # Codeshare-only pair 3->2 -> kept, 0 operating airlines.
    ("XD", "CCC", 3, "BBB", 2, True, 0),
]


@pytest.fixture
def result():
    return clean(_airports(), _routes(ROUTES))


def _pair(result, s, d):
    p = result.routes
    row = p[(p.source_id == s) & (p.dest_id == d)]
    assert len(row) == 1, f"expected exactly one row for {s}->{d}"
    return row.iloc[0]


def test_drop_counts(result):
    assert result.report["route_rows_dropped"] == {
        "unknown_airport_id": 1,
        "missing_id_and_no_unique_code_match": 1,
        "has_stops": 1,
        "self_loop": 1,
    }


def test_every_row_accounted_for(result):
    rep = result.report
    assert rep["route_rows_in"] == len(ROUTES) == 12
    assert rep["route_rows_kept"] == 8
    assert rep["accounting_ok"] is True


def test_code_fallback_matches(result):
    assert result.report["matched_by_code_when_id_missing"] == {"source": 1, "dest": 1}
    _pair(result, 3, 1)   # matched by IATA
    _pair(result, 1, 4)   # matched by ICAO


def test_duplicates_collapse_with_operating_airline_count(result):
    row = _pair(result, 1, 2)
    assert row.n_route_rows == 4
    assert row.n_airlines_operating == 2   # XA, XB (XB twice, XC is codeshare)
    assert row.n_codeshare_rows == 1
    assert not row.codeshare_only


def test_codeshare_only_pair_is_kept(result):
    row = _pair(result, 3, 2)
    assert row.n_airlines_operating == 0
    assert row.codeshare_only
    assert result.report["codeshare_only_pairs"] == 1


def test_pairs_are_directed(result):
    _pair(result, 1, 2)
    _pair(result, 2, 1)
    # Kept pairs: 1->2, 2->1, 3->1, 1->4, 3->2
    assert result.report["directed_pairs"] == 5
    assert result.report["undirected_pairs"] == 4   # {1,2}, {1,3}, {1,4}, {2,3}


def test_no_self_loops_or_unknown_airports(result):
    p = result.routes
    assert (p.source_id != p.dest_id).all()
    assert set(p.source_id) | set(p.dest_id) <= {1, 2, 3, 4, 5}


def test_airport_route_counts(result):
    ap = result.airports.set_index("airport_id")
    assert ap.loc[1, "n_pairs_out"] == 2   # 1->2, 1->4
    assert ap.loc[1, "n_pairs_in"] == 2    # 2->1, 3->1
    assert not ap.loc[5, "has_routes"]
    assert result.report["airports_without_routes"] == 1
