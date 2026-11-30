"""
COMPONENT : Tests — data loading
PURPOSE   : Check the loader on small hand-written files with known answers.
INPUTS    : Temporary .dat files written by each test
OUTPUTS   : pytest results
DEPENDS ON: src.load_data
WHY       : CLAUDE.md section 5, test 1: \\N is parsed as missing and the
            expected columns exist. Uses toy data so the right answer is known.
"""

import pandas as pd
import pytest

from src.load_data import (
    AIRPORT_COLUMNS,
    ROUTE_COLUMNS,
    FieldCountError,
    load_airports,
    load_routes,
)

# Row 1: complete. Row 2: IATA and altitude missing (\N).
# Row 3: IATA is literally "NAN" -- a real-looking code that must NOT become missing.
AIRPORTS_SAMPLE = (
    '1,"Goroka Airport","Goroka","Papua New Guinea","GKA","AYGA",-6.08,145.39,5282,10,"U","Pacific/Port_Moresby","airport","OurAirports"\n'
    '2,"Tiny Strip","Nowhere","Canada",\\N,"CXX1",50.5,-100.25,\\N,-6,"A","America/Winnipeg","airport","OurAirports"\n'
    '3,"Test Field","Testville","India","NAN","VTST",20.0,78.0,100,5.5,"N","Asia/Kolkata","airport","OurAirports"\n'
)

# Row 1: normal. Row 2: missing airline_id and source_airport_id, codeshare Y.
# Row 3: one stop, empty equipment.
ROUTES_SAMPLE = (
    "2B,410,AER,2965,KZN,2990,,0,CR2\n"
    "XX,\\N,ABC,\\N,KZN,2990,Y,0,738 320\n"
    "2B,410,ASF,2966,MRV,2962,,1,\n"
)


@pytest.fixture
def airports_file(tmp_path):
    p = tmp_path / "airports.dat"
    p.write_text(AIRPORTS_SAMPLE, encoding="utf-8")
    return p


@pytest.fixture
def routes_file(tmp_path):
    p = tmp_path / "routes.dat"
    p.write_text(ROUTES_SAMPLE, encoding="utf-8")
    return p


# --- airports --------------------------------------------------------------

def test_airports_columns_and_row_count(airports_file):
    df = load_airports(airports_file)
    assert list(df.columns) == list(AIRPORT_COLUMNS)
    assert len(df) == 3


def test_airports_backslash_n_is_missing(airports_file):
    df = load_airports(airports_file)
    assert pd.isna(df.loc[1, "iata"])
    assert pd.isna(df.loc[1, "altitude_ft"])
    # No literal "\N" strings survive anywhere.
    assert not df.astype(str).isin([r"\N"]).any().any()


def test_airports_real_code_nan_is_not_missing(airports_file):
    df = load_airports(airports_file)
    assert df.loc[2, "iata"] == "NAN"


def test_airports_dtypes(airports_file):
    df = load_airports(airports_file)
    assert df["airport_id"].dtype == "Int64"
    assert df["latitude"].dtype == "float64"
    assert df.loc[0, "latitude"] == pytest.approx(-6.08)
    assert df.loc[2, "utc_offset"] == pytest.approx(5.5)


# --- routes ----------------------------------------------------------------

def test_routes_columns_and_row_count(routes_file):
    df = load_routes(routes_file)
    assert list(df.columns) == list(ROUTE_COLUMNS)
    assert len(df) == 3


def test_routes_backslash_n_is_missing(routes_file):
    df = load_routes(routes_file)
    assert pd.isna(df.loc[1, "airline_id"])
    assert pd.isna(df.loc[1, "source_airport_id"])
    assert df.loc[0, "source_airport_id"] == 2965


def test_routes_codeshare_is_boolean(routes_file):
    df = load_routes(routes_file)
    assert df["codeshare"].dtype == bool
    assert df["codeshare"].tolist() == [False, True, False]


def test_routes_stops_and_equipment(routes_file):
    df = load_routes(routes_file)
    assert df["stops"].tolist() == [0, 0, 1]
    assert df.loc[1, "equipment"] == "738 320"
    assert pd.isna(df.loc[2, "equipment"])


# --- failure cases ---------------------------------------------------------

def test_wrong_field_count_fails_loudly(tmp_path):
    p = tmp_path / "routes.dat"
    p.write_text("2B,410,AER,2965,KZN,2990,,0,CR2\n2B,410,AER\n", encoding="utf-8")
    with pytest.raises(FieldCountError, match="line 2"):
        load_routes(p)


def test_unexpected_codeshare_value_fails(tmp_path):
    p = tmp_path / "routes.dat"
    p.write_text("2B,410,AER,2965,KZN,2990,N,0,CR2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="codeshare"):
        load_routes(p)
