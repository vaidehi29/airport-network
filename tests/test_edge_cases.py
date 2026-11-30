"""
COMPONENT : Tests — edge cases and end-to-end
PURPOSE   : Cover code paths that exist but were not yet tested, and check
            that the steps work together from raw .dat text to PageRank.
INPUTS    : Small hand-written raw .dat files in a temp directory
OUTPUTS   : pytest results
DEPENDS ON: src.load_data, src.clean_data, src.build_graph, src.pagerank
WHY       : Day 7 buffer: each rule below protects the real data even if the
            current snapshot never triggers it.
"""

import networkx as nx
import pytest

from src.build_graph import build_graph, load_clean_tables, to_undirected
from src.clean_data import clean
from src.load_data import load_airports, load_routes
from src.pagerank import pagerank


def _airport_line(i, name, iata, icao, lat=0.0, lon=0.0):
    iata_field = "\\N" if iata is None else f'"{iata}"'
    return (f'{i},"{name}","City{i}","Country",{iata_field},"{icao}",'
            f'{lat},{lon},100,0,"U","Etc/UTC","airport","OurAirports"\n')


def _route_line(airline, src, src_id, dst, dst_id, codeshare="", stops=0):
    s = "\\N" if src_id is None else src_id
    d = "\\N" if dst_id is None else dst_id
    return f"{airline},1,{src},{s},{dst},{d},{codeshare},{stops},320\n"


def _write(tmp_path, airports, routes):
    a = tmp_path / "airports.dat"
    r = tmp_path / "routes.dat"
    a.write_text("".join(airports), encoding="utf-8")
    r.write_text("".join(routes), encoding="utf-8")
    return load_airports(a), load_routes(r)


# --- cleaning rules --------------------------------------------------------

def test_ambiguous_code_is_not_matched(tmp_path):
    # Two airports share IATA "DUP", so a route that names "DUP" without an
    # ID must not be matched to either one.
    airports, routes = _write(
        tmp_path,
        [_airport_line(1, "One", "AAA", "KAAA"),
         _airport_line(2, "Two", "DUP", "KDP1"),
         _airport_line(3, "Three", "DUP", "KDP2")],
        [_route_line("XA", "DUP", None, "AAA", 1),
         _route_line("XA", "AAA", 1, "DUP", 2)],     # has an ID -> kept
    )
    res = clean(airports, routes)
    assert res.report["route_rows_dropped"]["missing_id_and_no_unique_code_match"] == 1
    assert res.report["route_rows_kept"] == 1
    assert res.report["accounting_ok"]


def test_route_with_two_problems_is_counted_once(tmp_path):
    # Unknown source ID AND destination with no ID and no code match.
    airports, routes = _write(
        tmp_path,
        [_airport_line(1, "One", "AAA", "KAAA")],
        [_route_line("XA", "QQQ", 99, "ZZZ", None)],
    )
    dropped = clean(airports, routes).report["route_rows_dropped"]
    assert dropped["unknown_airport_id"] == 1
    assert dropped["missing_id_and_no_unique_code_match"] == 0
    assert sum(dropped.values()) == 1


# --- text survives save and reload -----------------------------------------

def test_iata_na_and_unicode_names_survive_csv_round_trip(tmp_path):
    airports, routes = _write(
        tmp_path,
        [_airport_line(1, "Atatürk International Airport", "NA", "LTBA"),
         _airport_line(2, "Zürich Airport", "ZRH", "LSZH")],
        [_route_line("XA", "NA", 1, "ZRH", 2),
         _route_line("XA", "ZRH", 2, "NA", 1)],
    )
    # Loading: "NA" is a real code, not missing; ü is read correctly.
    assert airports.loc[0, "iata"] == "NA"
    assert airports.loc[0, "name"] == "Atatürk International Airport"

    # Write the cleaned tables the way src.clean_data does, then read them
    # back the way src.build_graph does.
    res = clean(airports, routes)
    routes_csv, airports_csv = tmp_path / "routes_clean.csv", tmp_path / "airports_clean.csv"
    res.routes.to_csv(routes_csv, index=False)
    res.airports.to_csv(airports_csv, index=False)
    r2, a2 = load_clean_tables(routes_csv, airports_csv)

    G = build_graph(r2, a2)
    assert G.nodes[1]["iata"] == "NA"
    assert G.nodes[1]["name"] == "Atatürk International Airport"
    assert G.nodes[2]["name"] == "Zürich Airport"


# --- end to end ------------------------------------------------------------

def test_end_to_end_raw_text_to_pagerank(tmp_path):
    # Hub H with three spokes; one spoke (C) has no return flight; one route
    # is a duplicate by a second airline; one route points to an unknown
    # airport; airport Z has no routes.
    airports, routes = _write(
        tmp_path,
        [_airport_line(1, "Hub", "HHH", "KHHH"),
         _airport_line(2, "A", "AAA", "KAAA"),
         _airport_line(3, "B", "BBB", "KBBB"),
         _airport_line(4, "C", "CCC", "KCCC"),
         _airport_line(5, "Z", "ZZZ", "KZZZ")],
        [_route_line("XA", "HHH", 1, "AAA", 2),
         _route_line("XB", "HHH", 1, "AAA", 2),        # duplicate pair
         _route_line("XA", "AAA", 2, "HHH", 1),
         _route_line("XA", "HHH", 1, "BBB", 3),
         _route_line("XA", "BBB", 3, "HHH", 1),
         _route_line("XA", "CCC", 4, "HHH", 1),        # C -> H only
         _route_line("XA", "HHH", 1, "QQQ", 99)],      # unknown airport
    )
    res = clean(airports, routes)
    assert res.report["route_rows_kept"] == 6
    assert res.report["route_rows_dropped"]["unknown_airport_id"] == 1

    G = build_graph(res.routes, res.airports)
    U = to_undirected(G)
    assert set(G.nodes) == {1, 2, 3, 4}                # Z left out
    assert G.number_of_edges() == 5                    # duplicate collapsed
    assert G.edges[1, 2]["n_airlines_operating"] == 2
    assert U.number_of_edges() == 3
    assert nx.is_connected(U)

    pr = pagerank(G)
    assert sum(pr.scores.values()) == pytest.approx(1.0, abs=1e-12)
    assert max(pr.scores, key=pr.scores.get) == 1      # hub ranks first
    theirs = nx.pagerank(G)
    assert max(abs(pr.scores[n] - theirs[n]) for n in G) < 1e-8
