"""
COMPONENT : Tests — importance map
PURPOSE   : Check the map's data preparation (coordinates, marker sizes,
            labels, bridges) on toy tables, that both map files are written,
            and that the bridge list matches Day 8's saved summary.
INPUTS    : Toy tables; artifacts/centrality_*.{csv,json} when present
OUTPUTS   : pytest results
DEPENDS ON: src.plot_map, src.centrality
WHY       : A map that looks right is not proof: sizes must grow with the
            score, no airport may be dropped, and the highlighted bridges
            must be exactly the ones measured on Day 8.
"""

import json

import numpy as np
import pandas as pd
import pytest

from src.centrality import SCORES_PATH, SUMMARY_PATH
from src.plot_map import (
    add_coordinates,
    build_interactive,
    caption,
    labelled_ids,
    load_map_table,
    marker_sizes,
    plot_interactive,
    plot_static,
)


def _toy_table(n=6):
    ids = list(range(1, n + 1))
    t = pd.DataFrame({
        "airport_id": ids,
        "iata": [f"A{i}" for i in ids],
        "name": [f"Airport {i}" for i in ids],
        "city": "c", "country": "X",
        "degree": [10, 8, 5, 3, 1, 1][:n],
        "betweenness": [0.05, 0.0, 0.06, 0.01, 0.0, 0.0][:n],
        "pagerank": [0.3, 0.2, 0.2, 0.1, 0.1, 0.1][:n],
        "latitude": np.linspace(-40, 60, n),
        "longitude": np.linspace(-150, 150, n),
    })
    for m in ("degree", "betweenness", "pagerank"):
        order = t.sort_values([m, "airport_id"], ascending=[False, True]).index
        t.loc[order, f"{m}_rank"] = range(1, n + 1)
        t[f"{m}_rank"] = t[f"{m}_rank"].astype(int)
    return t


def test_marker_area_grows_with_score_and_zero_gets_minimum():
    scores = pd.Series([0.0, 1.0, 2.0, 4.0])
    s = marker_sizes(scores, 2.0, 10.0)
    assert s[0] == 2.0 and s[-1] == 10.0
    assert np.all(np.diff(s) > 0)
    # Area is linear in the score: doubling the score doubles (area - floor).
    assert (s[3] - 2.0) == pytest.approx(2 * (s[2] - 2.0))


def test_marker_sizes_all_zero_and_negative():
    assert np.all(marker_sizes(pd.Series([0.0, 0.0]), 3.0, 9.0) == 3.0)
    with pytest.raises(ValueError):
        marker_sizes(pd.Series([-1.0, 1.0]), 1.0, 2.0)


def test_add_coordinates_keeps_every_airport_and_fails_on_missing():
    t = _toy_table().drop(columns=["latitude", "longitude"])
    airports = pd.DataFrame({"airport_id": range(1, 8), "latitude": 1.0, "longitude": 2.0})
    out = add_coordinates(t, airports)
    assert len(out) == len(t)
    with pytest.raises(ValueError):
        add_coordinates(t, airports[airports["airport_id"] != 3])


def test_labelled_ids_top_then_bridges_without_duplicates():
    t = _toy_table()
    assert labelled_ids(t, "degree", bridges=[3, 6], top=2) == [1, 2, 3, 6]
    assert labelled_ids(t, "betweenness", bridges=[3], top=2) == [3, 1]


def test_both_maps_written(tmp_path):
    t = _toy_table()
    png = plot_static(t, [3], tmp_path / "m.png", top_n=2)
    html = plot_interactive(t, [3], tmp_path / "m.html", top_n=2)
    assert png.stat().st_size > 10_000
    text = html.read_text(encoding="utf-8")
    assert "cdn.plot.ly" in text            # plotly.js from CDN, not embedded
    assert "Airport 1" in text


def test_interactive_menu_switches_all_three_metrics():
    t = _toy_table()
    fig = build_interactive(t, [3], top_n=2)
    buttons = fig.layout.updatemenus[0].buttons
    assert [b.label for b in buttons] == ["Degree", "Betweenness", "Pagerank"]
    # Every airport is in exactly one data trace (other / bridge).
    assert len(fig.data[0].lon) + len(fig.data[1].lon) == len(t)
    # Betweenness button: zero-score airports are grey, others blue.
    colours = buttons[1].args[0]["marker.color"][0]
    other = t[t["airport_id"] != 3].sort_values(["degree", "airport_id"],
                                                ascending=[False, True])
    assert [c.startswith("rgba(180") for c in colours] == list(other["betweenness"] == 0)


@pytest.mark.skipif(not (SCORES_PATH.exists() and SUMMARY_PATH.exists()),
                    reason="run `python -m src.centrality` first")
def test_real_map_table_matches_day8():
    table, bridges = load_map_table()
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    assert len(table) == summary["nodes"]
    assert table[["latitude", "longitude"]].notna().all().all()
    assert table["latitude"].between(-90, 90).all()
    assert table["longitude"].between(-180, 180).all()
    n = summary["top_n"]
    expected = [r["airport_id"] for r in summary[f"top_{n}_betweenness_not_top_{n}_degree"]]
    assert bridges == expected


def test_caption_discloses_sampled_betweenness():
    assert caption("exact").startswith("Data:") and "Exact betweenness" in caption("exact")
    assert "APPROXIMATE betweenness (sampled from 500" in caption("sampled", 500)


def test_missing_iata_shows_dash_not_nan(tmp_path):
    t = _toy_table()
    t.loc[t["airport_id"] == 4, "iata"] = ""
    scores, summary, airports = tmp_path / "s.csv", tmp_path / "s.json", tmp_path / "a.csv"
    t.drop(columns=["latitude", "longitude"]).to_csv(scores, index=False)
    t[["airport_id", "latitude", "longitude"]].to_csv(airports, index=False)
    summary.write_text(json.dumps({"top_n": 2, "top_2_betweenness_not_top_2_degree": []}),
                       encoding="utf-8")
    table, _ = load_map_table(scores, summary, airports)
    assert table.loc[table["airport_id"] == 4, "iata"].iloc[0] == ""
    hover = build_interactive(table, [], top_n=2).data[0].hovertext
    assert not any("nan" in h for h in hover)
    assert any(h.startswith("<b>—</b>") for h in hover)
