"""
COMPONENT : Streamlit app — Airport rankings page
PURPOSE   : Explore the three importance measures: a ranking table with all
            three ranks side by side, a rank-vs-rank scatter showing where
            degree and betweenness disagree, and the interactive map.
INPUTS    : artifacts/app_airports.csv, centrality_summary.json
OUTPUTS   : Streamlit page
DEPENDS ON: streamlit, plotly, app_pages.common, src.app_data, src.plot_map
WHY       : Key question 1 (busy vs. critical) as something a visitor can
            explore, not only read. The map reuses Day 9's builder so the
            app cannot drift from the saved figure.
"""

import plotly.graph_objects as go
import streamlit as st

from app_pages.common import load_or_stop
from src.app_data import METRICS, bridge_ids, rank_scatter_table, rankings_table
from src.plot_map import SERIES_1, SERIES_2, SURFACE, TEXT_PRIMARY, build_interactive, caption

airports, _, summaries = load_or_stop()
bridges = bridge_ids(summaries)
cen = summaries["centrality"]
n = cen["top_n"]

st.title("Airport rankings")
st.markdown(
    "Three ways to measure how important an airport is. **Degree** counts direct routes "
    "(how busy). **Betweenness** is the share of shortest trips between other airports that "
    "pass through it (how much of a bridge). **PageRank** rewards links to other important "
    f"airports. **Bridge airports** (🌉) are in the top {n} by betweenness but not by degree."
)

c1, c2, c3 = st.columns([2, 2, 3])
metric = c1.radio("Rank airports by", list(METRICS), format_func=METRICS.get,
                  index=1, key="metric")
top = c2.slider("How many airports", 10, 100, 20, step=10, key="top")
countries = ["All countries"] + sorted(c for c in airports["country"].unique() if c)
country = c3.selectbox("Country", countries, key="country")
search = c3.text_input("Search an airport (IATA code, name, or city)", key="search",
                       placeholder="e.g. ANC or Anchorage")

table = rankings_table(airports, metric, top, bridges,
                       None if country == "All countries" else country, search)
if table.empty:
    st.warning("No airport matches that search.")
else:
    shown = table.assign(bridge=table["bridge"].map({True: "🌉", False: ""}))
    st.dataframe(
        shown, hide_index=True, width="stretch",
        column_config={
            "bridge": st.column_config.TextColumn("", width="small"),
            "iata": "IATA", "name": "Airport", "city": "City", "country": "Country",
            "degree_rank": "Rank by degree", "betweenness_rank": "Rank by betweenness",
            "pagerank_rank": "Rank by PageRank", "degree": "Routes",
        },
    )
    st.caption(f"Ranks are 1 = most important; ties broken by airport ID. Exact betweenness "
               f"({cen['betweenness_method']}). {cen['airports_with_zero_betweenness']:,} airports "
               "have zero betweenness and share the bottom ranks.")

st.subheader("Where busy and critical disagree")
ov = cen[f"top_{n}_overlap"]
st.markdown(
    f"Only **{ov['degree_vs_betweenness']} of the top {n}** airports by degree are also in the "
    f"top {n} by betweenness (degree and PageRank share {ov['degree_vs_pagerank']}). Airports on "
    "the diagonal rank the same on both; airports far above it are bridges with few routes."
)
sc = rank_scatter_table(airports, bridges)
fig = go.Figure()
for is_bridge, colour, size, name in [(False, SERIES_1, 5, "Airport"),
                                      (True, SERIES_2, 11, "Bridge airport")]:
    g = sc[sc["bridge"] == is_bridge]
    fig.add_trace(go.Scatter(
        x=g["degree_rank"], y=g["betweenness_rank"], mode="markers+text" if is_bridge else "markers",
        text=g["iata"] if is_bridge else None, textposition="middle right",
        marker=dict(size=size, color=colour, opacity=0.9 if is_bridge else 0.35,
                    line=dict(width=1 if is_bridge else 0, color=TEXT_PRIMARY)),
        customdata=g[["name", "country", "degree"]],
        hovertemplate="<b>%{text}</b> %{customdata[0]}<br>%{customdata[1]}<br>"
                      "Rank by degree: %{x} (%{customdata[2]} routes)<br>"
                      "Rank by betweenness: %{y}<extra></extra>" if is_bridge else
                      "%{customdata[0]}<br>%{customdata[1]}<br>Rank by degree: %{x} "
                      "(%{customdata[2]} routes)<br>Rank by betweenness: %{y}<extra></extra>",
        name=name,
    ))
top_rank = int(sc[["degree_rank", "betweenness_rank"]].max().max())
fig.add_trace(go.Scatter(x=[1, top_rank], y=[1, top_rank], mode="lines", name="Same rank on both",
                         line=dict(color="#8d8b85", dash="dash", width=1), hoverinfo="skip"))
fig.update_xaxes(type="log", autorange="reversed", title="Rank by degree (log scale, 1 = most routes)")
fig.update_yaxes(type="log", autorange="reversed", title="Rank by betweenness (log scale, 1 = top bridge)")
fig.update_layout(height=520, plot_bgcolor=SURFACE, paper_bgcolor=SURFACE,
                  legend=dict(orientation="h", y=1.08, x=0), margin=dict(l=10, r=10, t=40, b=10))
st.plotly_chart(fig, width="stretch")
st.caption(f"{len(sc):,} airports with non-zero betweenness; the "
           f"{cen['airports_with_zero_betweenness']:,} with zero are left out because their "
           "betweenness rank is only the ID tie-break.")

st.subheader("Map: airports sized by the selected measure")
map_fig = build_interactive(airports, bridges, n, caption(cen["betweenness_method"],
                                                         cen.get("betweenness_k")),
                            initial_metric=metric)
st.plotly_chart(map_fig, width="stretch", config={"scrollZoom": False})   # page scroll, not map zoom
