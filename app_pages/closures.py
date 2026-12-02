"""
COMPONENT : Streamlit app — Closure simulation page
PURPOSE   : Interactive collapse curves (one measure at a time, strategies
            switchable, hover shows the airport just closed) and the saved
            random vs. targeted disconnection map.
INPUTS    : artifacts/simulation_*.{csv,json}, app_airports.csv,
            figures/disconnection_map.png
OUTPUTS   : Streamlit page
DEPENDS ON: streamlit, plotly, app_pages.common, src.app_data,
            src.plot_simulation (colours, random band)
WHY       : Key questions 2 and 3, explorable: which closure caused each
            drop, and how far every strategy is from the random baseline.
"""

import plotly.graph_objects as go
import streamlit as st

from app_pages.common import load_or_stop, simulation_curves
from src.app_data import STRATEGY_LABELS, curve_table, figure_path
from src.plot_simulation import AQUA, BAND_GREY, BASELINE_GREY, BLUE, ORANGE, SURFACE, random_band

airports, _, summaries = load_or_stop()
lcc, eff = simulation_curves()
sim = summaries["simulation"]
eff0 = sim["intact"]["efficiency"]
threshold = sim["lcc_threshold"]

STYLE = {"betweenness_static": (ORANGE, "solid", "circle"),
         "pagerank_static": (AQUA, "solid", "square"),
         "degree_static": (BLUE, "solid", None),
         "degree_adaptive": (BLUE, "dash", None)}

st.title("Closure simulation")
st.markdown(
    f"Airports were closed one at a time, {sim['max_removals']} per run, in four targeted orders "
    f"and in {len(sim['random_seeds'])} random orders. **Hover over a line** to see which airport "
    "was closed at that step. All results are precomputed (Measured)."
)

c1, c2 = st.columns([1, 2])
measure = c1.radio("Measure", ["lcc", "efficiency"], key="measure", format_func={
    "lcc": "Largest connected group (% of airports)",
    "efficiency": "Global efficiency (% of intact network)"}.get)
chosen = c2.multiselect("Strategies", list(STRATEGY_LABELS), default=list(STRATEGY_LABELS),
                        format_func=STRATEGY_LABELS.get, key="strategies")
show_random = c2.checkbox(f"Random closures ({len(sim['random_seeds'])} runs: mean and range)",
                          value=True, key="show_random")

curves = curve_table(lcc, eff, airports, measure, eff0)
fig = go.Figure()
if show_random:
    band = random_band(curves.assign(lcc_fraction=curves["value"]), "lcc_fraction")
    fig.add_trace(go.Scatter(x=band["n_removed"], y=band["max"], mode="lines",
                             line=dict(width=0), hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scatter(x=band["n_removed"], y=band["min"], mode="lines", fill="tonexty",
                             fillcolor=BAND_GREY, line=dict(width=0), name="Random: lowest to highest run",
                             hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=band["n_removed"], y=band["mean"], mode="lines",
                             line=dict(color=BASELINE_GREY, width=2), name="Random: mean",
                             hovertemplate="%{x} random closures: mean %{y:.1f}%<extra></extra>"))
for run in chosen:
    g = curves[curves["run"] == run]
    colour, dash, symbol = STYLE[run]
    fig.add_trace(go.Scatter(
        x=g["n_removed"], y=g["value"], mode="lines+markers" if symbol else "lines",
        line=dict(color=colour, dash=dash, width=2),
        marker=dict(symbol=symbol, size=6, maxdisplayed=12) if symbol else None,
        customdata=g[["closed_iata", "closed_name"]], name=STRATEGY_LABELS[run],
        hovertemplate=f"<b>{STRATEGY_LABELS[run]}</b><br>"
                      "After %{x} closures: %{y:.1f}%<br>"
                      "Just closed: %{customdata[0]} %{customdata[1]}<extra></extra>",
    ))
if measure == "lcc":
    fig.add_hline(y=100 * threshold, line=dict(color="#52514e", dash="dot", width=1),
                  annotation_text=f"{threshold:.0%} of airports", annotation_position="top right")
fig.update_layout(
    height=520, plot_bgcolor=SURFACE, paper_bgcolor=SURFACE, hovermode="closest",
    xaxis=dict(title=f"Airports closed (out of {sim['nodes']:,})", range=[0, sim["max_removals"]]),
    yaxis=dict(title="Largest connected group (% of all airports)" if measure == "lcc"
               else "Global efficiency (% of intact network)", range=[0, 102]),
    legend=dict(orientation="h", y=1.1, x=0), margin=dict(l=10, r=10, t=40, b=10),
)
st.plotly_chart(fig, width="stretch")
st.caption("Rankings computed once on the intact network unless re-ranked. Efficiency is measured "
           f"every {sim['checkpoint_every']} closures; the connected group after every closure. "
           f"Intact efficiency = {eff0:.4f}.")

st.subheader("Closures until the network breaks")
rows = [{"Strategy": STRATEGY_LABELS[k],
         f"Closures until under {threshold:.0%} connected": str(v["closures_to_lcc_below_threshold"]),
         "First airports closed": ", ".join(v["first_10_closed"])}
        for k, v in sim["targeted"].items()]
r = sim["random"]
rows.append({"Strategy": f"Random ({r['runs']} runs)",
             f"Closures until under {threshold:.0%} connected":
             f"never within {sim['max_removals']} ({r['runs_never_below_threshold']} of {r['runs']} runs)",
             "First airports closed": "different in every run"})
st.dataframe(rows, hide_index=True, width="stretch")

st.subheader("Where the damage lands")
img = figure_path("disconnection_map.png")
if img:
    st.image(str(img), caption="The same number of closures, random vs. highest-betweenness first. "
             "Orange airports are still open but cut off from the largest connected group.")
else:
    st.warning("Figure figures/disconnection_map.png is missing; run `python -m src.plot_simulation`.")
