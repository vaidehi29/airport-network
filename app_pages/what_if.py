"""
COMPONENT : Streamlit app — "Close airports yourself" page
PURPOSE   : Let a visitor close any set of airports (a preset "top N by a
            measure", or hand-picked airports) and see, computed live, how
            much of the network stays connected, how efficient it still is,
            and which airports are cut off, on a map.
INPUTS    : artifacts/app_airports.csv, app_routes.csv, simulation_*.{csv,json}
OUTPUTS   : Streamlit page
DEPENDS ON: streamlit, plotly, app_pages.common, src.app_data,
            src.plot_simulation (colours)
WHY       : Key question 4 made interactive. Only cheap measures run live
            (connected group ~ms, exact global efficiency ~1 s); betweenness
            and rankings are precomputed (CLAUDE.md 9).
"""

import plotly.graph_objects as go
import streamlit as st

from app_pages.common import load_or_stop, simulation_curves, what_if_result
from src.app_data import METRICS, preset_closures, random_comparison
from src.plot_simulation import BLUE, ORANGE, SURFACE

MAX_CUSTOM = 50          # hand-picked closures (keeps the picker usable)

airports, _, summaries = load_or_stop()
lcc, _ = simulation_curves()
sim = summaries["simulation"]
intact = sim["intact"]
eff0 = intact["efficiency"]
n_nodes = sim["nodes"]
max_preset = sim["max_removals"]          # presets stay within the saved random runs

st.title("Close airports yourself")
st.markdown(
    "Choose airports to close and the app measures the damage **live** on the route network: "
    "how many airports can still reach each other, and how efficient travel still is. "
    "Rankings used by the presets, and the random baseline, are precomputed."
)

mode = st.radio("How to choose", ["preset", "custom"], horizontal=True, key="mode",
                format_func={"preset": "Top airports by a measure",
                             "custom": "Pick airports myself"}.get)
if mode == "preset":
    c1, c2 = st.columns([1, 2])
    metric = c1.selectbox("Measure", list(METRICS), index=1, format_func=METRICS.get,
                          key="preset_metric")
    n = c2.slider("Number of airports to close (highest-ranked first)", 0, max_preset, 20,
                  step=1, key="preset_n")
    closed = preset_closures(airports, metric, n)
else:
    order = airports.sort_values("degree_rank")
    labels = {int(r.airport_id): f"{r.iata or '—'} · {r.name}, {r.city or '?'} ({r.country})"
              for r in order.itertuples()}
    closed = st.multiselect(
        f"Airports to close (up to {MAX_CUSTOM}; type a code, name, or city)",
        list(labels), format_func=labels.get, max_selections=MAX_CUSTOM, key="custom",
        placeholder="e.g. ANC, Perth, Singapore")

with st.spinner("Measuring the network…"):
    r = what_if_result(tuple(sorted(int(a) for a in closed)), eff0)

k = r["n_closed"]
m1, m2, m3, m4 = st.columns(4)
m1.metric("Largest connected group", f"{r['lcc_fraction']:.1%}",
          f"{100 * (r['lcc_fraction'] - intact['lcc_fraction']):+.1f} pts vs. intact",
          delta_color="off" if k == 0 else "normal",
          help="Share of all airports in the biggest group that can still reach each other.")
m2.metric("Global efficiency", f"{r['efficiency_share']:.1%} of intact",
          help="Mean of 1 / (flight legs) over all airport pairs, as a share of the intact "
               f"network's value ({eff0:.4f}). Unreachable pairs count as 0.")
m3.metric("Airports cut off", f"{r['cut_off']:,}",
          help="Still open, but outside the largest connected group.")
m4.metric("Cut off with no routes at all", f"{r['no_routes_left']:,}",
          help="Every route from these airports went to a closed airport.")
st.caption(f"Measured live on {n_nodes:,} airports, unweighted routes (flight legs). "
           "Shares are of all original airports, as in the simulation. "
           f"Calculated in {r['seconds']:.1f} s on this server (first time this set was "
           "closed; repeats come from the cache).")

if k == 0:
    st.info(f"Nothing is closed, so this is the intact network. Even intact, {r['cut_off']} "
            "airports sit in small groups of their own, outside the largest group. Closing one "
            "or two airports usually changes little; the measure presets show what happens "
            "when the most important ones go together.")
else:
    rc = random_comparison(lcc, k)
    if rc:
        diff = 100 * (rc["mean"] - r["lcc_fraction"])
        st.markdown(
            f"**Compared with random closures:** after {k} random closures the largest "
            f"connected group kept **{rc['mean']:.1%}** of airports on average "
            f"(lowest {rc['min']:.1%}, highest {rc['max']:.1%}, {rc['runs']} saved runs). "
            + (f"Your choice leaves **{diff:.1f} points less** connected."
               if diff > 0.05 else
               f"Your choice leaves **{-diff:.1f} points more** connected." if diff < -0.05 else
               "Your choice does about the same damage."))
    if r["cut_off_groups"]:
        st.markdown(f"The {r['cut_off']:,} cut-off airports fall into **{r['cut_off_groups']:,} "
                    f"separate groups** (largest: {r['largest_cut_off_group']} airports).")

# --- Map ------------------------------------------------------------------
pos = airports.set_index("airport_id")
fig = go.Figure()
for ids, name, colour, size, symbol in [
        (r["main_ids"], "Still connected", BLUE, 3, "circle"),
        (r["cut_off_ids"], "Cut off (open, unreachable from the largest group)", ORANGE, 6, "circle"),
        (r["closed_ids"], "Closed", "#1f1e1c", 8, "x")]:
    g = pos.loc[ids]
    fig.add_trace(go.Scattergeo(
        lon=g["longitude"], lat=g["latitude"], mode="markers", name=f"{name}: {len(g):,}",
        marker=dict(size=size, color=colour, symbol=symbol,
                    opacity=0.45 if name == "Still connected" else 0.95, line=dict(width=0)),
        customdata=g[["iata", "name", "country"]].values,
        hovertemplate="<b>%{customdata[0]}</b> %{customdata[1]}<br>%{customdata[2]}"
                      f"<br>{name.split(' (')[0]}<extra></extra>"))
fig.update_geos(projection_type="natural earth", showcountries=True, countrycolor="#dcdad5",
                landcolor="#f2f1ee", showocean=False, bgcolor=SURFACE, lataxis_range=[-60, 85])
fig.update_layout(height=520, paper_bgcolor=SURFACE, margin=dict(l=0, r=0, t=10, b=0),
                  legend=dict(orientation="h", y=-0.02, x=0, itemsizing="constant"))
# scrollZoom off: otherwise the mouse wheel zooms the map instead of
# scrolling the page (found in the Day 18 browser check).
st.plotly_chart(fig, width="stretch", config={"scrollZoom": False})

# --- Tables ---------------------------------------------------------------
cols = {"iata": "IATA", "name": "Airport", "city": "City", "country": "Country",
        "degree": "Routes (intact)"}
if r["cut_off_ids"]:
    st.subheader(f"Airports cut off ({r['cut_off']:,})")
    st.dataframe(pos.loc[r["cut_off_ids"], list(cols)].sort_values("degree", ascending=False)
                 .rename(columns=cols), hide_index=True, width="stretch", height=300)
if k:
    with st.expander(f"Closed airports ({k})"):
        st.dataframe(pos.loc[r["closed_ids"], list(cols)].sort_values("degree", ascending=False)
                     .rename(columns=cols), hide_index=True, width="stretch")
