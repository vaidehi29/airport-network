"""
COMPONENT : Streamlit app — Overview page
PURPOSE   : Headline finding, key numbers, and short answers to the three
            questions, all read from the saved summaries.
INPUTS    : artifacts/*_summary.json, figures/collapse_curves.png
OUTPUTS   : Streamlit page
DEPENDS ON: streamlit, app_pages.common, src.app_data
WHY       : The first thing a visitor sees should answer the project's
            question with measured numbers, never typed-in ones.
"""

import streamlit as st

from app_pages.common import load_or_stop
from src.app_data import figure_path, headline_numbers

_, _, summaries = load_or_stop()
h = headline_numbers(summaries)

st.title("Which airport closures would disrupt global air travel the most?")
st.markdown(
    f"The global airline network as a graph of **{h.n_airports:,} airports** and "
    f"**{h.n_routes:,} routes**. Airports are ranked three ways, then closed one at a time "
    "to measure how fast the network breaks apart."
)

st.info(
    f"**Headline finding (Measured):** closing the **{h.btw_closures_to_half} airports** with "
    f"the highest betweenness (about {h.btw_closures_to_half / h.n_airports:.0%} of the network) "
    f"left fewer than half of all airports able to reach each other. After "
    f"{h.max_removals} random closures, every one of {h.random_runs} runs still had at least "
    f"{h.random_final_min:.1%} connected."
)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Closures to break the network: bridges first", h.btw_closures_to_half,
          help="Closures by betweenness until under 50% of airports are connected")
c2.metric("Closures to break it: random", f"none within {h.max_removals}",
          help=f"{h.random_runs_never_half} of {h.random_runs} random runs never went below 50%")
c3.metric(f"Still connected after {h.n_5pct} bridge closures", f"{h.btw_lcc_5pct:.1%}",
          delta=f"{(h.btw_lcc_5pct - h.random_lcc_5pct) * 100:.1f} pts vs. random",
          help=f"Random closures of {h.n_5pct} airports left {h.random_lcc_5pct:.1%} on average")
c4.metric(f"Top-{h.top_n} airports shared: busiest vs. bridges",
          f"{h.overlap_degree_betweenness} of {h.top_n}",
          help="Top airports by number of routes that are also top by betweenness")

st.subheader("Answers to the three questions")
st.markdown(f"""
1. **Are the busiest airports the most critical?** Not always. Only
   {h.overlap_degree_betweenness} of the top {h.top_n} airports by number of routes are also in
   the top {h.top_n} by betweenness. Anchorage (ANC) is #{h.anc_betweenness_rank} by betweenness
   with only {h.anc_degree} routes (#{h.anc_degree_rank} by routes).
2. **How much stays connected as top airports close?** After {h.n_5pct} closures (5%) by
   betweenness, {h.btw_lcc_5pct:.1%} of airports can still reach each other and trips are
   {h.btw_eff_5pct:.1%} as efficient as before. Betweenness breaks the network first
   ({h.btw_closures_to_half} closures), then PageRank ({h.pagerank_closures_to_half}) and degree
   ({h.degree_closures_to_half}).
3. **Targeted vs. random?** Targeted closures are far more damaging: {h.n_5pct} random closures
   left {h.random_lcc_5pct:.1%} connected and {h.random_eff_5pct:.1%} efficiency, and after
   {h.max_removals} random closures {h.random_final_mean:.1%} were still connected on average.
""")

curves = figure_path("collapse_curves.png")
if curves:
    st.image(str(curves), caption="Collapse curves: every targeted strategy against 20 random runs "
             "(grey band). Interactive versions come on the Explore pages.")
else:
    st.warning("Figure figures/collapse_curves.png is missing; run `python -m src.plot_simulation`.")
