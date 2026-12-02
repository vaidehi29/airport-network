# ✈️ Airline Network Resilience Analyzer

**Which airport closures would disrupt global air travel the most?**

This project models the global airline network as a graph, ranks airports by
importance using several centrality measures (including a from-scratch NumPy
PageRank), and simulates airport closures to measure how quickly the network
breaks apart.

> **Status:** 🚧 Weeks 1–2 complete: data, graph, validated PageRank,
> centrality comparison, closure simulation, figures, and the
> [notebook report](notebooks/analysis.ipynb). Week 3 in progress: the
> Streamlit app runs locally: it opens on "Close airports yourself",
> with Overview, Airport rankings, and Closure simulation pages (Days
> 15–17); deployment is next.

**Headline finding (Measured):** closing the 202 airports with the highest
betweenness (about 6% of the network) left fewer than half of all airports
able to reach each other; after 500 random closures, every one of 20 runs
still had at least 75.5% connected.

---

## Table of Contents

- [Overview](#overview)
- [Key Findings](#key-findings)
- [Key Questions](#key-questions)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)
- [Methodology](#methodology)
- [Results](#results)
- [Roadmap](#roadmap)
- [Limitations](#limitations)
- [Data Source](#data-source)

---

## Overview

Airports are nodes and flight routes are edges. Some airports are busy hubs,
while others are quiet but critical bridges between regions. This project
compares different ways of measuring importance and tests what happens to
global connectivity when the most important airports are removed.

Highlights:

- **Custom PageRank** implemented with NumPy power iteration and validated
  against NetworkX.
- **Disruption simulation** comparing random failures with targeted removals.
- **Interactive dashboard** (Streamlit) for exploring rankings and closures
  (Week 3, in progress: three pages done, "close airports yourself" next).

## Key Findings

All Measured; details and figures in [Results](#results) and the
[notebook report](notebooks/analysis.ipynb).

1. **Busy is not the same as critical.** Only 10 of the top 20 airports by
   number of routes are also in the top 20 by betweenness. Anchorage is #3
   by betweenness with just 34 routes (#290 by degree).
2. **Targeted closures break the network fast.** Closing the top 163
   airports by betweenness (5%) left 56.6% of airports connected and 21.9%
   of the network's efficiency; every targeted strategy left under half
   connected within 269 closures.
3. **Random closures barely dent it.** 163 random closures left 92.0%
   connected on average, and no random run fell below 50% within 500
   closures. Targeted closures strand hundreds of small airports: after
   202 betweenness closures, 1,437 open airports were cut off in 881
   separate groups.

## Key Questions

1. Do the busiest airports (by number of routes) match the most *critical*
   airports (by shortest-path betweenness)?
2. How much of the network stays connected as top hubs are removed?
3. Is the network more vulnerable to targeted closures than to random ones?

## Tech Stack

| Purpose | Tools |
|---|---|
| Data wrangling | pandas, NumPy |
| Graph analysis | NetworkX, SciPy (sparse matrices) |
| Visualization | Matplotlib, Plotly |
| App & deployment | Streamlit, Streamlit Community Cloud |
| Testing | pytest |

## Project Structure

```
airport-network/
├── data/
│   ├── raw/              # Original OpenFlights files (not modified, not committed)
│   │   └── MANIFEST.json # Source URL, download date, checksums (committed)
│   └── processed/        # Cleaned data
├── src/
│   ├── pipeline.py       # Run every step below in order
│   ├── download_data.py  # Download raw files and write MANIFEST.json
│   ├── load_data.py      # Parse OpenFlights files (\N -> missing)
│   ├── clean_data.py     # Match airports, drop invalid routes, collapse duplicates
│   ├── build_graph.py    # Construct the airport graph
│   ├── pagerank.py       # From-scratch NumPy/SciPy PageRank
│   ├── run_pagerank.py   # Full-network PageRank, validation, chart
│   ├── centrality.py     # Degree and betweenness rankings, top-20 comparison
│   ├── plot_map.py       # World map of airports sized by importance
│   ├── simulate.py       # Airport-closure simulation and damage measures
│   ├── run_simulation.py # All closure strategies on the full network
│   ├── plot_simulation.py # Collapse curves and disconnection map
│   ├── export_app_data.py # Compact airport + route files for the app
│   ├── app_data.py       # App data loading, consistency checks, headline numbers
│   ├── logging_setup.py  # UTF-8 log output
│   └── config.py         # Parameters (damping, seeds, sample sizes)
├── tests/                # pytest suite (toy graphs and validation)
├── artifacts/            # Precomputed results used by the app
├── figures/              # Saved charts
├── notebooks/
│   └── analysis.ipynb    # Report: question → method → results
├── app.py                # Streamlit dashboard: page setup and navigation
├── app_pages/            # One file per app page, plus shared cached loaders
├── .streamlit/config.toml # App theme (light) and no usage statistics
├── requirements.txt      # Pinned dependency versions
├── requirements-dev.txt  # + pytest, Jupyter kernel and notebook runner
├── pytest.ini
├── CLAUDE.md             # Rules for AI coding agents
└── README.md
```

## Getting Started

Requires Python 3.11.

```bash
# Clone the repository
git clone https://github.com/vaidehi29/airport-network.git
cd airport-network

# Create a virtual environment
python -m venv .venv

# Activate it (pick the line for your shell)
.venv\Scripts\Activate.ps1       # Windows PowerShell
.venv\Scripts\activate.bat       # Windows Command Prompt
source .venv/bin/activate        # macOS / Linux

# Install pinned dependencies: requirements.txt is what the app and the
# pipeline need (and what Streamlit Cloud installs); requirements-dev.txt
# adds pytest and the notebook runner
pip install -r requirements-dev.txt

# Download the raw data and rebuild every generated file
python -m src.pipeline

# Run the tests (includes a checksum check against the manifest)
pytest

# Launch the dashboard (opens on "Close airports yourself"; also Overview, rankings, closure simulation)
streamlit run app.py
```

### How to reproduce the results

`python -m src.pipeline` runs every step in order and stops at the first
error. Each step can also be run on its own:

| Step | Command | Writes |
|---|---|---|
| 1. Download | `python -m src.download_data` | `data/raw/*.dat`, `data/raw/MANIFEST.json` |
| 2. Clean | `python -m src.clean_data` | `data/processed/*_clean.csv`, `artifacts/cleaning_report.json` |
| 3. Build graph | `python -m src.build_graph` | `artifacts/graph_summary.json`, `data/processed/airports_without_routes.csv` |
| 4. PageRank | `python -m src.run_pagerank` | `artifacts/pagerank_*.{csv,json}`, `figures/pagerank_convergence.png` |
| 5. Centrality | `python -m src.centrality` | `artifacts/centrality_*.{csv,json}`, `artifacts/top20_comparison.csv` |
| 6. Map | `python -m src.plot_map` | `figures/importance_map.png`, `figures/importance_map.html` |
| 7. Simulation (~23 min) | `python -m src.run_simulation` | `artifacts/simulation_*.{csv,json}` |

| 8. Simulation figures | `python -m src.plot_simulation` | `figures/collapse_curves.png`, `figures/disconnection_map.png` |
| 9. App data | `python -m src.export_app_data` | `artifacts/app_airports.csv`, `artifacts/app_routes.csv` |

`python -m src.pipeline --skip-simulation` skips step 7 and keeps the
saved simulation results; step 8 still redraws the figures from them.

Raw files are not committed. `data/raw/MANIFEST.json` records their source
URLs and SHA-256 checksums, and `pytest` fails if a re-download differs.

**Reproducibility check (Measured, Day 7):** after deleting all raw and
generated files and running `python -m src.pipeline`, every committed
output was byte-identical except the download timestamp and the PageRank
runtime.

**Reproducibility check (Measured, Day 14):** the same check on the full
project: in a clean copy of the repository, all raw and generated files
were deleted, `python -m src.pipeline` was run (27.5 min, including the
simulation), and the notebook was re-executed. Every artifact, figure, and
notebook result was identical to the committed version; only download
timestamps and runtimes differed.

## Methodology

**Graph construction.** Routes are loaded from OpenFlights, unmatched and
duplicate routes are handled and logged, and the graph is built with
airports as nodes (`python -m src.build_graph`).

- **Two views of one network.** A *directed* graph (edge A→B if any airline
  flies A→B) is used for PageRank, which depends on direction. An
  *undirected* view (edge A–B if either direction is flown) is used for
  degree, betweenness, and connectivity in the closure simulation.
  This loses little: of 18,965 connected airport pairs, 18,144 are flown in
  both directions and only 821 one way (Measured).
- **Unweighted.** Shortest paths count flight legs. The number of operating
  airlines is stored on each edge but does not affect paths.
- **Only airports with at least one route are nodes** (3,264 of 7,698).
  The 4,434 airports with no routes are not discarded: they are saved to
  `data/processed/airports_without_routes.csv` and counted in the summary.
  Keeping them as nodes would make the network look disconnected before any
  closure and add thousands of zero-score airports to PageRank.

**Network before any closures** (Measured, [`artifacts/graph_summary.json`](artifacts/graph_summary.json)):

| | Value |
|---|---:|
| Nodes (airports with routes) | 3,264 |
| Airports without routes (kept separately) | 4,434 |
| Directed edges / undirected edges | 37,109 / 18,965 |
| Airports with inbound but no outbound routes | 16 |
| Separate groups of connected airports | 7 |
| Largest connected group | 3,238 airports (99.2%) |
| Second-largest group | 10 airports |

**Importance measures.**

- **Degree:** number of distinct airports reachable by a direct route
  (undirected view); measures how busy an airport is. It counts
  neighbouring airports, not airlines or flights.
- **Betweenness centrality:** how often an airport lies on shortest paths
  between others; identifies bridges. Computed **exactly** with NetworkX on
  the undirected, unweighted view (path length = flight legs), normalized
  to the share of airport pairs whose shortest paths pass through it. No
  sampling was needed: it takes about 22 s on the full network (Measured,
  `python -m src.centrality`).
- **Ranks** are 1 = most important, with ties broken by airport ID so the
  output is identical on every run. Degree has many ties (median degree
  is 3), so order within a tie carries no meaning.
- **PageRank:** an airport is important if it connects to other important
  airports. Implemented from scratch (`src/pagerank.py`) as power iteration
  on a sparse SciPy transition matrix, run on the directed graph with
  damping 0.85. Airports with no outbound routes (16 in this network)
  spread their score evenly over all airports, as NetworkX does.
  On the full network it converged in **12 rounds** (final L1 change
  2.8 × 10⁻³, below the 3.3 × 10⁻³ threshold) and matches
  `networkx.pagerank` to within **1.7 × 10⁻¹⁸** (Measured,
  `python -m src.run_pagerank`).

  ![PageRank convergence](figures/pagerank_convergence.png)

**Disruption simulation** (`src/simulate.py`). Airports are closed one at
a time on the undirected view, removing all their routes, under four
strategies: random, degree, betweenness, and PageRank (PageRank ranked on
the directed graph). Two damage measures, both divided by the **original**
3,264 airports so closed airports count as cut off:

- **Largest connected component (LCC):** share of the original airports
  still in the biggest connected group. Recorded after every closure. It
  starts at 99.2%, not 100%, because 26 airports are in small separate
  groups before any closure.
- **Global efficiency:** the average over all airport pairs of
  1 ÷ (flights needed), with 0 for pairs that cannot reach each other.
  Example: in a chain A–B–C it is (1 + 1 + ½) ÷ 3 ≈ 0.83, and closing B
  drops it to 0. It stays defined when the network splits, unlike average
  trip length, which would *improve* as the surviving group shrinks.
  Computed exactly with SciPy breadth-first search at regular checkpoints:
  0.2703 for the intact network, in about 1.2 s, matching NetworkX to
  within 10⁻¹¹ (Measured).

Closing orders:

- **Static:** airports ranked once on the intact network and closed in that
  order (all four strategies).
- **Adaptive:** the remaining airports are re-ranked after every closure.
  Used for degree only; adaptive betweenness would take ~22 s per closure.
- **Random:** 20 runs with recorded seeds (42–61); charts show the average
  and the spread.
- Each run closes **500 airports** (15%); efficiency is measured every 10
  closures and exactly at 1%, 5%, and 10% of airports (33, 163, 326).
- Ties are broken by airport ID, so every run is reproducible.

**Streamlit app** (`streamlit run app.py`). The app never runs the
expensive steps; it loads saved results from `artifacts/` and `figures/`:

- **Precomputed:** all rankings (exact betweenness, PageRank), the 24
  closure-simulation runs, and every figure.
- **Live** (the "Close airports yourself" page): the largest connected
  group, global efficiency, and which airports are cut off, after the
  airports a visitor closes, either a preset (top 0–500 by degree,
  betweenness, or PageRank) or up to 50 hand-picked airports. One
  evaluation takes about 0.4–1.3 s on a laptop (Measured, Day 17). Results
  are cached per set of closed airports. The live result for the top 202
  by betweenness equals the saved simulation exactly (49.8% connected,
  1,437 cut off; checked by a test). Next to it, the page shows the saved
  random runs at the same number of closures.
- The network is rebuilt from two small committed files,
  `artifacts/app_airports.csv` and `artifacts/app_routes.csv` (725 KB in
  total), because `data/processed/` is not committed. The app checks that
  all saved files come from the same run, and a missing file shows the
  command that regenerates it instead of an error trace.
- **Deployment** (Streamlit Community Cloud, free tier): the server installs
  only `requirements.txt` and runs `app.py` with Python 3.11. A fresh clone
  of the repository renders every page with no errors, and the whole
  repository is 6.9 MB. Rendering all four pages plus the heaviest live
  case (500 closures) peaked at 285 MB of memory (all Measured, Day 18,
  on a laptop). The live page prints how long each calculation took on the
  server it runs on. Community Cloud's free tier allowed 1 GB per app per
  Streamlit's 2021 announcement, and forum reports now cite about 2.7 GB;
  Streamlit says limits can change (Sourced:
  [Streamlit docs](https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app)).

## Results

📓 **Full report:** [`notebooks/analysis.ipynb`](notebooks/analysis.ipynb):
question → data → method → results → limitations, with every number read
from the saved results and checked against them in its last cell.

> Results will be added once measured. Every number here will be produced by
> code in this repository.

- **Top airports by each metric** (Measured, [`artifacts/top20_comparison.csv`](artifacts/top20_comparison.csv);
  all airports in [`artifacts/centrality_scores.csv`](artifacts/centrality_scores.csv)):

  | # | Degree | Betweenness | PageRank |
  |---:|---|---|---|
  | 1 | AMS | CDG | ATL |
  | 2 | FRA | LAX | ISL |
  | 3 | CDG | ANC | ORD |
  | 4 | ISL | DXB | DEN |
  | 5 | ATL | FRA | DFW |
  | 6 | ORD | AMS | DME |
  | 7 | PEK | PEK | CDG |
  | 8 | MUC | ORD | FRA |
  | 9 | DME | ISL | PEK |
  | 10 | DFW | YYZ | AMS |

- **Where the metrics disagree** (Measured, [`artifacts/centrality_summary.json`](artifacts/centrality_summary.json)):
  - Only **10 of the top 20** airports by degree are also in the top 20
    by betweenness. Degree and PageRank share 14; betweenness and
    PageRank share 13.
  - **Bridge airports** rank in the top 20 by betweenness but not by
    degree. The strongest case is **Anchorage (ANC)**: #3 by betweenness
    with only 34 routes (#290 by degree). Others: LAX (#2 vs. #25),
    YYZ, GRU, NRT, SYD, SEA, BNE (#16 vs. #147), SIN, YUL.
    *Hypothesized:* these airports are the main link between a regional
    network (Alaska, Australia, South America) and the rest of the world.
  - Across all 3,264 airports the rankings are still broadly similar
    (Spearman: degree–betweenness 0.82, degree–PageRank 0.87,
    betweenness–PageRank 0.81). Note that 1,516 airports have zero
    betweenness, and these ties affect the correlation, so the top-20
    overlap is the more informative number.

- **Importance map** (Measured, `python -m src.plot_map`): every airport
  at its location, marker area proportional to its score; the 10 bridge
  airports are orange, outlined, and labelled. Anchorage is one of the
  smallest marked dots on the degree map and one of the largest on the
  betweenness map. An interactive version with all three measures and
  hover details is in [`figures/importance_map.html`](figures/importance_map.html)
  (download and open in a browser).

  ![Airports sized by degree and by betweenness](figures/importance_map.png)
- **Closure simulation** (Measured, `python -m src.run_simulation`;
  [`artifacts/simulation_summary.json`](artifacts/simulation_summary.json)).
  Share of all 3,264 airports still in the largest connected group, and
  global efficiency as % of the intact network (0.2703):

  | Strategy | Closures until under 50% connected | After 33 closed (1%) | After 163 closed (5%) | After 326 closed (10%) |
  |---|---:|---:|---:|---:|
  | Betweenness | **202** | 89.1% / 73.3% | **56.6% / 21.9%** | 19.3% / 4.7% |
  | PageRank | 235 | 92.8% / 78.3% | 64.0% / 24.1% | 18.5% / 2.9% |
  | Degree | 260 | 94.5% / 82.2% | 76.1% / 35.9% | **13.9% / 2.9%** |
  | Degree, re-ranked | 269 | 94.5% / 82.2% | 73.4% / 32.6% | 26.8% / 3.4% |
  | Random (mean of 20; lowest–highest) | never within 500 | 97.7% / 97.0% | 92.0% (89.4–93.7%) / 86.0% | 85.4% (82.3–87.8%) / 74.0% |

  (Each cell: largest group / efficiency.)

  - **Targeted closures are far more damaging than random ones.** Closing
    the top 163 airports by betweenness (5%) left 56.6% of airports
    connected and 21.9% of the intact efficiency; 163 random closures left
    92.0% connected (lowest run 89.4%) and 86.0% efficiency. After 500
    random closures, 78.1% of airports were still connected (75.5–80.7%).
  - **Betweenness does the most damage early; degree catches up later.**
    Betweenness pushes the network under 50% connected first (202 closures)
    and is worst at 1% and 5%, but by 10% closing the busiest airports
    leaves the smallest connected group (13.9% vs. 19.3%).
  - **Re-ranking by degree did not help the attacker** in this range: it
    needed 269 closures to break the network vs. 260 for the static
    order, and left more connected at 10% (26.8% vs. 13.9%), though less
    by 500 closures (2.3% vs. 3.4%). *Hypothesized:* re-ranking spends
    closures on airports that stay well connected locally instead of
    cutting regional links.
- **Collapse curves** (Measured, `python -m src.plot_simulation`). Every
  targeted strategy falls far below the grey band of 20 random runs; the
  dots on the dashed line mark where each strategy first leaves under 50%
  of airports connected.

  ![Collapse curves](figures/collapse_curves.png)

- **Where the damage lands** (Measured): after 202 closures, the point
  where the betweenness strategy first leaves under 50% connected:
  - **Random** (seed 47, the run closest to the median of 20): 90.7% of
    airports still connected; 100 cut off in 65 small groups (largest 9);
    49 left with no routes.
  - **Betweenness:** 49.8% connected; **1,437 cut off in 881 separate
    groups (largest 39); 710 left with no routes at all**, because every
    airport they flew to was closed.
  - So targeted closures do not split the world into a few large regions;
    they strand hundreds of small airports that depended on a handful of
    hubs.

  ![Disconnection map](figures/disconnection_map.png)
- **Headline finding:** closing the 202 airports with the highest
  betweenness (about 6% of the network) left fewer than half of all
  airports able to reach each other; after 500 random closures, every one
  of 20 runs still had at least 75.5% connected (Measured,
  [`artifacts/simulation_summary.json`](artifacts/simulation_summary.json)).
- **PageRank validation:** max difference from NetworkX on the full network
  = 1.7 × 10⁻¹⁸; top 20 airports in identical order (Measured,
  [`artifacts/pagerank_summary.json`](artifacts/pagerank_summary.json))

🔗 **Live app:** TODO (Week 3)

## Roadmap

### Week 1 — Data, graph, and PageRank

- [x] **Day 1:** Set up repo, environment, folder structure, and `CLAUDE.md`; download OpenFlights data and record source and date
- [x] **Day 2:** Write the loader; handle `\N` missing values; log row counts
- [x] **Day 3:** Clean routes; match airports; handle duplicates and codeshares; log dropped rows
- [x] **Day 4:** Build the graph; document directed vs. undirected; write construction tests
- [x] **Day 5:** Implement NumPy PageRank on toy graphs; match NetworkX within tolerance
- [x] **Day 6:** Run PageRank on the full network; record convergence; save convergence plot
- [x] **Day 7:** Buffer — clean code, add docstrings, write edge-case tests

### Week 2 — Analysis, simulation, and report

- [x] **Day 8:** Compute degree and betweenness (exact, no sampling needed); build top-20 comparison table
- [x] **Day 9:** Create world map of airports sized by importance (static PNG + interactive HTML)
- [x] **Day 10:** Write the disruption simulation; test it on toy graphs
- [x] **Day 11:** Run all four removal strategies; save results to `artifacts/`
- [x] **Day 12:** Plot collapse curves and before-and-after disconnection map
- [x] **Day 13:** Write the notebook report with measured findings and limitations
- [x] **Day 14:** Buffer — polish, draft README results, review changes; full rebuild from scratch

### Week 3 — Deployment

- [x] **Days 15–17:** Build Streamlit app on precomputed artifacts
  - [x] **Day 15:** App data files, app skeleton, data checks with clear errors, Overview page
  - [x] **Day 16:** Explore pages: rankings (search, filter, rank-vs-rank scatter), interactive map, interactive collapse curves showing the airport closed at each step
  - [x] **Day 17:** "Close airports yourself" page: live connected group, efficiency, and cut-off map, compared with the random baseline
- [ ] **Days 18–19:** Deploy to Streamlit Community Cloud
- [ ] **Days 20–21:** Finalize README with live link and measured findings

### Possible extension

- [ ] Distance preservers: find the smallest set of routes that keeps key
      trips exactly as short as in the full network

## Limitations

- The OpenFlights route data is a **historical snapshot** and does not
  reflect today's airline network.
- Routes are unweighted by passenger volume or frequency, so a minor route
  counts the same as a major one.
- Betweenness is exact, but the closure simulation does not re-rank by
  betweenness after each closure (too slow), so the betweenness strategy is
  static only. Re-ranking strategies are often more damaging, so the
  measured worst case may understate how fragile the network is
  (Hypothesized).
- Shortest paths count flight legs only, not distance, so a long-haul
  bridge like Anchorage counts the same as a short hop.
- This is an analytical exercise, not operational or safety guidance.

## Data Source

Airport and route data from [OpenFlights](https://openflights.org/data.html).
See the OpenFlights site for license and attribution terms.

Downloaded 2026-11-30 from the OpenFlights GitHub repository; exact URLs and
SHA-256 checksums are in [`data/raw/MANIFEST.json`](data/raw/MANIFEST.json).
This is a **historical snapshot**, not today's airline network.

**Raw data as loaded** (Measured, `python -m src.load_data`, before any cleaning):

| | airports.dat | routes.dat |
|---|---:|---:|
| Rows loaded | 7,698 | 67,663 |
| Missing IATA code | 1,626 | — |
| Missing ICAO code | 1 | — |
| Missing source / destination airport ID | — | 220 / 221 |
| Missing airline ID | — | 479 |
| Codeshare routes | — | 14,597 |

Routes with a missing airport ID are not dropped at load time; how they are
handled is decided and counted in the cleaning step.

**After cleaning** (Measured, `python -m src.clean_data`; full counts in
[`artifacts/cleaning_report.json`](artifacts/cleaning_report.json)):

| Step | Route rows |
|---|---:|
| Loaded | 67,663 |
| Dropped: airport ID not in airports table (112 distinct airports) | 476 |
| Dropped: airport ID missing and code had no unique match | 113 |
| Dropped: route has stops (not a single flight leg) | 11 |
| Dropped: self-loop (origin = destination) | 1 |
| **Kept** | **67,062** |

Route rows with a missing airport ID that *were* matched by IATA/ICAO code:
156 sources, 152 destinations.

Kept rows were collapsed to one row per directed airport pair:

- **37,109 directed pairs** (18,965 if direction is ignored)
- **3,054 pairs listed only as codeshares**: kept, since the flight exists,
  but given 0 operating airlines
- **3,264 airports** have at least one route; 4,434 airports in
  `airports.dat` have none

---

*Built as a data analysis portfolio project.*
