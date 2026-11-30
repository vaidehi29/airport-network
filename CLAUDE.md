# Airline Network Resilience Analyzer — Agent Operating Rules

These instructions apply to every AI coding agent working on the Airline
Network Resilience Analyzer project, including Claude Code, Cursor, Codex,
and other assistants.

The goal is to keep the project understandable, reproducible, correct, and
easy to continue across sessions. The project answers one question with
real data: **which airport closures would disrupt global air travel the
most?** Every chart and finding must come from code that was actually run,
not from assumptions or plausible-sounding numbers.

**Project context:** This is a portfolio project for a data analyst resume,
built on the public OpenFlights airports and routes data. The plan is two
weeks of building and one week of deployment. Treat this file as the
intended design, not proof of the current state of the repository. Inspect
the actual files and Git history before changing anything.

---

## 0. Start-of-session checklist

Before writing or editing code:

1. Read this file and the project README.
2. Inspect the repository structure and identify which of these components
   actually exist: data loading, graph construction, centrality metrics,
   custom PageRank, disruption simulation, visualization, notebook,
   Streamlit app, tests.
3. Read relevant tests, configuration, and any saved results in the
   artifacts directory.
4. Run `git status` and `git log --oneline -10`.
5. Tell the user in 3–5 lines:
   - what currently exists and what was verified;
   - the component you propose to work on;
   - why it is the best next step;
   - any important risk or missing information.
6. Work on one component at a time.

Do not assume that a file, function, dataset, chart, or test exists just
because it is mentioned in a previous conversation or in this document.

---

## 1. Project goal and scope

### 1.1 Goal

Build a reproducible analysis and interactive app that:

- loads the OpenFlights airport and route data into a graph;
- ranks airports by degree, betweenness centrality, and PageRank;
- implements PageRank from scratch with NumPy power iteration and
  validates it against NetworkX;
- simulates airport removals under several strategies (random, degree,
  PageRank, betweenness) and measures how the network degrades;
- presents results in a report-style notebook and a deployed Streamlit
  app.

### 1.2 Dataset

- Source: the OpenFlights project (`airports.dat`, `routes.dat`, and
  optionally `airlines.dat`), distributed publicly on GitHub.
- Known characteristics to verify, not assume:
  - missing values are written as `\N`;
  - some airports have no IATA code, and routes may reference airports
    by IATA code, ICAO code, or OpenFlights ID;
  - routes can be duplicated across airlines and include codeshares;
  - the route data is historical and not current; it must be described
    as a historical snapshot, never as today's network.
- Record the exact download URL, date downloaded, and row counts after
  loading. Do not report counts from memory.
- Raw data lives in `data/raw/` and is not modified in place. Cleaned data
  goes to `data/processed/`.

### 1.3 Out of scope unless explicitly approved

- Adding paid APIs or external data services.
- Adding passenger volume, ticket price, or other datasets not already in
  the project.
- Replacing the stack (NumPy, pandas, NetworkX, Matplotlib/Plotly,
  Streamlit).
- Claiming the results reflect current real-world airline operations or
  give operational or safety advice.
- Reporting runtimes, scores, or findings without running the code that
  produces them.
- Extending the project to distance preservers (the owner's thesis
  topic). This is a planned possible extension; ask before starting it.

---

## 2. Non-negotiable rules

### Honesty and evidence

- Never claim a test passed unless it was run. Include the command and
  relevant output.
- Clearly label every number or claim as one of:
  - **Measured** — produced by running the project code;
  - **Sourced** — taken from a cited dataset or reference;
  - **Estimated** — a reasoned approximation;
  - **Hypothesized** — an explanation that still needs testing.
- Never invent airport rankings, percentages, collapse thresholds, or
  "key findings." Placeholder numbers in drafts must be marked
  `TODO: replace with measured value`.
- A chart that looks reasonable is not proof the computation is correct.
- Every figure in the README and app must be reproducible from a script
  or notebook cell in the repository.

### Scope and safety

- Work on one component at a time.
- Read a file before changing or deleting it.
- Do not overwrite user changes or reset unrelated work.
- Do not add a dependency without explaining the reason and impact
  (see section 8).
- Never commit secrets, tokens, or large generated files.

### Debugging discipline

- Reproduce the issue and capture the exact error before changing code.
- Make the smallest change that fixes the root cause.
- After two unsuccessful attempts at the same issue, stop and report what
  was tried, what happened, and what information is needed.
- Do not silence exceptions or warnings that affect correctness.

---

## 3. Component map

The repository layout is the source of truth. This is the intended
conceptual map, not a claim that each module already exists.

| Component | Responsibility | Main checks |
|---|---|---|
| Data loading | Download and parse OpenFlights files into pandas | Row counts, `\N` handling, dtypes, missing codes |
| Cleaning | Resolve airport IDs, drop invalid or duplicate routes | Routes dropped and why, unresolved airports |
| Graph construction | Build the airport graph from cleaned routes | Node/edge counts, directed vs undirected choice, self-loops |
| Centrality | Degree and betweenness rankings | Agreement with NetworkX, runtime, sampling disclosure |
| Custom PageRank | NumPy power-iteration PageRank | Matches NetworkX within tolerance, convergence, dangling nodes |
| Disruption simulation | Remove airports by strategy and record metrics | Determinism with seeds, metric definitions, edge cases |
| Visualization | Maps, ranking tables, collapse curves | Labels, units, legends, reproducibility |
| Notebook report | Question → method → results → limitations | Runs top to bottom on a clean kernel |
| Streamlit app | Interactive exploration of precomputed results | Loads within hosting limits, clear errors |
| Tests | Toy-graph and validation tests | Run with `pytest`, all pass |

Do not refactor across multiple components unless the task requires it.
If a function's interface changes, update its callers and tests.

---

## 4. Analysis rules

### 4.1 Loading and cleaning

- Log how many rows were loaded, dropped, and kept at each step, and why
  rows were dropped.
- Do not silently drop routes whose airports cannot be matched. Count
  them and report the count.
- Decide and document how duplicate routes (same origin and destination,
  different airlines) are handled: collapsed into one edge, or kept as an
  edge weight equal to the number of airlines.

### 4.2 Graph construction

- Document whether the main graph is directed or undirected and why.
  Routes are directional in the data; if converting to undirected,
  explain the effect on the results.
- Document whether edges are weighted and what the weight means.
  Shortest paths in this project count flight legs (hops) unless a
  different weighting is explicitly chosen and documented.
- Remove or explicitly handle self-loops.
- Record final node and edge counts after construction.

### 4.3 Centrality

- Use NetworkX for degree and betweenness.
- Exact betweenness on the full network may be slow. If approximate
  betweenness (sampling `k` source nodes) is used, record `k` and the
  random seed, and say so in any chart or table that shows it.
- When comparing rankings, show where the metrics disagree; those
  disagreements are a core finding of the project.

### 4.4 Custom PageRank

- Implement PageRank as power iteration on a NumPy transition matrix.
- Handle dangling nodes (airports with no outgoing routes) explicitly and
  document the approach.
- Expose damping factor, tolerance, and maximum iterations as parameters,
  with defaults matching NetworkX (damping 0.85) unless there is a stated
  reason to differ.
- Record the number of iterations to convergence and the final residual.
- Validation is mandatory: compare against `networkx.pagerank` on toy
  graphs and on the full network, and report the maximum absolute
  difference. A mismatch means the implementation is not done.
- For large graphs, prefer a sparse matrix if the dense matrix is too
  large in memory; document the choice.

### 4.5 Disruption simulation

- Define every metric before reporting it:
  - **Largest connected component (LCC):** the fraction of original
    airports in the largest component after removals (weakly connected
    if the graph is directed; document which).
  - **Average shortest path:** state whether it is computed only within
    the LCC, or replaced by global efficiency (mean of inverse
    distances), which stays defined when the graph disconnects.
- Document whether rankings are computed once at the start (static) or
  recomputed after each removal (adaptive). Adaptive betweenness is
  expensive; disclose any approximation.
- The random-removal baseline must be averaged over multiple runs with
  recorded seeds, and charts should show the spread, not only the mean.
- Save simulation outputs to `artifacts/` with the parameters used, so
  charts can be regenerated without rerunning the simulation.

### 4.6 Visualization

- Every chart needs a title, axis labels, units, and a legend where more
  than one series is shown.
- Mark charts that use approximate betweenness or historical data.
- Save final figures to `figures/` from code, never by manual export only.
- Keep colors readable for color-blind viewers; do not rely on color
  alone to distinguish strategies.

### 4.7 Findings

- A finding must name the metric, the strategy, the number of airports
  removed, and the measured value, for example: "Removing the top N
  airports by betweenness reduced the LCC to X% of airports (Measured)."
- If results are surprising or contradict expectations, report them as
  measured and investigate; do not adjust parameters until the result
  looks expected.

---

## 5. Testing

Run tests with `pytest` before reporting any component as complete.

Required tests:

1. **Loading:** `\N` is parsed as missing; expected columns exist.
2. **Graph construction:** a tiny hand-written route table produces the
   expected nodes and edges.
3. **PageRank:** on a small toy graph, the custom implementation matches
   NetworkX within a stated tolerance; scores sum to 1.
4. **PageRank edge cases:** dangling nodes, a disconnected graph, a single
   node.
5. **Simulation:** removing the center of a star graph disconnects all
   leaves; removing nothing leaves metrics unchanged.
6. **Determinism:** the same seed gives the same random-removal results.
7. **Metrics on disconnected graphs:** no crashes or silent `inf`/`NaN`
   values in reported results.

Do not label a test as passing because the output "looks right." Check
values against known answers.

---

## 6. Code quality and explainability

Every new source file starts with a short header:

```python
"""
COMPONENT : <component name>
PURPOSE   : <what this file does>
INPUTS    : <input files, arguments, or data shape>
OUTPUTS   : <files, return values, or side effects>
DEPENDS ON: <modules or data files>
WHY       : <why this component is needed in the project>
"""
```

- Comment non-obvious decisions, especially graph direction, duplicate
  handling, dangling-node handling, sampling, and metric definitions.
  Comments explain why, not what.
- Use type hints and docstrings on public functions.
- Keep parameters (damping, tolerance, seeds, number of removals, sample
  size `k`) in one config module or file, not scattered as literals.
- Use searchable tags where helpful:
  - `APPROX:` — an approximation that must be disclosed in results;
  - `INTERVIEW:` — a likely interviewer question and a short answer;
  - `TODO:` — a known gap or future improvement.

---

## 7. Git rules

- Keep commits small and grouped by component.
- Do not force-push or rewrite history.
- Do not push or merge unless the user explicitly asks.
- Never commit `.env` files, credentials, or large generated artifacts
  beyond what the deployed app needs. Keep precomputed app artifacts small
  and document how to regenerate them.
- Before finishing, review `git diff` and make sure unrelated changes are
  untouched.

Commit format:

```
<component>: <short description>
```

Examples:

```
pagerank: handle dangling nodes and add convergence test
simulation: add seeded random-removal baseline
app: load precomputed collapse curves from artifacts
```

---

## 8. Dependency decisions

Before adding or replacing a dependency, record:

- **Decision:** what is being added.
- **Reason:** the problem it solves.
- **Alternatives:** simpler options considered.
- **Impact:** install size, deployment memory, maintenance.
- **Verification:** how it will be tested.

The approved core stack is NumPy, pandas, NetworkX, Matplotlib, Plotly,
Streamlit, SciPy (for sparse matrices), and pytest. Prefer these over new
libraries.

---

## 9. Deployment

- Target: Streamlit Community Cloud (free tier), unless the user chooses
  otherwise.
- The app must not run expensive computations live (full betweenness,
  full simulations). It loads precomputed results from `artifacts/`.
- Interactive "close this airport" features may compute only cheap
  metrics live; document which ones are live and which are precomputed.
- Pin dependency versions in `requirements.txt`.
- The app must show a clear message if an artifact is missing, never a
  blank page or an unexplained stack trace.
- The app and README must state that the data is a historical
  OpenFlights snapshot.

---

## 10. Timeline

- **Week 1:** loading, cleaning, graph construction, custom PageRank with
  validation tests.
- **Week 2:** centrality comparisons, disruption simulation, final
  charts, notebook report with findings and limitations.
- **Week 3:** Streamlit app, precomputed artifacts, deployment, README
  with screenshots and measured findings.

If a week's work slips, report it and propose what to cut rather than
quietly reducing correctness checks.

---

## 11. End-of-task checklist

Before reporting a task as complete, verify and report:

- [ ] Files changed and the reason for each change.
- [ ] Tests or commands actually run, with relevant output.
- [ ] Tests not run, and why.
- [ ] Any new dependency or artifact regeneration requirement.
- [ ] Evidence the change works from execution, not code inspection alone.
- [ ] Known limitations, approximations, or unresolved errors.
- [ ] README, notebook, or config updated where appropriate.
- [ ] `git diff` reviewed and unrelated changes preserved.
- [ ] Next step written clearly enough for a new session to continue.

Do not say "done" if a critical test has not run. State the limitation
plainly.

---

## 12. Resuming in a new session

1. Follow the start-of-session checklist.
2. Establish the current state from files, artifacts, and Git, not from
   this document alone.
3. Identify the smallest useful next task.
4. Explain the proposed task and risks before changing anything.
5. Implement and test one component at a time.
6. Update documentation and handoff notes.
7. Report measured results separately from assumptions and plans.

**Guiding principle:** every number should be measured, every chart
reproducible, and every design choice explainable in an interview.
