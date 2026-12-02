"""
COMPONENT : Disruption simulation
PURPOSE   : Close airports one at a time in a chosen order (random, degree,
            betweenness, PageRank; static or adaptive) and measure how the
            network breaks apart after each closure.
INPUTS    : Directed graph G and undirected view U (src.build_graph)
OUTPUTS   : SimulationResult: per-closure LCC table and per-checkpoint
            global-efficiency table (pandas DataFrames)
DEPENDS ON: networkx, numpy, pandas, scipy, src.pagerank, src.config
WHY       : Key questions 2 and 3: how much of the network stays connected
            as top airports close, and is it more vulnerable to targeted
            closures than to random ones?

Decisions (agreed with the project owner on Day 10):
  1. Closures happen on the UNDIRECTED view U (can these airports still
     reach each other?). The PageRank ranking is computed on the directed
     graph G, as on Day 6; closed airports are removed from both.
  2. Two damage measures, both divided by the ORIGINAL airport count N, so
     closed airports count as cut off and closing airports can never make
     the numbers look better:
       - LCC fraction = size of the largest connected group / N.
         Measured after EVERY closure (cheap).
       - Global efficiency = sum over ordered pairs (u, v), u != v, of
         1 / (flights from u to v), divided by N * (N - 1). Unreachable
         pairs and closed airports contribute 0, so it stays defined (no
         inf/NaN) when the network splits. Measured at checkpoints
         (expensive).
     Average trip length inside the LCC is NOT used: as the network
     shatters, the surviving group shrinks and its trips get shorter,
     which would look like an improvement.
     INTERVIEW: Why efficiency rather than average path length? It is
       defined on disconnected graphs and only ever falls as airports close.
  3. STATIC strategies rank airports once on the intact network. ADAPTIVE
     strategies re-rank the remaining airports after every closure.
     Adaptive betweenness is supported but too slow for the full network
     (~22 s per ranking); Day 11 uses adaptive degree only.
  4. Ties in any ranking are broken by airport_id (lower id closes first),
     so every run is reproducible.
  5. Random order: numpy default_rng(seed).permutation of sorted airport
     ids; the same seed always gives the same order.
  6. Efficiency uses scipy.sparse.csgraph breadth-first shortest paths on
     the adjacency matrix (C code) instead of a Python loop over NetworkX;
     tests check it matches networkx.global_efficiency.

Usage (Day 11 adds the full runs):
    from src.simulate import simulate
    result = simulate(G, U, "degree", n_remove=100, checkpoint_every=10)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import networkx as nx
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.csgraph import shortest_path

from src.config import BETWEENNESS_K, BETWEENNESS_SEED
from src.pagerank import pagerank

logger = logging.getLogger(__name__)

STRATEGIES = ("random", "degree", "betweenness", "pagerank")
MODES = ("static", "adaptive")

# Rows of the shortest-path matrix computed at once; bounds memory to
# about CHUNK * N * 8 bytes (~13 MB for the full network).
_EFFICIENCY_CHUNK = 512


# --- Damage measures --------------------------------------------------------

def lcc_fraction(U: nx.Graph, n_original: int) -> float:
    """Largest connected group as a share of the ORIGINAL airport count."""
    if n_original <= 0:
        raise ValueError("n_original must be positive")
    if U.number_of_nodes() == 0:
        return 0.0
    return max(len(c) for c in nx.connected_components(U)) / n_original


def global_efficiency(
    U: nx.Graph,
    n_original: int,
    sources: int | None = None,
    seed: int | None = None,
) -> float:
    """Mean of 1/(flights needed) over all ordered pairs of the ORIGINAL airports.

    Pairs that cannot reach each other, and pairs involving a closed
    airport, contribute 0. With n_original == U.number_of_nodes() this
    equals networkx.global_efficiency(U).

    sources=None is exact. An integer samples that many trip origins
    uniformly from the open airports and scales up the sum.
    APPROX: sampled efficiency is an estimate and must be labelled.
    """
    if n_original < 2:
        raise ValueError("need at least 2 original airports")
    nodes = list(U.nodes())
    n = len(nodes)
    if n < 2:
        return 0.0

    A = nx.to_scipy_sparse_array(U, nodelist=nodes, format="csr", dtype=np.int8)
    A = sp.csr_matrix(A)  # csgraph expects the matrix interface

    if sources is None or sources >= n:
        origins = np.arange(n)
    else:
        origins = np.sort(np.random.default_rng(seed).choice(n, size=sources, replace=False))

    total = 0.0
    for start in range(0, len(origins), _EFFICIENCY_CHUNK):
        idx = origins[start:start + _EFFICIENCY_CHUNK]
        dist = shortest_path(A, directed=False, unweighted=True, indices=idx)
        # dist is inf for unreachable pairs and 0 on the diagonal: both add 0.
        with np.errstate(divide="ignore"):
            inv = 1.0 / dist
        inv[~np.isfinite(inv)] = 0.0
        total += float(inv.sum())

    total *= n / len(origins)           # scale up if origins were sampled
    return total / (n_original * (n_original - 1))


# --- Closing orders ---------------------------------------------------------

def airport_scores(G: nx.DiGraph, U: nx.Graph, strategy: str) -> dict:
    """Importance scores of the airports currently open, for one strategy."""
    if strategy == "degree":
        return dict(U.degree())
    if strategy == "betweenness":
        # k cannot exceed the airports still open (adaptive runs shrink U).
        k = None if BETWEENNESS_K is None else min(BETWEENNESS_K, U.number_of_nodes())
        return nx.betweenness_centrality(U, k=k, normalized=True,
                                         seed=BETWEENNESS_SEED)
    if strategy == "pagerank":
        return pagerank(G).scores
    raise ValueError(f"no scores for strategy {strategy!r}")


def order_by_score(scores: dict) -> list:
    """Highest score first; ties broken by airport id (lower first)."""
    return [n for n, _ in sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))]


def random_order(nodes, seed: int) -> list:
    """Reproducible random permutation of the airport ids."""
    ids = sorted(nodes)
    perm = np.random.default_rng(seed).permutation(len(ids))
    return [ids[i] for i in perm]


def static_order(G: nx.DiGraph, U: nx.Graph, strategy: str, seed: int | None = None) -> list:
    """Full closing order, ranked once on the intact network."""
    if strategy == "random":
        if seed is None:
            raise ValueError("random strategy needs a seed")
        return random_order(U.nodes(), seed)
    return order_by_score(airport_scores(G, U, strategy))


# --- Simulation -------------------------------------------------------------

@dataclass
class SimulationResult:
    strategy: str
    mode: str
    seed: int | None
    n_original: int
    # One row per step (0 = before any closure): n_removed, removed_id,
    # lcc_fraction, components.
    steps: pd.DataFrame
    # One row per checkpoint: n_removed, efficiency.
    efficiency: pd.DataFrame
    efficiency_sources: int | None = None
    params: dict = field(default_factory=dict)


def simulate(
    G: nx.DiGraph,
    U: nx.Graph,
    strategy: str,
    n_remove: int,
    checkpoint_every: int,
    mode: str = "static",
    seed: int | None = None,
    efficiency_sources: int | None = None,
    efficiency_seed: int | None = None,
    extra_checkpoints=(),
) -> SimulationResult:
    """Close `n_remove` airports in order and record the damage.

    The input graphs are not modified (copies are used). LCC is recorded
    after every closure; efficiency at step 0, every `checkpoint_every`
    closures, at the final step, and at any `extra_checkpoints` (closure
    counts, e.g. 1% of the airports, that are not multiples of the spacing).
    """
    if strategy not in STRATEGIES:
        raise ValueError(f"unknown strategy {strategy!r}; use one of {STRATEGIES}")
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}; use one of {MODES}")
    if strategy == "random" and mode == "adaptive":
        raise ValueError("random closures have no adaptive version")
    if set(G.nodes()) != set(U.nodes()):
        raise ValueError("G and U must contain the same airports")
    n_original = U.number_of_nodes()
    if not 0 <= n_remove <= n_original:
        raise ValueError(f"n_remove must be between 0 and {n_original}")
    if checkpoint_every < 1:
        raise ValueError("checkpoint_every must be at least 1")
    extra = {int(c) for c in extra_checkpoints if 0 < int(c) <= n_remove}

    G = G.copy()
    U = U.copy()
    order = static_order(G, U, strategy, seed) if mode == "static" else None

    def eff() -> float:
        return global_efficiency(U, n_original, efficiency_sources, efficiency_seed)

    steps = [{"n_removed": 0, "removed_id": None,
              "lcc_fraction": lcc_fraction(U, n_original),
              "components": nx.number_connected_components(U)}]
    efficiency = [{"n_removed": 0, "efficiency": eff()}]

    for i in range(1, n_remove + 1):
        if mode == "static":
            victim = order[i - 1]
        else:
            victim = order_by_score(airport_scores(G, U, strategy))[0]
        U.remove_node(victim)
        G.remove_node(victim)
        steps.append({"n_removed": i, "removed_id": victim,
                      "lcc_fraction": lcc_fraction(U, n_original),
                      "components": nx.number_connected_components(U)})
        if i % checkpoint_every == 0 or i == n_remove or i in extra:
            efficiency.append({"n_removed": i, "efficiency": eff()})

    steps_df = pd.DataFrame(steps)
    steps_df["removed_id"] = steps_df["removed_id"].astype("Int64")
    return SimulationResult(
        strategy=strategy, mode=mode, seed=seed, n_original=n_original,
        steps=steps_df,
        efficiency=pd.DataFrame(efficiency).drop_duplicates("n_removed"),
        efficiency_sources=efficiency_sources,
        params={"n_remove": n_remove, "checkpoint_every": checkpoint_every,
                "efficiency_seed": efficiency_seed if efficiency_sources else None},
    )
