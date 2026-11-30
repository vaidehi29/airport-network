"""
COMPONENT : Custom PageRank
PURPOSE   : PageRank implemented from scratch as power iteration on a sparse
            NumPy/SciPy transition matrix, with explicit dangling-node
            handling and convergence reporting.
INPUTS    : networkx.DiGraph (the directed airport graph from src.build_graph);
            damping, tolerance, max iterations (defaults in src.config)
OUTPUTS   : PageRankResult: score per node, iterations, final residual,
            residual history (for the Day 6 convergence plot)
DEPENDS ON: numpy, scipy.sparse, networkx (only to read the graph), src.config
WHY       : A core project goal is to implement PageRank ourselves and
            validate it against networkx.pagerank, not just call a library.

Algorithm (one round of power iteration):

    x_new = d * (P^T x)              flight share
          + d * (sum of x over dangling nodes) / N   dead-end share
          + (1 - d) / N              teleport share

  where P is the row-stochastic transition matrix: P[i, j] = 1 / outdeg(i)
  if there is a route i -> j, else 0. Start from x = 1/N for every node.

Decisions (agreed with the project owner on Day 5):
  1. Dangling nodes (no outbound routes) spread their score evenly over ALL
     nodes, as if the traveller teleports from a dead end. This is the
     networkx default, which makes exact validation possible.
     INTERVIEW: Why handle dangling nodes? Their score has nowhere to go, so
       without this rule total score leaks away each round and no longer
       sums to 1.
  2. Sparse matrix (scipy.sparse CSR): the airport network has 37,109 edges
     among 3,264 nodes, so a dense N x N matrix would be >99% zeros.
  3. Unweighted: every route passes on an equal share, regardless of how many
     airlines fly it (consistent with the unweighted graph from Day 4).

Convergence rule (same as networkx): stop when the L1 change between rounds,
sum(|x_new - x|), is below N * tol. If max_iter rounds pass without that,
raise PageRankNotConverged instead of returning unfinished scores.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Hashable

import networkx as nx
import numpy as np
import scipy.sparse as sp

from src.config import PAGERANK_DAMPING, PAGERANK_MAX_ITER, PAGERANK_TOL


class PageRankNotConverged(RuntimeError):
    """Raised when power iteration does not converge within max_iter rounds."""


@dataclass
class PageRankResult:
    """Scores plus the convergence details CLAUDE.md asks us to record."""

    scores: dict[Hashable, float]
    iterations: int
    residual: float                      # L1 change in the final round
    residual_history: list[float] = field(default_factory=list)
    damping: float = PAGERANK_DAMPING
    tol: float = PAGERANK_TOL


def transition_matrix(G: nx.DiGraph, nodes: list) -> tuple[sp.csr_matrix, np.ndarray]:
    """Build the row-stochastic transition matrix P and a dangling-node mask.

    P[i, j] = 1 / outdeg(i) for each edge i -> j. Rows of dangling nodes are
    all zero; their mass is handled separately in the iteration.
    """
    index = {n: i for i, n in enumerate(nodes)}
    n = len(nodes)
    rows = np.fromiter((index[u] for u, _ in G.edges()), dtype=np.int64, count=G.number_of_edges())
    cols = np.fromiter((index[v] for _, v in G.edges()), dtype=np.int64, count=G.number_of_edges())
    A = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))

    out_degree = np.asarray(A.sum(axis=1)).ravel()
    dangling = out_degree == 0
    inv = np.zeros(n)
    inv[~dangling] = 1.0 / out_degree[~dangling]
    P = sp.diags(inv) @ A          # scale each row by 1/outdeg
    return P.tocsr(), dangling


def pagerank(
    G: nx.DiGraph,
    damping: float = PAGERANK_DAMPING,
    tol: float = PAGERANK_TOL,
    max_iter: int = PAGERANK_MAX_ITER,
) -> PageRankResult:
    """Compute PageRank of every node in G by power iteration.

    Returns scores that sum to 1, the number of rounds used, and the L1
    residual of every round. Raises PageRankNotConverged if the residual does
    not fall below N * tol within max_iter rounds.
    """
    if not 0 <= damping < 1:
        raise ValueError(f"damping must be in [0, 1), got {damping}")
    if not G.is_directed():
        raise TypeError("pagerank expects a directed graph (nx.DiGraph)")

    nodes = list(G.nodes)
    n = len(nodes)
    if n == 0:
        return PageRankResult(scores={}, iterations=0, residual=0.0,
                              damping=damping, tol=tol)

    P, dangling = transition_matrix(G, nodes)
    PT = P.T.tocsr()               # x_new[j] = sum_i P[i, j] * x[i]
    x = np.full(n, 1.0 / n)
    history: list[float] = []

    for iteration in range(1, max_iter + 1):
        x_last = x
        dangling_mass = x_last[dangling].sum()
        x = (damping * (PT @ x_last)
             + damping * dangling_mass / n
             + (1.0 - damping) / n)
        residual = float(np.abs(x - x_last).sum())
        history.append(residual)
        if residual < n * tol:
            return PageRankResult(
                scores=dict(zip(nodes, x.tolist())),
                iterations=iteration,
                residual=residual,
                residual_history=history,
                damping=damping,
                tol=tol,
            )

    raise PageRankNotConverged(
        f"PageRank did not converge in {max_iter} iterations "
        f"(last residual {history[-1]:.3e}, threshold {n * tol:.3e})"
    )
