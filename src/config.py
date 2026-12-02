"""
COMPONENT : Configuration
PURPOSE   : Single place for paths, data sources, and analysis parameters.
INPUTS    : None
OUTPUTS   : Module-level constants imported by other modules
DEPENDS ON: Nothing (standard library only)
WHY       : CLAUDE.md requires parameters (damping, seeds, sample sizes) to live
            in one config module instead of being scattered as literals.
"""

from pathlib import Path

# --- Paths -----------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
FIGURES_DIR = PROJECT_ROOT / "figures"
MANIFEST_PATH = RAW_DIR / "MANIFEST.json"

# --- Data source -----------------------------------------------------------
# OpenFlights data is maintained on GitHub. The route data is a historical
# snapshot (see https://openflights.org/data.html for its last-update date),
# so it must never be described as today's network.
OPENFLIGHTS_BASE_URL = (
    "https://raw.githubusercontent.com/jpatokal/openflights/master/data"
)
RAW_FILES = ["airports.dat", "routes.dat"]

# --- Analysis parameters (filled in as components are built) ---------------
RANDOM_SEED = 42

# PageRank defaults match networkx.pagerank (used on Day 5).
PAGERANK_DAMPING = 0.85
PAGERANK_TOL = 1e-6
PAGERANK_MAX_ITER = 100

# Validation of the custom PageRank against networkx.pagerank (Days 5-6):
# maximum allowed absolute score difference, and how many top-ranked airports
# must appear in the same order.
PAGERANK_VALIDATION_ATOL = 1e-8
PAGERANK_VALIDATION_TOP_K = 20

# Centrality comparison (Day 8).
# Number of top airports shown per metric in the comparison table.
CENTRALITY_TOP_N = 20
# Betweenness sample size: None = exact (every airport is a path source).
# Exact took ~22 s on the full network on Day 8 (Measured), so no sampling
# is needed. If set to an integer k, betweenness is approximated from k
# sampled sources with BETWEENNESS_SEED, and outputs must say so (APPROX).
BETWEENNESS_K = None
BETWEENNESS_SEED = RANDOM_SEED

# Disruption simulation (Days 10-11).
# Random-removal baseline: SIM_RANDOM_RUNS runs with seeds
# SIM_RANDOM_BASE_SEED, SIM_RANDOM_BASE_SEED + 1, ...
SIM_RANDOM_RUNS = 20
SIM_RANDOM_BASE_SEED = RANDOM_SEED
# Global efficiency source sample: None = exact (every airport is a trip
# origin). Exact took ~1.2 s on the intact full network on Day 10
# (Measured), so no sampling is needed. If set to an integer, efficiency is estimated from that many
# sampled origins per checkpoint (APPROX), seeded by SIM_EFFICIENCY_SEED.
SIM_EFFICIENCY_SOURCES = None
SIM_EFFICIENCY_SEED = RANDOM_SEED
# TODO: set on Day 11 from the measured runtime and how fast the network breaks.
SIM_MAX_REMOVALS = None          # number of airports closed per run
SIM_CHECKPOINT_EVERY = None      # efficiency measured every this many closures
