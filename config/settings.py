import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(exist_ok=True)

API_KEYS = {
    "football_api": os.getenv("FOOTBALL_API_KEY"),
    # NOTE: news_api is read here for future use, but NewsAnalyzer currently
    # does keyword matching on provided articles — no API call is made yet.
    "news_api": os.getenv("NEWS_API_KEY"),
    "odds_api": os.getenv("ODDS_API_KEY"),
}

CACHE_TTL = 3600

CALIBRATOR_PATH = DATA_DIR / "calibrator.pkl"
ENSEMBLE_PATH = DATA_DIR / "ensemble.pkl"

# Hier-Bayes (Dixon-Coles MLE) model — HIER_DECAY_RATE set after DECAY_RATE below
HIER_SHRINKAGE = 0.1
HIER_TARGET = "goals"
HIER_MODEL_PATH = DATA_DIR / "hier_bayes.npz"
HIER_N_SAMPLES = 1000

# DuckDB storage
DUCKDB_PATH = DATA_DIR / "ewas.duckdb"

# ELO parameters
ELO_BASE_RATING = 1500.0
ELO_K = 20.0
ELO_HOME_ADV = 100.0
ELO_FACTOR_DIVISOR = 5000.0
ELO_FACTOR_MIN = 0.88
ELO_FACTOR_MAX = 1.12
# Adaptive K: decays from 2×ELO_K toward ELO_K over ELO_K_DECAY matches
ELO_K_DECAY = 50

# Bayesian prediction parameters
PRIOR_STRENGTH = 5.0
ODDS_WEIGHT = 0.3
DC_RHO = 0.25
MAX_GOALS = 10
SHOTS_CONVERSION_RATE = 0.30

# Home/Away split — minimum venue matches before using venue-specific rates
MIN_VENUE_MATCHES = 3

# Head-to-head — minimum H2H matches before applying H2H factor
H2H_MIN_MATCHES = 3

# Time decay — exponential rate per day (0 = disabled)
DECAY_RATE = 0.003
HIER_DECAY_RATE = DECAY_RATE

# Index-based EWMA fallback when no date column (assumed days between matches)
EWMA_ASSUMED_DAYS = 7

# Negative Binomial dispersion prior (large r → approaches Poisson)
NEGBINOM_PRIOR_R = 30.0

# Rolling window for league average goals (number of most recent matches)
LA_ROLLING_WINDOW = 76  # ≈2 seasons of a 20-team league

# Fatigue parameters
FATIGUE_SHORT_REST_DAYS = 4   # below this: significant fatigue penalty
FATIGUE_CONGESTION_WINDOW = 14  # days to count recent matches
FATIGUE_CONGESTION_THRESHOLD = 2  # matches beyond this count as congested

# Momentum: number of recent team matches for trend calculation
MOMENTUM_WINDOW = 10

# Odds blending — market concentration for entropy-weighted mode
MARKET_CONCENTRATION = 8.0

# Factor weights (log-domain exponents). lambda = base * prod(factor ** weight).
# All 1.0 reproduces the plain multiplicative model. ELO and form/momentum overlap
# (both encode recent results), so these are exposed for Optuna to shrink the
# redundant ones and remove double-counting of team strength.
WEIGHT_ELO = 1.0
WEIGHT_FORM = 1.0
WEIGHT_MOMENTUM = 1.0
WEIGHT_H2H = 1.0


# League average constants (used in statistics calculations)
LEAGUE_AVG_GOALS_PER_GAME = 1.5
LEAGUE_AVG_CONCEDED_PER_GAME = 1.2

# Statistical thresholds
EPSILON = 1e-6  # Small value to prevent division by zero


def validate_config():
    """Validate configuration parameters on module load."""
    if not (0 < PRIOR_STRENGTH < 100):
        raise ValueError("PRIOR_STRENGTH must be in (0, 100)")
    if not (0 <= DC_RHO <= 1):
        raise ValueError("DC_RHO must be in [0, 1]")
    if not (0 <= DECAY_RATE < 1):
        raise ValueError("DECAY_RATE must be in [0, 1)")
    if not (MAX_GOALS >= 5):
        raise ValueError("MAX_GOALS must be >= 5")
    if not (0 < SHOTS_CONVERSION_RATE < 1):
        raise ValueError("SHOTS_CONVERSION_RATE must be in (0, 1)")
    if not (ELO_BASE_RATING > 0):
        raise ValueError("ELO_BASE_RATING must be positive")
    if not (ELO_K > 0):
        raise ValueError("ELO_K must be positive")
    if not (0 <= ODDS_WEIGHT <= 1):
        raise ValueError("ODDS_WEIGHT must be in [0, 1]")
    if not (MIN_VENUE_MATCHES >= 0):
        raise ValueError("MIN_VENUE_MATCHES must be non-negative")
    if not (H2H_MIN_MATCHES >= 0):
        raise ValueError("H2H_MIN_MATCHES must be non-negative")
    if not (NEGBINOM_PRIOR_R > 0):
        raise ValueError("NEGBINOM_PRIOR_R must be positive")
    if not (LA_ROLLING_WINDOW > 0):
        raise ValueError("LA_ROLLING_WINDOW must be positive")
    if not (FATIGUE_SHORT_REST_DAYS > 0):
        raise ValueError("FATIGUE_SHORT_REST_DAYS must be positive")
    if not (FATIGUE_CONGESTION_WINDOW > 0):
        raise ValueError("FATIGUE_CONGESTION_WINDOW must be positive")
    if not (MOMENTUM_WINDOW > 0):
        raise ValueError("MOMENTUM_WINDOW must be positive")
    if not (MARKET_CONCENTRATION > 0):
        raise ValueError("MARKET_CONCENTRATION must be positive")
    if not (WEIGHT_ELO >= 0):
        raise ValueError("WEIGHT_ELO must be non-negative")
    if not (WEIGHT_FORM >= 0):
        raise ValueError("WEIGHT_FORM must be non-negative")
    if not (WEIGHT_MOMENTUM >= 0):
        raise ValueError("WEIGHT_MOMENTUM must be non-negative")
    if not (WEIGHT_H2H >= 0):
        raise ValueError("WEIGHT_H2H must be non-negative")


# Validate configuration on module import
validate_config()
