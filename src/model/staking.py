"""Bayesian Kelly criterion — optimal bet sizing under uncertainty.

Standard Kelly uses a point estimate of win probability.  When the model
provides posterior samples, we use a **percentile-based** approach:
compute Kelly at a conservative percentile (default: 25th) of the
posterior probability distribution, not at the mean.

This naturally reduces bet size when uncertainty is high:
    - Tight posterior (confident) → 25th percentile ≈ mean → full Kelly
    - Wide posterior (uncertain)  → 25th percentile << mean → reduced Kelly

The earlier approach (maximising E[log growth] over samples) was
mathematically equivalent to point Kelly because log growth is linear
in p, so Jensen's inequality does not apply.
"""

import logging

import numpy as np

logger = logging.getLogger(__name__)


def bayesian_kelly(
    odds: float,
    prob_samples: np.ndarray,
    max_fraction: float = 0.25,
    percentile: float = 25.0,
) -> float:
    """Kelly fraction using a conservative percentile of the posterior.

    Args:
        odds: Decimal odds (e.g. 2.10 for a $2.10 return on $1 stake).
        prob_samples: 1-D array of posterior win-probability samples.
        max_fraction: Cap on the Kelly fraction (default 25% of bankroll).
        percentile: Percentile of posterior to use (default 25th).
            Lower = more conservative.  50th = median (≈ point Kelly for
            symmetric posteriors).

    Returns:
        Optimal fraction of bankroll to bet, in [0, max_fraction].
    """
    if odds <= 1.0 or len(prob_samples) == 0:
        return 0.0

    prob_samples = np.asarray(prob_samples, dtype=float)
    prob_samples = prob_samples[np.isfinite(prob_samples)]
    if len(prob_samples) == 0:
        return 0.0
    p_conservative = float(np.percentile(prob_samples, percentile))

    if p_conservative <= 0:
        return 0.0

    kelly = (odds * p_conservative - 1) / (odds - 1)
    return max(0.0, min(max_fraction, kelly))


def kelly_point(odds: float, prob: float, max_fraction: float = 0.25) -> float:
    """Standard point-estimate Kelly for comparison."""
    if odds <= 1.0 or prob <= 0:
        return 0.0
    kelly = (odds * prob - 1) / (odds - 1)
    return max(0.0, min(max_fraction, kelly))


def fractional_kelly(
    odds: float,
    prob_samples: np.ndarray,
    fraction: float = 0.5,
    max_fraction: float = 0.25,
) -> float:
    """Fractional Bayesian Kelly — scale down for risk aversion.

    Common fractions: 0.5 (half Kelly), 0.25 (quarter Kelly).
    """
    full = bayesian_kelly(odds, prob_samples, max_fraction=1.0)
    return min(full * fraction, max_fraction)