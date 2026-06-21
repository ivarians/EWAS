"""Ablation study: measure each factor's contribution to prediction quality.

For each factor, runs a backtest with that factor disabled and reports the
delta Brier score vs the full model. Positive delta = factor helps;
negative delta = factor adds noise.
"""
import logging
from typing import Dict, List

import numpy as np
import pandas as pd

from src.model.predictor import ScorePredictor, build_elo_ratings
from src.model.trainer import _outcome_vector, brier_score
from src.utils.helpers import normalize_matches

logger = logging.getLogger(__name__)

# Each entry: (label, kwargs that disable the factor)
FACTORS: List[tuple] = [
    ("ELO",        {"use_elo": False}),
    ("Form",       {"use_form": False}),
    ("Momentum",   {"use_momentum": False}),
    ("H2H",        {"use_h2h": False}),
    ("Injuries",   {"use_injuries": False}),
    ("News",       {"use_news": False}),
    ("ZIP",        {"use_zip": False}),
    ("NegBinom",   {"use_negbinom": False}),
    ("TimDecay",   {"decay_rate": 0.0}),
    ("Fatigue",    {"use_fatigue": False}),
    ("Importance", {"use_importance": False}),
]


def _run_backtest(matches: pd.DataFrame, predictor: ScorePredictor,
                  elo: Dict, window: int) -> float:
    """Return mean Brier score for this predictor over test matches."""
    scores = []
    for i in range(window, len(matches)):
        historical = matches.iloc[:i]
        current = matches.iloc[i]
        pred = predictor.predict(
            historical_matches=historical,
            home_team_id=current["home_team"],
            away_team_id=current["away_team"],
            elo_ratings=elo,
            match_idx=i,
        )
        hg, ag = int(current["home_goals"]), int(current["away_goals"])
        y = _outcome_vector(hg, ag)
        p = np.array([pred["prob_home_win"], pred["prob_draw"], pred["prob_away_win"]])
        scores.append(brier_score(p, y))
    return float(np.mean(scores)) if scores else 1.0


def run_ablation(
    matches: pd.DataFrame,
    window: int = 10,
    factors: List[tuple] = None,
) -> pd.DataFrame:
    """Run ablation study. Returns a DataFrame sorted by impact (most helpful first).

    Columns: factor, baseline_brier, ablated_brier, delta, pct_change, verdict
    """
    matches = normalize_matches(matches)
    elo = build_elo_ratings(matches)

    if factors is None:
        factors = FACTORS

    # Baseline (all factors enabled)
    baseline_pred = ScorePredictor()
    baseline_brier = _run_backtest(matches, baseline_pred, elo, window)
    logger.info("Baseline Brier: %.4f", baseline_brier)

    rows = []
    for label, kwargs in factors:
        ablated_pred = ScorePredictor(**kwargs)
        ablated_brier = _run_backtest(matches, ablated_pred, elo, window)
        delta = ablated_brier - baseline_brier   # positive = removing factor makes it worse → factor helps
        pct = delta / max(baseline_brier, 1e-8) * 100.0
        verdict = "helps" if delta > 0.001 else ("noise" if delta < -0.001 else "neutral")
        logger.info("  %-12s  baseline=%.4f  ablated=%.4f  Δ=%.4f (%+.1f%%)  %s",
                    label, baseline_brier, ablated_brier, delta, pct, verdict)
        rows.append({
            "factor": label,
            "baseline_brier": round(baseline_brier, 4),
            "ablated_brier": round(ablated_brier, 4),
            "delta": round(delta, 4),
            "pct_change": round(pct, 1),
            "verdict": verdict,
        })

    df = pd.DataFrame(rows).sort_values("delta", ascending=False).reset_index(drop=True)
    return df
