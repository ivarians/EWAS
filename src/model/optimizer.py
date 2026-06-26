import logging
from typing import Dict

import numpy as np
import pandas as pd

from src.model.predictor import ScorePredictor, build_elo_ratings

logger = logging.getLogger(__name__)


def optimize_hyperparameters(
    matches: pd.DataFrame,
    n_trials: int = 50,
    window: int = 10,
    ensemble=None,
) -> Dict:
    """Tune prior_strength, dc_rho, decay_rate, factor weights, and ensemble
    blend_weight via Optuna minimising Brier score.

    If *ensemble* is a fitted XGBEnsemble, blend_weight is tuned in [0, 0.5]
    and the ensemble is used during the walk-forward evaluation.  Otherwise
    blend_weight is skipped.

    Returns best params dict, or {} if optuna is not installed.
    """
    try:
        import optuna
        optuna.logging.set_verbosity(optuna.logging.WARNING)
    except ImportError:
        logger.error("optuna not installed — run: pip install optuna")
        return {}

    elo = build_elo_ratings(matches)
    has_ensemble = ensemble is not None and getattr(ensemble, "_fitted", False)
    _original_blend_weight = getattr(ensemble, "blend_weight", None) if has_ensemble else None

    def objective(trial):
        prior = trial.suggest_float("prior_strength", 1.0, 20.0)
        rho = trial.suggest_float("dc_rho", 0.0, 0.5)
        decay = trial.suggest_float("decay_rate", 0.0, 0.015)
        use_zip = trial.suggest_categorical("use_zip", [True, False])
        # Factor weights: [0,1] lets Optuna shrink redundant strength signals.
        # ELO is the primary signal; form/momentum overlap with it.
        w_elo = trial.suggest_float("weight_elo", 0.0, 1.0)
        w_form = trial.suggest_float("weight_form", 0.0, 1.0)
        w_mom = trial.suggest_float("weight_momentum", 0.0, 1.0)
        w_h2h = trial.suggest_float("weight_h2h", 0.0, 1.0)

        # Ensemble blend_weight: only tuned when a fitted ensemble is available
        if has_ensemble:
            blend_weight = trial.suggest_float("blend_weight", 0.0, 0.5)
            ensemble.blend_weight = blend_weight

        predictor = ScorePredictor(
            prior_strength=prior,
            dc_rho=rho,
            decay_rate=decay,
            use_zip=use_zip,
            weight_elo=w_elo,
            weight_form=w_form,
            weight_momentum=w_mom,
            weight_h2h=w_h2h,
        )
        if has_ensemble:
            predictor.set_ensemble(ensemble)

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

            hg, ag = current["home_goals"], current["away_goals"]
            if hg > ag:
                actual = np.array([1.0, 0.0, 0.0])
            elif hg == ag:
                actual = np.array([0.0, 1.0, 0.0])
            else:
                actual = np.array([0.0, 0.0, 1.0])

            p = np.array([pred["prob_home_win"], pred["prob_draw"], pred["prob_away_win"]])
            scores.append(float(np.sum((p - actual) ** 2)))

        return float(np.mean(scores)) if scores else 1.0

    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

    if has_ensemble and _original_blend_weight is not None:
        ensemble.blend_weight = _original_blend_weight

    best = study.best_params
    best["best_brier"] = study.best_value
    logger.info("Optimization complete: %s", best)
    return best
