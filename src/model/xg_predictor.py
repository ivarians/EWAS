"""HierBayesPredictor — wrapper around DixonColesModel for EWAS integration.

Provides the same output interface as ScorePredictor, plus uncertainty
quantification (credible intervals on win/draw/loss probabilities).

Drop-in replacement: accepts the same keyword arguments as ScorePredictor.predict()
and returns all the same keys, with additional posterior fields.
"""

import logging
from typing import Dict, Optional

import numpy as np
import pandas as pd
from scipy.special import gammaln

from config.settings import DATA_DIR, MAX_GOALS, ODDS_WEIGHT
from src.model.hier_bayes import DixonColesModel

logger = logging.getLogger(__name__)

MODEL_PATH = DATA_DIR / "hier_bayes.npz"


class HierBayesPredictor:
    """Predictor using MLE-estimated parameters instead of heuristics.

    Advantages over ScorePredictor:
    - Attack/defense/home-adv/rho estimated from data (not hardcoded)
    - Hierarchical shrinkage for teams with few matches
    - xG target support (less noisy than goals)
    - Posterior uncertainty (credible intervals → adaptive Kelly)
    """

    def __init__(
        self,
        shrinkage: float = 0.1,
        decay_rate: float = 0.003,
        target: str = "goals",
        max_goals: int = MAX_GOALS,
    ):
        self.shrinkage = shrinkage
        self.decay_rate = decay_rate
        self.target = target
        self.max_goals = max_goals
        self._model = DixonColesModel(shrinkage=shrinkage, decay_rate=decay_rate)
        self._calibrator = None
        self._ensemble = None

    # ------------------------------------------------------------------
    # Fit
    # ------------------------------------------------------------------

    def fit(self, matches: pd.DataFrame, target: Optional[str] = None) -> "HierBayesPredictor":
        t = target or self.target
        self._model.fit(matches, target=t)
        return self

    # ------------------------------------------------------------------
    # Predict
    # ------------------------------------------------------------------

    def predict(
        self,
        historical_matches: Optional[pd.DataFrame] = None,
        home_team_id: str = None,
        away_team_id: str = None,
        home_odds: Optional[float] = None,
        draw_odds: Optional[float] = None,
        away_odds: Optional[float] = None,
        n_samples: int = 1000,
        uncertainty: bool = True,
        **kwargs,
    ) -> Dict:
        if not self._model.fitted:
            if historical_matches is not None:
                self.fit(historical_matches)
            else:
                raise RuntimeError("Model not fitted — call fit() first")

        lh, la = self._model.predict_params(home_team_id, away_team_id)
        rho = self._model.rho

        # --- Point-estimate score matrix ---
        goals = np.arange(self.max_goals + 1)
        home_pmf = _poisson_pmf(goals, lh)
        away_pmf = _poisson_pmf(goals, la)
        prob_matrix = np.outer(home_pmf, away_pmf)

        if rho != 0 and self.max_goals >= 1:
            _apply_dc_inplace(prob_matrix, lh, la, rho)

        total_mass = prob_matrix.sum()
        if total_mass > 0:
            prob_matrix /= total_mass

        i_grid, j_grid = np.meshgrid(goals, goals, indexing="ij")
        prob_home_win = float(prob_matrix[i_grid > j_grid].sum())
        prob_draw = float(np.trace(prob_matrix))
        prob_away_win = float(prob_matrix[i_grid < j_grid].sum())
        total_p = prob_home_win + prob_draw + prob_away_win

        # Expected goals from the DC-corrected probability matrix
        expected_home = float((i_grid * prob_matrix).sum())
        expected_away = float((j_grid * prob_matrix).sum())

        # --- Uncertainty via posterior sampling ---
        ci_fields = {}
        lambda_samples = {"lambda_home": None, "lambda_away": None}
        if uncertainty and n_samples > 0:
            lambda_samples = self._model.sample_params(home_team_id, away_team_id, n_samples)
            prob_samples = _compute_prob_samples_vectorized(
                lambda_samples["lambda_home"],
                lambda_samples["lambda_away"],
                self.max_goals,
                rho,
            )
            p05_h, p95_h = np.percentile(prob_samples[:, 0], [5, 95])
            p05_d, p95_d = np.percentile(prob_samples[:, 1], [5, 95])
            p05_a, p95_a = np.percentile(prob_samples[:, 2], [5, 95])
            ci_width = float(np.mean([p95_h - p05_h, p95_d - p05_d, p95_a - p95_a]))
            edge_confidence = float(max(0.0, 1.0 - ci_width * 2))
            ci_fields = {
                "prob_home_win_p05": float(p05_h),
                "prob_home_win_p95": float(p95_h),
                "prob_draw_p05": float(p05_d),
                "prob_draw_p95": float(p95_d),
                "prob_away_win_p05": float(p05_a),
                "prob_away_win_p95": float(p95_a),
                "edge_confidence": edge_confidence,
            }

        # --- Odds blending ---
        if home_odds and draw_odds and away_odds and home_odds > 0 and draw_odds > 0 and away_odds > 0:
            try:
                ip = np.array(_implied_probs(home_odds, draw_odds, away_odds))
                model_p = np.array([prob_home_win, prob_draw, prob_away_win]) / max(total_p, 1e-10)
                entropy = float(-np.sum(model_p * np.log(model_p + 1e-10)))
                market_conf = 1.0 - entropy / np.log(3)
                dyn_w = ODDS_WEIGHT * (0.5 + 0.5 * market_conf)
                blended = (1.0 - dyn_w) * model_p + dyn_w * ip
                blended /= blended.sum()
                prob_home_win, prob_draw, prob_away_win = float(blended[0]), float(blended[1]), float(blended[2])
                total_p = prob_home_win + prob_draw + prob_away_win
            except (ValueError, ZeroDivisionError) as e:
                logger.warning("Odds blending failed: %s", e)

        result_probs = {
            "prob_home_win": prob_home_win / total_p if total_p > 0 else 0.0,
            "prob_draw": prob_draw / total_p if total_p > 0 else 0.0,
            "prob_away_win": prob_away_win / total_p if total_p > 0 else 0.0,
        }

        if self._calibrator is not None:
            result_probs = self._calibrator.transform(result_probs)

        # --- Best score (from model's DC-corrected matrix, pre-odds-blend) ---
        best_idx = np.unravel_index(prob_matrix.argmax(), prob_matrix.shape)
        best_home, best_away = int(best_idx[0]), int(best_idx[1])
        best_prob = float(prob_matrix[best_home, best_away])

        # --- Edge (for model's pick, not just home) ---
        edge = None
        pick = max(
            [("home", result_probs["prob_home_win"], home_odds),
             ("draw", result_probs["prob_draw"], draw_odds),
             ("away", result_probs["prob_away_win"], away_odds)],
            key=lambda x: x[1],
        )
        pick_odds = pick[2]
        if pick_odds and pick_odds > 0:
            edge = float(pick[1] - 1.0 / pick_odds)

        return {
            "home_goals": best_home,
            "away_goals": best_away,
            "probability": best_prob,
            "home_lambda": lh,
            "away_lambda": la,
            "expected_home": expected_home,
            "expected_away": expected_away,
            "rho": rho,
            "pick": pick[0],
            **result_probs,
            "prob_matrix": prob_matrix,
            "lambda_home_samples": lambda_samples["lambda_home"],
            "lambda_away_samples": lambda_samples["lambda_away"],
            "edge": edge,
            **ci_fields,
        }

    # ------------------------------------------------------------------
    # Setters
    # ------------------------------------------------------------------

    def set_calibrator(self, calibrator) -> None:
        self._calibrator = calibrator

    def set_ensemble(self, ensemble) -> None:
        self._ensemble = ensemble

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path=None) -> None:
        self._model.save(path or MODEL_PATH)

    def load(self, path=None) -> bool:
        return self._model.load(path or MODEL_PATH)

    @property
    def fitted(self) -> bool:
        return self._model.fitted

    @property
    def model(self) -> DixonColesModel:
        return self._model


# ---------------------------------------------------------------------------
# Module-level helpers
# ---------------------------------------------------------------------------


def _poisson_pmf(k: np.ndarray, lam: float) -> np.ndarray:
    if lam <= 0:
        return np.where(k == 0, 1.0, 0.0)
    return np.exp(k * np.log(lam) - lam - gammaln(k + 1))


def _apply_dc_inplace(matrix: np.ndarray, lh: float, la: float, rho: float) -> None:
    if matrix.shape[0] < 2:
        return
    matrix[0, 0] *= max(1e-10, 1.0 - lh * la * rho)
    matrix[0, 1] *= 1.0 + lh * rho
    matrix[1, 0] *= 1.0 + la * rho
    matrix[1, 1] *= 1.0 - rho


def _implied_probs(odds_h: float, odds_d: float, odds_a: float):
    raw = [1.0 / odds_h, 1.0 / odds_d, 1.0 / odds_a]
    s = sum(raw)
    return [p / s for p in raw]


def _compute_prob_samples_vectorized(
    lh_samples: np.ndarray,
    la_samples: np.ndarray,
    max_goals: int,
    rho: float,
) -> np.ndarray:
    """Vectorised P(win/draw/loss) for each (lambda_home, lambda_away) sample pair.

    Returns array of shape (n_samples, 3) with columns [P(home_win), P(draw), P(away_win)].
    """
    lh_samples = np.clip(np.asarray(lh_samples, dtype=float), 0.01, 20.0)
    la_samples = np.clip(np.asarray(la_samples, dtype=float), 0.01, 20.0)
    k = np.arange(max_goals + 1)
    glk = gammaln(k + 1)

    pmf_h = np.exp(
        np.log(lh_samples + 1e-10)[:, None] * k[None, :]
        - lh_samples[:, None]
        - glk[None, :]
    )
    pmf_a = np.exp(
        np.log(la_samples + 1e-10)[:, None] * k[None, :]
        - la_samples[:, None]
        - glk[None, :]
    )

    mats = pmf_h[:, :, None] * pmf_a[:, None, :]

    if rho != 0 and max_goals >= 1:
        mats[:, 0, 0] *= np.maximum(1e-10, 1.0 - lh_samples * la_samples * rho)
        mats[:, 0, 1] *= 1.0 + lh_samples * rho
        mats[:, 1, 0] *= 1.0 + la_samples * rho
        mats[:, 1, 1] *= 1.0 - rho

    totals = mats.sum(axis=(1, 2))
    totals = np.maximum(totals, 1e-10)
    mats /= totals[:, None, None]

    i_grid, j_grid = np.meshgrid(k, k, indexing="ij")
    ph = mats[:, i_grid > j_grid].sum(axis=1)
    pd = mats[:, i_grid == j_grid].sum(axis=1)
    pa = mats[:, i_grid < j_grid].sum(axis=1)

    return np.column_stack([ph, pd, pa])
