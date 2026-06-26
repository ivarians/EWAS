"""Corners model — Negative Binomial with team attack/defense rates.

Corners are overdispersed relative to Poisson (variance > mean), so we
use a Negative Binomial with a shared dispersion parameter estimated
from the data.

Model:
    λ_home_corners = base × home_corner_attack × away_corner_defense × home_adv
    λ_away_corners = base × away_corner_attack × home_corner_defense

Total corners = NB(r, p) where r is the dispersion and p = r / (r + λ_total).
"""

import logging
from typing import Dict, Optional

import numpy as np
import pandas as pd
from scipy.stats import nbinom

from src.model.props.base import BasePropModel, PropPrediction

logger = logging.getLogger(__name__)

_BASE_CORNERS = 10.5  # league average total corners per match
_HOME_ADV_CORNERS = 1.15  # home teams get ~15% more corners


class CornersModel(BasePropModel):
    """Corners prop model with Negative Binomial."""

    market_name = "corners"

    def __init__(self, prior_strength: float = 5.0):
        self.prior_strength = prior_strength
        self._fitted = False
        self._team_attack: Dict[str, float] = {}
        self._team_defense: Dict[str, float] = {}
        self._base_rate: float = _BASE_CORNERS
        self._dispersion: float = 10.0  # r parameter; higher = less overdispersed

    def fit(self, matches: pd.DataFrame) -> "CornersModel":
        if len(matches) < 5:
            logger.warning("CornersModel: only %d matches — using defaults", len(matches))
            return self

        has_corners = "home_corners" in matches.columns and "away_corners" in matches.columns
        if not has_corners:
            logger.warning("CornersModel: no corners column — using defaults")
            return self

        hc = pd.to_numeric(matches["home_corners"], errors="coerce").fillna(0)
        ac = pd.to_numeric(matches["away_corners"], errors="coerce").fillna(0)

        teams = set(matches["home_team"].unique()) | set(matches["away_team"].unique())
        league_avg_h = float(hc.mean()) if len(matches) > 0 else _BASE_CORNERS / 2 * _HOME_ADV_CORNERS
        league_avg_a = float(ac.mean()) if len(matches) > 0 else _BASE_CORNERS / 2 / _HOME_ADV_CORNERS
        self._base_rate = league_avg_h + league_avg_a

        for team in teams:
            hm = matches["home_team"] == team
            am = matches["away_team"] == team

            corners_for_h = float(hc[hm].sum())
            corners_for_a = float(ac[am].sum())
            n_h = float(hm.sum())
            n_a = float(am.sum())

            attack = (
                (self.prior_strength * league_avg_h + corners_for_h)
                / (self.prior_strength + n_h)
                + (self.prior_strength * league_avg_a + corners_for_a)
                / (self.prior_strength + n_a)
            ) / 2
            self._team_attack[team] = attack / (self._base_rate / 2)

            corners_against_h = float(ac[hm].sum())
            corners_against_a = float(hc[am].sum())
            defense = (
                (self.prior_strength * league_avg_a + corners_against_h)
                / (self.prior_strength + n_h)
                + (self.prior_strength * league_avg_h + corners_against_a)
                / (self.prior_strength + n_a)
            ) / 2
            self._team_defense[team] = defense / (self._base_rate / 2)

        # Estimate dispersion from residuals
        totals = hc + ac
        mu = float(totals.mean())
        var = float(totals.var())
        if var > mu and mu > 0:
            self._dispersion = float(np.clip(mu ** 2 / (var - mu), 1.0, 100.0))

        self._fitted = True
        logger.info("CornersModel fitted: %d teams, dispersion=%.1f", len(teams), self._dispersion)
        return self

    def _nb_sf(self, k, mu, r):
        """Negative Binomial survival function P(X > k)."""
        if mu <= 0:
            return 0.0
        p = r / (r + mu)
        return float(nbinom.sf(k, r, p))

    def predict(
        self,
        home_team: str,
        away_team: str,
        line: Optional[float] = None,
        **context,
    ) -> PropPrediction:
        base = self._base_rate / 2

        h_attack = self._team_attack.get(home_team, 1.0)
        a_attack = self._team_attack.get(away_team, 1.0)
        h_defense = self._team_defense.get(home_team, 1.0)
        a_defense = self._team_defense.get(away_team, 1.0)

        lam_home = base * h_attack * a_defense * _HOME_ADV_CORNERS
        lam_away = base * a_attack * h_defense / _HOME_ADV_CORNERS
        lam_total = lam_home + lam_away

        if line is not None:
            prob_over = self._nb_sf(line - 1, lam_total, self._dispersion)
            prob_under = 1.0 - prob_over
            selection = "over" if prob_over > prob_under else "under"
            prob = max(prob_over, prob_under)
        else:
            prob_over = None
            prob_under = None
            selection = "total"
            prob = float(lam_total)

        return PropPrediction(
            market="corners",
            selection=selection,
            probability=prob,
            expected_value=float(lam_total),
            line=line,
            prob_over=prob_over,
            prob_under=prob_under,
            confidence=min(1.0, len(self._team_attack) / 20.0) if self._fitted else 0.0,
        )
