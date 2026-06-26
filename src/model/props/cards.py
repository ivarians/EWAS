"""Yellow cards model — Poisson with referee and team aggression rates.

Model:
    λ_home_cards = base × referee_aggression × home_card_rate × away_provocation
    λ_away_cards = base × referee_aggression × away_card_rate × home_provocation

Total cards = λ_home + λ_away → Poisson CDF for over/under line.

Referee aggression and team rates are estimated via Bayesian shrinkage
(Gamma prior) to handle teams with few matches.
"""

import logging
from typing import Dict, Optional

import pandas as pd
from scipy.stats import poisson

from src.model.props.base import BasePropModel, PropPrediction

logger = logging.getLogger(__name__)

_BASE_CARDS = 3.5  # league average total cards per match


class CardsModel(BasePropModel):
    """Yellow cards prop model with referee and team aggression."""

    market_name = "cards"

    def __init__(self, prior_strength: float = 5.0):
        self.prior_strength = prior_strength
        self._fitted = False
        self._team_card_rate: Dict[str, float] = {}
        self._team_provocation: Dict[str, float] = {}
        self._referee_aggression: Dict[str, float] = {}
        self._base_rate: float = _BASE_CARDS

    def fit(self, matches: pd.DataFrame) -> "CardsModel":
        """Estimate team card rates and referee aggression from history.

        Expects columns: home_team, away_team, home_cards, away_cards,
        and optionally referee.
        """
        if len(matches) < 5:
            logger.warning("CardsModel: only %d matches — using defaults", len(matches))
            return self

        has_cards = "home_cards" in matches.columns and "away_cards" in matches.columns
        if not has_cards:
            logger.warning("CardsModel: no cards column — using defaults")
            return self

        hc = pd.to_numeric(matches["home_cards"], errors="coerce").fillna(0)
        ac = pd.to_numeric(matches["away_cards"], errors="coerce").fillna(0)

        teams = set(matches["home_team"].unique()) | set(matches["away_team"].unique())
        league_avg = float((hc.mean() + ac.mean()) / 2) if len(matches) > 0 else _BASE_CARDS / 2
        self._base_rate = league_avg * 2

        for team in teams:
            hm = matches["home_team"] == team
            am = matches["away_team"] == team

            cards_as_home = float(hc[hm].sum())
            cards_as_away = float(ac[am].sum())
            n_home = float(hm.sum())
            n_away = float(am.sum())

            # Bayesian shrinkage toward league average
            rate_h = (self.prior_strength * league_avg + cards_as_home) / (self.prior_strength + n_home)
            rate_a = (self.prior_strength * league_avg + cards_as_away) / (self.prior_strength + n_away)
            self._team_card_rate[team] = (rate_h + rate_a) / 2

            # Provocation: how many cards the opponent gets against this team
            opp_cards_vs_h = float(ac[hm].sum())
            opp_cards_vs_a = float(hc[am].sum())
            self._team_provocation[team] = (
                (self.prior_strength * league_avg + opp_cards_vs_h + opp_cards_vs_a)
                / (self.prior_strength + n_home + n_away)
            )

        if "referee" in matches.columns:
            ref_counts = matches["referee"].fillna("unknown").value_counts()
            for ref in ref_counts.index:
                ref_matches = matches[matches["referee"].fillna("unknown") == ref]
                ref_total = float(
                    pd.to_numeric(ref_matches["home_cards"], errors="coerce").fillna(0).sum()
                    + pd.to_numeric(ref_matches["away_cards"], errors="coerce").fillna(0).sum()
                )
                ref_avg = ref_total / max(len(ref_matches), 1)
                self._referee_aggression[str(ref)] = ref_avg / league_avg if league_avg > 0 else 1.0

        self._fitted = True
        logger.info("CardsModel fitted: %d teams, %d referees", len(teams), len(self._referee_aggression))
        return self

    def predict(
        self,
        home_team: str,
        away_team: str,
        line: Optional[float] = None,
        referee: Optional[str] = None,
        **context,
    ) -> PropPrediction:
        """Predict total cards and over/under probability."""
        base = self._base_rate / 2

        home_rate = self._team_card_rate.get(home_team, base)
        away_rate = self._team_card_rate.get(away_team, base)
        home_prov = self._team_provocation.get(home_team, base)
        away_prov = self._team_provocation.get(away_team, base)

        ref_factor = self._referee_aggression.get(referee, 1.0) if referee else 1.0

        lam_home = ref_factor * home_rate * away_prov / base
        lam_away = ref_factor * away_rate * home_prov / base
        lam_total = lam_home + lam_away

        if line is not None:
            prob_over = float(poisson.sf(line - 1, lam_total))
            prob_under = 1.0 - prob_over
            selection = "over" if prob_over > prob_under else "under"
            prob = max(prob_over, prob_under)
        else:
            prob_over = None
            prob_under = None
            selection = "total"
            prob = float(lam_total)

        return PropPrediction(
            market="cards",
            selection=selection,
            probability=prob,
            expected_value=float(lam_total),
            line=line,
            prob_over=prob_over,
            prob_under=prob_under,
            confidence=min(1.0, len(self._team_card_rate) / 20.0) if self._fitted else 0.0,
        )
