"""Player shots model — estimates shots on target per player.

Uses a hierarchical shrinkage approach:
    player_rate ~ Gamma(prior from team rate, n_matches)
    team_rate ~ Gamma(prior from league average, n_matches)

When player-level data is unavailable, falls back to team-level
estimates distributed equally among likely starters.
"""

import logging
from typing import Dict, Optional

import pandas as pd
from scipy.stats import poisson

from src.model.props.base import BasePropModel, PropPrediction

logger = logging.getLogger(__name__)

_BASE_SOTS = 4.5  # league average shots on target per team per match


class PlayerShotsModel(BasePropModel):
    """Player shots on target with team-level fallback."""

    market_name = "player_shots"

    def __init__(self, prior_strength: float = 3.0):
        self.prior_strength = prior_strength
        self._fitted = False
        self._team_sot_rate: Dict[str, float] = {}
        self._player_rates: Dict[str, float] = {}
        self._league_avg: float = _BASE_SOTS

    def fit(self, matches: pd.DataFrame) -> "PlayerShotsModel":
        if len(matches) < 5:
            return self

        has_sots = "home_sots" in matches.columns and "away_sots" in matches.columns
        if not has_sots:
            # Fall back to shots if SOT not available
            has_sots = "home_shots" in matches.columns and "away_shots" in matches.columns
            if not has_sots:
                return self
            hc_col, ac_col = "home_shots", "away_shots"
            conversion = 0.33  # ~33% of shots are on target
        else:
            hc_col, ac_col = "home_sots", "away_sots"
            conversion = 1.0

        hc = pd.to_numeric(matches[hc_col], errors="coerce").fillna(0) * conversion
        ac = pd.to_numeric(matches[ac_col], errors="coerce").fillna(0) * conversion

        teams = set(matches["home_team"].unique()) | set(matches["away_team"].unique())

        # Guard against all-NaN edge case: pandas .mean() returns NaN when
        # every value is NaN. Fall back to the prior baseline in that case.
        if hc.isna().all() or ac.isna().all():
            logger.warning(
                "All-NaN shot counts; keeping prior league average %.2f", _BASE_SOTS,
            )
            self._league_avg = _BASE_SOTS
        else:
            self._league_avg = float((hc.mean() + ac.mean()) / 2)

        for team in teams:
            hm = matches["home_team"] == team
            am = matches["away_team"] == team

            sots_h = float(hc[hm].sum())
            sots_a = float(ac[am].sum())
            n_h = float(hm.sum())
            n_a = float(am.sum())

            rate = (
                (self.prior_strength * self._league_avg + sots_h) / (self.prior_strength + n_h)
                + (self.prior_strength * self._league_avg + sots_a) / (self.prior_strength + n_a)
            ) / 2
            self._team_sot_rate[team] = rate

        self._fitted = True
        logger.info("PlayerShotsModel fitted: %d teams", len(teams))
        return self

    def set_player_rates(self, rates: Dict[str, float]) -> None:
        """Manually set player-level shot rates (from external data)."""
        self._player_rates.update(rates)

    def predict(
        self,
        home_team: str,
        away_team: str,
        line: Optional[float] = None,
        player: Optional[str] = None,
        **context,
    ) -> PropPrediction:
        team_rate = self._team_sot_rate.get(home_team, self._league_avg)

        if player and player in self._player_rates:
            player_rate = self._player_rates[player]
        elif player:
            # Unknown player: assume average share of team shots
            # Typical starter gets ~20% of team SOTs
            player_rate = team_rate * 0.20
        else:
            player_rate = team_rate

        if line is not None:
            prob_over = float(poisson.sf(line - 1, player_rate))
            prob_under = 1.0 - prob_over
            selection = "over" if prob_over > prob_under else "under"
            prob = max(prob_over, prob_under)
        else:
            prob_over = None
            prob_under = None
            selection = "player_sots"
            prob = float(player_rate)

        return PropPrediction(
            market="player_shots",
            selection=selection,
            probability=prob,
            expected_value=float(player_rate),
            line=line,
            prob_over=prob_over,
            prob_under=prob_under,
            confidence=min(1.0, len(self._team_sot_rate) / 20.0) if self._fitted else 0.0,
        )
