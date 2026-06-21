import logging
from typing import List, Union

import numpy as np
import pandas as pd

from config.settings import (
    MOMENTUM_WINDOW,
)

logger = logging.getLogger(__name__)


class StatisticsAnalyzer:
    def __init__(self):
        pass

    def _ensure_df(self, matches: Union[pd.DataFrame, List]) -> pd.DataFrame:
        if isinstance(matches, list):
            if not matches:
                return pd.DataFrame()
            return pd.DataFrame(matches)
        return matches

    def _team_mask(self, df: pd.DataFrame, team_id):
        return (df["home_team"] == team_id) | (df["away_team"] == team_id)

    def calculate_form(self, matches: pd.DataFrame, team_id) -> float:
        """Calculate recent form (last 5 matches) using vectorized operations."""
        matches = self._ensure_df(matches)
        if matches.empty:
            return 0.5

        team_matches = matches[self._team_mask(matches, team_id)].tail(5)
        if team_matches.empty:
            return 0.5

        # Vectorized calculation using numpy
        is_home = (team_matches["home_team"] == team_id).values
        goals_for = np.where(is_home,
                             team_matches["home_goals"].values,
                             team_matches["away_goals"].values)
        goals_against = np.where(is_home,
                                 team_matches["away_goals"].values,
                                 team_matches["home_goals"].values)

        # Calculate points: 3 for win, 1 for draw, 0 for loss
        points = np.where(goals_for > goals_against, 3,
                         np.where(goals_for == goals_against, 1, 0))

        return points.sum() / (len(team_matches) * 3)



    def calculate_momentum(self, matches: pd.DataFrame, team_id) -> float:
        """Slope of points trend over last MOMENTUM_WINDOW matches (points/match/match).

        Positive = improving, negative = declining. Bounded to [-1, 1] by normalising
        against max possible slope (3 points/match improvement across the window).
        """
        matches = self._ensure_df(matches)
        if matches.empty:
            return 0.0

        team_matches = matches[self._team_mask(matches, team_id)].tail(MOMENTUM_WINDOW)
        n = len(team_matches)
        if n < 4:
            return 0.0

        home_mask = team_matches["home_team"] == team_id
        away_mask = team_matches["away_team"] == team_id

        home_pts = (
            (team_matches.loc[home_mask, "home_goals"] > team_matches.loc[home_mask, "away_goals"]) * 3
            + (team_matches.loc[home_mask, "home_goals"] == team_matches.loc[home_mask, "away_goals"]) * 1
        )
        away_pts = (
            (team_matches.loc[away_mask, "away_goals"] > team_matches.loc[away_mask, "home_goals"]) * 3
            + (team_matches.loc[away_mask, "away_goals"] == team_matches.loc[away_mask, "home_goals"]) * 1
        )

        pts = pd.concat([home_pts, away_pts]).reindex(team_matches.index).fillna(0).values
        x = np.arange(n, dtype=float)
        slope = float(np.polyfit(x, pts, 1)[0])

        # Normalise: max meaningful slope ≈ 3/n (one team going 0→3 pts/match linearly)
        max_slope = 3.0 / max(n - 1, 1)
        return float(np.clip(slope / max_slope, -1.0, 1.0))
