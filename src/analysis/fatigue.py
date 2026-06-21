import logging
from typing import Union

import numpy as np
import pandas as pd

from config.settings import (
    FATIGUE_CONGESTION_THRESHOLD,
    FATIGUE_CONGESTION_WINDOW,
    FATIGUE_SHORT_REST_DAYS,
)

logger = logging.getLogger(__name__)


class FatigueAnalyzer:
    """Estimates team fatigue based on schedule density.

    Returns a factor in [0.88, 1.0]:
      1.0  = fully rested (7+ days since last match, not congested)
      0.88 = severely fatigued (≤2 days rest + heavy congestion)

    The factor is applied symmetrically: a tired home team both attacks
    less (home_lambda × factor) and defends worse (away_lambda * factor).
    """

    def compute_factor(
        self,
        df: pd.DataFrame,
        team_id,
        match_date: Union[str, pd.Timestamp],
    ) -> float:
        """Compute fatigue factor for a team ahead of match_date.

        df must have a 'date' column; returns 1.0 if dates unavailable.
        """
        if "date" not in df.columns:
            return 1.0

        try:
            match_dt = pd.Timestamp(match_date)
            team_mask = (df["home_team"] == team_id) | (df["away_team"] == team_id)
            team_dates = pd.to_datetime(df.loc[team_mask, "date"])
            past_dates = team_dates[team_dates < match_dt].sort_values()
        except (ValueError, TypeError, KeyError) as e:
            logger.debug("Fatigue computation failed: %s", e)
            return 1.0

        if past_dates.empty:
            return 1.0

        # Days since last match
        days_rest = int((match_dt - past_dates.iloc[-1]).days)

        # Matches in the last FATIGUE_CONGESTION_WINDOW days
        recent_cutoff = match_dt - pd.Timedelta(days=FATIGUE_CONGESTION_WINDOW)
        congestion = int((past_dates >= recent_cutoff).sum())

        # Rest factor: short rest → tired
        if days_rest <= 2:
            rest_factor = 0.92
        elif days_rest <= FATIGUE_SHORT_REST_DAYS:
            rest_factor = 0.96
        elif days_rest <= 6:
            rest_factor = 0.99
        else:
            rest_factor = 1.0

        # Congestion factor: many matches in recent window → tired
        extra = max(0, congestion - FATIGUE_CONGESTION_THRESHOLD)
        congestion_factor = max(0.92, 1.0 - 0.02 * extra)

        factor = rest_factor * congestion_factor
        logger.debug(
            "Fatigue: team=%s days_rest=%d congestion=%d factor=%.3f",
            team_id, days_rest, congestion, factor,
        )
        return float(np.clip(factor, 0.88, 1.0))
