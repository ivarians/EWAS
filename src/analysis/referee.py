import logging
from typing import Dict

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class RefereeAnalyzer:
    """Analyses referee tendencies and returns a goals/style factor.

    A referee who allows more open play (higher avg goals) increases both lambdas;
    a disciplinarian decreases them. Factor is capped at [0.90, 1.10].
    """

    def calculate_referee_impact(self, referee_stats: Dict) -> float:
        """
        referee_stats keys (all optional):
            avg_goals_per_match  : float — referee's historical avg total goals/match
            league_avg_goals     : float — baseline league avg total goals/match
            avg_cards_per_match  : float — referee cards per match (unused but extensible)

        Returns a multiplicative factor in [0.90, 1.10] applied to both lambdas.
        """
        ref_avg = referee_stats.get("avg_goals_per_match")
        league_avg = referee_stats.get("league_avg_goals", 2.5)

        if ref_avg is None or league_avg <= 0:
            return 1.0

        factor = ref_avg / league_avg
        return float(np.clip(factor, 0.90, 1.10))

    def compute_referee_stats(self, df: pd.DataFrame, referee_name: str) -> Dict:
        """Compute referee stats from a normalised match DataFrame.

        Expects 'referee' column in df. Returns dict for calculate_referee_impact().
        """
        if "referee" not in df.columns or df["referee"].isna().all():
            return {}

        ref_mask = df["referee"].fillna("").str.lower() == referee_name.lower()
        ref_matches = df[ref_mask]

        if len(ref_matches) < 3:
            logger.debug("Too few matches for referee '%s' (%d)", referee_name, len(ref_matches))
            return {}

        total_goals = (ref_matches["home_goals"] + ref_matches["away_goals"]).mean()
        league_avg = (df["home_goals"] + df["away_goals"]).mean()

        return {
            "avg_goals_per_match": float(total_goals),
            "league_avg_goals": float(league_avg),
            "n_matches": int(len(ref_matches)),
        }
