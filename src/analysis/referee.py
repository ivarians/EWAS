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
        ref_avg = referee_stats.get("avg_goals_per_match")
        league_avg = referee_stats.get("league_avg_goals", 2.5)

        if ref_avg is None or league_avg <= 0:
            return 1.0

        factor = ref_avg / league_avg
        return float(np.clip(factor, 0.90, 1.10))

    def compute_referee_stats(self, df: pd.DataFrame, referee_name: str) -> Dict:
        if df is None or df.empty:
            return {}
        if "referee" not in df.columns or df["referee"].isna().all():
            return {}
        if "home_goals" not in df.columns or "away_goals" not in df.columns:
            return {}

        ref_mask = df["referee"].fillna("").str.lower() == referee_name.lower()
        ref_matches = df[ref_mask]

        if len(ref_matches) < 3:
            logger.debug("Too few matches for referee '%s' (%d)", referee_name, len(ref_matches))
            return {}

        ref_total = ref_matches["home_goals"] + ref_matches["away_goals"]
        league_total = df["home_goals"] + df["away_goals"]

        if ref_total.isna().all() or league_total.isna().all():
            logger.debug("All-NaN goals for referee '%s'", referee_name)
            return {}

        total_goals = ref_total.mean()
        league_avg = league_total.mean()

        if pd.isna(total_goals) or pd.isna(league_avg) or league_avg <= 0:
            return {}

        return {
            "avg_goals_per_match": float(total_goals),
            "league_avg_goals": float(league_avg),
            "n_matches": int(len(ref_matches)),
        }
