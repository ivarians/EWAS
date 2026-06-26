"""Feature store — materialised rolling features for model training.

Computes team-level features from the matches table and caches them
for fast access during walk-forward backtesting and prediction.

Features:
    - rolling_xg_for / rolling_xg_against (last N matches)
    - rolling_goals_for / rolling_goals_against
    - elo_rating (reuses existing build_elo_ratings)
    - form (last 5 matches points ratio)
    - rest_days (days since last match)
    - match_count (total matches played)
"""

import logging
from typing import Dict, Optional

import numpy as np
import pandas as pd

from src.model.predictor import build_elo_ratings, get_elo_rating

logger = logging.getLogger(__name__)


def compute_team_features(
    matches: pd.DataFrame,
    team: str,
    as_of_date: Optional[pd.Timestamp] = None,
    window: int = 10,
) -> Dict:
    """Compute rolling features for a team as of a given date.

    Args:
        matches: Full matches DataFrame (chronologically sorted).
        team: Team name.
        as_of_date: Only use matches before this date (None = all).
        window: Rolling window size.

    Returns:
        Dict of feature values.
    """
    if as_of_date is not None:
        matches = matches[pd.to_datetime(matches["date"]) < as_of_date]

    hm = (matches["home_team"] == team)
    am = (matches["away_team"] == team)
    team_matches = matches[hm | am].tail(window)

    if team_matches.empty:
        return {
            "rolling_xg_for": 1.35,
            "rolling_xg_against": 1.30,
            "rolling_goals_for": 1.35,
            "rolling_goals_against": 1.30,
            "form": 0.5,
            "rest_days": 7,
            "match_count": 0,
        }

    is_home = (team_matches["home_team"] == team).values
    team_matches = team_matches.copy()
    for col in ("home_goals", "away_goals"):
        if col in team_matches.columns:
            team_matches[col] = pd.to_numeric(team_matches[col], errors="coerce").fillna(0)
    for col in ("xg_home", "xg_away"):
        if col not in team_matches.columns:
            team_matches[col] = np.nan
        else:
            team_matches[col] = pd.to_numeric(team_matches[col], errors="coerce")

    gf = np.where(is_home, team_matches["home_goals"], team_matches["away_goals"])
    ga = np.where(is_home, team_matches["away_goals"], team_matches["home_goals"])

    has_xg = "xg_home" in team_matches.columns and team_matches["xg_home"].notna().any()
    if has_xg:
        xg_f = np.where(is_home, team_matches["xg_home"], team_matches["xg_away"])
        xg_a = np.where(is_home, team_matches["xg_away"], team_matches["xg_home"])
        rolling_xg_for = float(np.nanmean(xg_f)) if not np.all(np.isnan(xg_f)) else 1.35
        rolling_xg_against = float(np.nanmean(xg_a)) if not np.all(np.isnan(xg_a)) else 1.30
    else:
        rolling_xg_for = float(np.mean(gf))
        rolling_xg_against = float(np.mean(ga))

    points = np.where(gf > ga, 3, np.where(gf == ga, 1, 0))
    form = float(points.sum() / (len(team_matches) * 3))

    if "date" in team_matches.columns and as_of_date is not None:
        dates = pd.to_datetime(team_matches["date"])
        last_match = dates.max()
        rest_days = int((as_of_date - last_match).days)
    else:
        rest_days = 7

    return {
        "rolling_xg_for": rolling_xg_for,
        "rolling_xg_against": rolling_xg_against,
        "rolling_goals_for": float(np.mean(gf)),
        "rolling_goals_against": float(np.mean(ga)),
        "form": form,
        "rest_days": max(0, rest_days),
        "match_count": len(matches[hm | am]),
    }


def build_feature_matrix(
    matches: pd.DataFrame,
    window: int = 10,
) -> pd.DataFrame:
    """Build a feature matrix for all matches (walk-forward safe).

    Each row gets home/away features computed from matches BEFORE it.
    """
    if "date" in matches.columns:
        matches = matches.sort_values("date").reset_index(drop=True)
    elo = build_elo_ratings(matches)
    rows = []

    for i in range(len(matches)):
        m = matches.iloc[i]
        match_date = pd.to_datetime(m["date"]) if "date" in matches.columns else None

        h_feat = compute_team_features(matches.iloc[:i], m["home_team"], match_date, window)
        a_feat = compute_team_features(matches.iloc[:i], m["away_team"], match_date, window)

        he = get_elo_rating(elo, m["home_team"], i)
        ae = get_elo_rating(elo, m["away_team"], i)

        row = {
            "match_idx": i,
            "home_team": m["home_team"],
            "away_team": m["away_team"],
            "elo_home": he,
            "elo_away": ae,
            "elo_diff": he - ae,
        }
        for prefix, feat in [("h", h_feat), ("a", a_feat)]:
            for k, v in feat.items():
                row[f"{prefix}_{k}"] = v

        if "home_goals" in matches.columns:
            row["home_goals"] = int(m["home_goals"])
            row["away_goals"] = int(m["away_goals"])
        rows.append(row)

    return pd.DataFrame(rows)
