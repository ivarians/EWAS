#!/usr/bin/env python3
"""Generate synthetic football match data and save as data/matches.parquet.

This creates a realistic dataset of ~380 matches (one full season of a 20-team
league) with columns: date, home_team, away_team, home_goals, away_goals,
home_shots, away_shots.

Usage:
    python scripts/generate_synthetic_data.py
"""
import sys
from pathlib import Path

# Ensure project root is on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd


def generate_synthetic_matches(
    n_teams: int = 20,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate one full season of synthetic matches.

    Each team plays every other team twice (home & away), producing
    n_teams * (n_teams - 1) = 380 matches for a 20-team league.
    """
    rng = np.random.default_rng(seed)

    teams = [f"Team_{i:02d}" for i in range(1, n_teams + 1)]

    # Assign each team a latent strength (attack, defense)
    attack = {t: rng.normal(1.5, 0.3) for t in teams}
    defense = {t: rng.normal(1.2, 0.25) for t in teams}

    rows = []
    match_date = pd.Timestamp("2023-08-12")

    # Generate fixtures: round-robin double round
    for round_num in range(2):
        for i in range(n_teams):
            for j in range(i + 1, n_teams):
                if round_num == 0:
                    home, away = teams[i], teams[j]
                else:
                    home, away = teams[j], teams[i]

                # Goals ~ Poisson with team-specific rates + home advantage
                lam_h = max(0.3, attack[home] / defense[away] * 1.15)  # home adv
                lam_a = max(0.2, attack[away] / defense[home] * 0.95)
                hg = int(rng.poisson(lam_h))
                ag = int(rng.poisson(lam_a))

                # Shots ~ goals * conversion + noise
                hs = int(rng.normal(hg / 0.12, 3))  # ~12% conversion
                as_ = int(rng.normal(ag / 0.12, 3))
                hs = max(0, hs)
                as_ = max(0, as_)

                rows.append({
                    "date": match_date,
                    "home_team": home,
                    "away_team": away,
                    "home_goals": hg,
                    "away_goals": ag,
                    "home_shots": hs,
                    "away_shots": as_,
                })

                # Advance date: ~2-3 matches per day
                if len(rows) % 3 == 0:
                    match_date += pd.Timedelta(days=1)

    df = pd.DataFrame(rows)
    df = df.sort_values("date").reset_index(drop=True)
    return df


def main():
    from src.data.database import Database

    db = Database()
    df = generate_synthetic_matches()
    path = db.save_dataframe(df, "matches")
    print(f"Generated {len(df)} synthetic matches → {path}")
    print(f"Columns: {list(df.columns)}")
    print(f"Date range: {df['date'].min()} → {df['date'].max()}")
    print(f"Teams: {df['home_team'].nunique()}")
    print(f"Avg goals: home={df['home_goals'].mean():.2f} away={df['away_goals'].mean():.2f}")


if __name__ == "__main__":
    main()
