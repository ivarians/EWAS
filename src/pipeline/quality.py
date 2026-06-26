"""Data quality checks — catch broken scrapers and anomalous data.

Each check returns a list of Issue objects.  The pipeline scheduler
collects all issues and logs alerts / sends notifications.
"""

import logging
from dataclasses import dataclass, field
from datetime import datetime
from typing import List, Optional

import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class Issue:
    severity: str  # "critical" | "warning" | "info"
    table: str
    message: str
    count: int = 0
    context: dict = field(default_factory=dict)


def check_freshness(df: pd.DataFrame, max_age_hours: int = 48) -> List[Issue]:
    """Check if the latest data is within max_age_hours."""
    issues: List[Issue] = []
    if df.empty or "ingested_at" not in df.columns:
        issues.append(Issue("critical", "matches", "No ingested_at column — cannot check freshness"))
        return issues

    latest = pd.to_datetime(df["ingested_at"]).max()
    if pd.isna(latest):
        issues.append(Issue("critical", "matches", "No valid ingested_at timestamps — cannot check freshness"))
        return issues
    age = datetime.now() - latest.to_pydatetime()
    age_hours = age.total_seconds() / 3600

    if age_hours > max_age_hours:
        issues.append(Issue(
            "warning", "matches",
            f"Data is {age_hours:.1f}h old (max {max_age_hours}h)",
            context={"latest": str(latest), "age_hours": age_hours},
        ))
    else:
        issues.append(Issue("info", "matches", f"Data fresh ({age_hours:.1f}h old)"))
    return issues


def check_anomalies(df: pd.DataFrame) -> List[Issue]:
    """Detect statistical anomalies in match data."""
    issues: List[Issue] = []
    if df.empty:
        return issues

    for col, lo, hi, label in [
        ("home_goals", 0, 15, "home goals"),
        ("away_goals", 0, 15, "away goals"),
        ("xg_home", 0, 10, "home xG"),
        ("xg_away", 0, 10, "away xG"),
        ("home_shots", 0, 50, "home shots"),
        ("away_shots", 0, 50, "away shots"),
    ]:
        if col not in df.columns:
            continue
        vals = pd.to_numeric(df[col], errors="coerce")
        bad = vals[(vals < lo) | (vals > hi)]
        if len(bad) > 0:
            issues.append(Issue(
                "warning", "matches",
                f"{len(bad)} rows with {label} outside [{lo}, {hi}]",
                count=len(bad),
                context={"examples": bad.head(5).to_dict()},
            ))

    if "home_team" in df.columns and "away_team" in df.columns:
        same = df[df["home_team"] == df["away_team"]]
        if len(same) > 0:
            issues.append(Issue(
                "critical", "matches",
                f"{len(same)} rows where home_team == away_team",
                count=len(same),
            ))

    if "date" in df.columns:
        dates = pd.to_datetime(df["date"], errors="coerce")
        future = dates[dates > pd.Timestamp.now() + pd.Timedelta(days=365)]
        if len(future) > 0:
            issues.append(Issue(
                "warning", "matches",
                f"{len(future)} rows with date > 1 year in future",
                count=len(future),
            ))

    return issues


def check_coverage(
    df: pd.DataFrame,
    league: str,
    season: int,
    min_matches: int = 20,
) -> List[Issue]:
    """Check if a league has enough matches (scraper may be broken)."""
    issues: List[Issue] = []
    if df.empty:
        issues.append(Issue(
            "critical", "matches",
            f"No matches for {league} {season} — scraper may be broken",
        ))
        return issues

    if "league" in df.columns and "season" in df.columns:
        subset = df[(df["league"] == league) & (df["season"] == season)]
    else:
        subset = df

    n = len(subset)
    if n < min_matches:
        issues.append(Issue(
            "warning", "matches",
            f"Only {n} matches for {league} {season} (min {min_matches})",
            count=n,
            context={"league": league, "season": season},
        ))

    xg_coverage = 0.0
    if "xg_home" in subset.columns:
        xg_notna = subset["xg_home"].notna().sum()
        xg_coverage = xg_notna / n if n > 0 else 0
        if xg_coverage < 0.5:
            issues.append(Issue(
                "info", "matches",
                f"xG coverage {xg_coverage:.0%} for {league} {season}",
                context={"coverage": xg_coverage},
            ))

    return issues


def run_all_checks(df: pd.DataFrame, league: Optional[str] = None, season: Optional[int] = None) -> List[Issue]:
    """Run all quality checks and return issues sorted by severity."""
    issues: List[Issue] = []
    issues.extend(check_freshness(df))
    issues.extend(check_anomalies(df))
    if league and season:
        issues.extend(check_coverage(df, league, season))

    severity_order = {"critical": 0, "warning": 1, "info": 2}
    issues.sort(key=lambda i: severity_order.get(i.severity, 3))
    return issues
