import hashlib
import logging
from pathlib import Path
from typing import Dict

import joblib
import pandas as pd

logger = logging.getLogger(__name__)


def normalize_matches(df: pd.DataFrame) -> pd.DataFrame:
    """Convert CSV (HomeTeam/FTHG/HST) or API (home_team_id/home_goals) format to unified schema.

    Unified schema: home_team, away_team, home_goals, away_goals, home_shots, away_shots.
    Any date column is canonicalized to `date` and the frame is sorted chronologically
    (walk-forward backtests and ELO rely on rows being in time order). Extra columns
    are preserved as-is.

    Validates that:
    - Required columns are present after renaming
    - Goals are non-negative integers
    - Shots are non-negative
    - Team names are non-empty strings
    """
    if df.empty:
        return df

    if "HomeTeam" in df.columns:
        df = df.rename(columns={
            "HomeTeam": "home_team",
            "AwayTeam": "away_team",
            "FTHG": "home_goals",
            "FTAG": "away_goals",
        })
        if "HST" in df.columns:
            df = df.rename(columns={"HST": "home_shots", "AST": "away_shots"})
        else:
            df = df.assign(home_shots=0, away_shots=0)
        # Preserve xG columns if present under alternative names
        if "xG_h" in df.columns and "xg_home" not in df.columns:
            df = df.rename(columns={"xG_h": "xg_home", "xG_a": "xg_away"})

    elif "home_team_id" in df.columns:
        df = df.rename(columns={
            "home_team_id": "home_team",
            "away_team_id": "away_team",
        })
        if "home_shots" not in df.columns:
            df = df.assign(home_shots=0, away_shots=0)

    df = _normalize_dates_and_sort(df)
    df = _validate_matches(df)
    return df


def _validate_matches(df: pd.DataFrame) -> pd.DataFrame:
    """Validate that a normalised DataFrame has sane columns and values.

    Returns a cleaned copy of *df*; the caller's DataFrame is never mutated.
    Logs warnings for issues and drops rows with invalid goals.
    """
    required = ["home_team", "away_team", "home_goals", "away_goals"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"normalize_matches: missing required columns: {missing}")

    df = df.copy()

    # Goals must be non-negative integers
    for col in ("home_goals", "away_goals"):
        if not pd.api.types.is_numeric_dtype(df[col]):
            raise ValueError(f"normalize_matches: column '{col}' must be numeric, got {df[col].dtype}")
        if (df[col] < 0).any():
            bad = int((df[col] < 0).sum())
            logger.warning("normalize_matches: %d rows with negative %s, dropping", bad, col)
            df = df[df[col] >= 0]

    # Shots must be non-negative if present
    for col in ("home_shots", "away_shots"):
        if col in df.columns and pd.api.types.is_numeric_dtype(df[col]):
            if (df[col] < 0).any():
                df.loc[df[col] < 0, col] = 0

    # Team names must be non-empty
    for col in ("home_team", "away_team"):
        if df[col].isna().any() or (df[col].astype(str).str.strip() == "").any():
            bad = int(df[col].isna().sum() + (df[col].astype(str).str.strip() == "").sum())
            logger.warning("normalize_matches: %d rows with empty %s, dropping", bad, col)
            df = df[~(df[col].isna() | (df[col].astype(str).str.strip() == ""))]

    # Goals should be integers (floats like 2.0 are OK, but 2.5 is not)
    for col in ("home_goals", "away_goals"):
        non_integer = df[col].dropna() != df[col].dropna().astype(int)
        if non_integer.any():
            bad = int(non_integer.sum())
            logger.warning("normalize_matches: %d rows with non-integer %s, truncating", bad, col)
            df[col] = df[col].astype(int)

    return df


def _normalize_dates_and_sort(df: pd.DataFrame) -> pd.DataFrame:
    """Canonicalize any date column to `date`, parse it, and sort chronologically.

    Football-data CSV uses `Date` in day-first format; Understat uses ISO `date`.
    Returns a frame with a positional RangeIndex so `.iloc[:idx]` walk-forward
    slicing and ELO `match_idx` stay aligned.
    """
    date_col = next(
        (c for c in ("date", "Date", "match_date", "fixture_date") if c in df.columns),
        None,
    )
    if date_col is None:
        return df

    df = df.copy()
    if date_col != "date":
        df = df.rename(columns={date_col: "date"})

    parsed = pd.to_datetime(df["date"], errors="coerce", dayfirst=True)
    if parsed.isna().all():
        return df

    df["date"] = parsed
    return df.sort_values("date", kind="stable").reset_index(drop=True)


def format_match_result(prediction: Dict, home_team: str, away_team: str) -> str:
    return (
        f"Прогноз: {home_team} {prediction['home_goals']} - "
        f"{prediction['away_goals']} {away_team}\n"
        f"Вероятность счета: {prediction['probability']:.1%}\n"
        f"Ожидаемые голы: {prediction['expected_home']:.2f} - "
        f"{prediction['expected_away']:.2f}\n"
        f"lambda: {prediction['home_lambda']:.2f} - "
        f"{prediction['away_lambda']:.2f}\n"
        f"Шансы: П1 {prediction['prob_home_win']:.1%} | "
        f"X {prediction['prob_draw']:.1%} | "
        f"П2 {prediction['prob_away_win']:.1%}"
    )


def safe_joblib_dump(obj, path: Path) -> None:
    """Save with joblib and write a SHA-256 sidecar hash for integrity."""
    path = Path(path)
    joblib.dump(obj, path)
    h = hashlib.sha256(path.read_bytes()).hexdigest()
    Path(str(path) + ".sha256").write_text(h)


def safe_joblib_load(path: Path):
    """Load joblib pickle after verifying its SHA-256 sidecar hash.

    If the hash file is missing (pre-existing pickle), loads with a warning.
    If the hash file exists but does not match, raises ValueError.
    """
    path = Path(path)
    hash_path = Path(str(path) + ".sha256")
    if hash_path.exists():
        expected = hash_path.read_text().strip()
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if expected != actual:
            raise ValueError(f"Hash mismatch for {path} — refusing to load")
    else:
        logger.warning("No hash file for %s — loading without integrity check", path)
    return joblib.load(path)
