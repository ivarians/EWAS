"""FBref scraper — extracts match results and xG from FBref.com.

FBref provides StatsBomb xG for 40+ leagues including lower divisions
(Championship, League One, Serie B, 2. Bundesliga, etc.) that are not
available on Understat.

Data is parsed from HTML tables embedded in match-round pages.  The
scraper uses requests + pandas.read_html (which wraps lxml/bs4) with
rate limiting and retry logic.

League URL codes follow FBref's path scheme, e.g.:
    /comps/9/Premier-League-Stats
    /comps/10/Championship-Stats
    /comps/12/Ligue-1-Stats
"""

import logging
import time
from typing import Dict, List, Optional

import pandas as pd
import requests

logger = logging.getLogger(__name__)

_BASE_URL = "https://fbref.com"
_HEADERS = {
    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/120.0 Safari/537.36",
}

# FBref league codes → (id, path_slug)
LEAGUE_CODES: Dict[str, tuple] = {
    "EPL":          (9,  "Premier-League"),
    "Championship": (10, "Championship"),
    "League_One":   (14, "League-One"),
    "League_Two":   (15, "League-Two"),
    "La_Liga":      (12, "La-Liga"),
    "La_Liga_2":    (17, "La-Liga-2"),  # Segunda Division
    "Bundesliga":   (20, "Bundesliga"),
    "Bundesliga_2": (21, "2-Bundesliga"),  # 2. Bundesliga
    "Serie_A":      (11, "Serie-A"),
    "Serie_B":      (31, "Serie-B"),  # Serie B (Italy)
    "Ligue_1":      (13, "Ligue-1"),
    "Ligue_2":      (18, "Ligue-2"),  # Ligue 2
    "Primeira":     (32, "Primeira-Liga"),  # Portugal
    "Eredivisie":   (23, "Eredivisie"),  # Netherlands
    "SPL":          (24, "Scottish-Premiership"),  # Scotland
    "MLS":          (22, "Major-League-Soccer"),  # USA
}


class FBrefScraper:
    """Scraper for FBref match data with rate limiting."""

    def __init__(self, min_interval: float = 3.0, max_retries: int = 3):
        self._min_interval = min_interval
        self._max_retries = max_retries
        self._last_request = 0.0

    def _wait(self):
        elapsed = time.time() - self._last_request
        if elapsed < self._min_interval:
            time.sleep(self._min_interval - elapsed)

    def _fetch(self, url: str) -> Optional[str]:
        """Fetch HTML with retry and rate limiting."""
        for attempt in range(self._max_retries):
            try:
                self._wait()
                resp = requests.get(url, headers=_HEADERS, timeout=30)
                self._last_request = time.time()
                if resp.status_code == 429:
                    wait = 2 ** (attempt + 2)
                    logger.warning("FBref rate limited, retrying in %.0fs", wait)
                    time.sleep(wait)
                    continue
                resp.raise_for_status()
                return resp.text
            except requests.RequestException as e:
                if attempt < self._max_retries - 1:
                    wait = 2 ** attempt
                    logger.warning("FBref request failed (attempt %d): %s, retry in %.0fs",
                                   attempt + 1, e, wait)
                    time.sleep(wait)
                else:
                    logger.error("FBref request failed after %d retries: %s", self._max_retries, e)
                    return None
        return None

    def fetch_league_season(self, league: str, season: int) -> pd.DataFrame:
        """Fetch all matches for a league season.

        Args:
            league: League code from LEAGUE_CODES (e.g. "EPL", "Championship").
            season: Starting year of the season (e.g. 2023 for 2023-2024).

        Returns:
            DataFrame with columns: date, home_team, away_team,
            home_goals, away_goals, xg_home, xg_away, home_shots, away_shots,
            league, season.
        """
        if league not in LEAGUE_CODES:
            logger.error("Unknown FBref league: %s (available: %s)", league, list(LEAGUE_CODES))
            return pd.DataFrame()

        comp_id, slug = LEAGUE_CODES[league]
        season_str = f"{season}-{season + 1}"
        url = f"{_BASE_URL}/comps/{comp_id}/{season_str}/{slug}-Stats"

        html = self._fetch(url)
        if html is None:
            return pd.DataFrame()

        try:
            tables = pd.read_html(html)
        except ValueError as e:
            logger.error("FBref: no tables found for %s %d: %s", league, season, e)
            return pd.DataFrame()

        scores_table = self._find_scores_table(tables)
        if scores_table is None:
            logger.error("FBref: could not find scores table for %s %d", league, season)
            return pd.DataFrame()

        df = self._parse_scores_table(scores_table, league, season)
        logger.info("FBref: fetched %d matches for %s %d", len(df), league, season)
        return df

    def _find_scores_table(self, tables: List[pd.DataFrame]) -> Optional[pd.DataFrame]:
        """Find the match results table among all HTML tables."""
        for tbl in tables:
            cols = set(tbl.columns.get_level_values(-1) if isinstance(tbl.columns, pd.MultiIndex)
                       else tbl.columns)
            if {"Date", "Home", "Score", "Away"}.issubset(cols) or \
               {"Date", "Home", "Score", "Away", "xG"}.issubset(cols):
                return tbl
        for tbl in tables:
            cols_lower = {str(c).lower() for c in
                          (tbl.columns.get_level_values(-1) if isinstance(tbl.columns, pd.MultiIndex)
                           else tbl.columns)}
            if "date" in cols_lower and "home" in cols_lower and "away" in cols_lower:
                return tbl
        return None

    def _parse_scores_table(
        self, table: pd.DataFrame, league: str, season: int,
    ) -> pd.DataFrame:
        """Parse the scores table into a normalised DataFrame."""
        if isinstance(table.columns, pd.MultiIndex):
            table.columns = table.columns.get_level_values(-1)

        table = table.copy()
        col_map = {}
        for c in table.columns:
            cl = str(c).lower().strip()
            if cl == "date":
                col_map[c] = "date"
            elif cl == "home":
                col_map[c] = "home_team"
            elif cl == "away":
                col_map[c] = "away_team"
            elif cl == "score":
                col_map[c] = "score"
            elif cl == "xg":
                col_map[c] = "xg_home"
            elif cl == "xg.1":
                col_map[c] = "xg_away"
            elif cl == "sh":
                col_map[c] = "home_shots"
            elif cl == "sh.1":
                col_map[c] = "away_shots"
        table = table.rename(columns=col_map)

        if "score" in table.columns:
            parsed = table["score"].astype(str).str.extract(r"^(\d+)\s*–\s*(\d+)$")
            table["home_goals"] = pd.to_numeric(parsed[0], errors="coerce")
            table["away_goals"] = pd.to_numeric(parsed[1], errors="coerce")
        else:
            table["home_goals"] = pd.NA
            table["away_goals"] = pd.NA

        for col in ("xg_home", "xg_away", "home_shots", "away_shots"):
            if col not in table.columns:
                table[col] = pd.NA

        keep = ["date", "home_team", "away_team", "home_goals", "away_goals",
                "xg_home", "xg_away", "home_shots", "away_shots"]
        keep = [c for c in keep if c in table.columns]
        df = table[keep].copy()

        if "date" not in df.columns:
            logger.warning("FBref: no 'date' column found after parsing — skipping table")
            return pd.DataFrame()

        df = df.dropna(subset=["date", "home_team", "away_team"])
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        df = df.dropna(subset=["date"])
        df = df[df["home_team"].astype(str).str.strip() != ""]
        df = df[df["away_team"].astype(str).str.strip() != ""]

        for col in ("home_goals", "away_goals", "home_shots", "away_shots"):
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)

        for col in ("xg_home", "xg_away"):
            df[col] = pd.to_numeric(df[col], errors="coerce")

        df["league"] = league
        df["season"] = season
        df = df.sort_values("date").reset_index(drop=True)
        return df


def fetch_league(league: str, season: int) -> pd.DataFrame:
    """Convenience function: fetch a league season from FBref."""
    scraper = FBrefScraper()
    return scraper.fetch_league_season(league, season)
