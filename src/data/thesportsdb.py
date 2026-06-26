"""
TheSportsDB API integration for football match data.
Free API with test key: 3
Documentation: https://www.thesportsdb.com/api.php
"""

import logging
import os
from typing import Dict, List, Optional

import pandas as pd
import requests

logger = logging.getLogger(__name__)


class TheSportsDBClient:
    """Client for TheSportsDB API."""

    def __init__(self, api_key: Optional[str] = None):
        """Initialize with API key from env THESPORTSDB_API_KEY (default: free test key)."""
        self.api_key = api_key or os.getenv("THESPORTSDB_API_KEY", "3")
        self.base_url = "https://www.thesportsdb.com/api/v1/json"

    def _get(self, endpoint: str, params: Optional[Dict] = None) -> Dict:
        """Make GET request to API."""
        url = f"{self.base_url}/{self.api_key}/{endpoint}"
        try:
            response = requests.get(url, params=params, timeout=30)
            response.raise_for_status()
            return response.json()
        except requests.RequestException as e:
            logger.error("TheSportsDB API request failed: %s", e)
            return {}

    def search_league(self, league_name: str) -> Optional[Dict]:
        """Search for league by name."""
        data = self._get("search_all_leagues.php", {"l": league_name})
        if data.get("countries"):
            leagues = [league for league in data["countries"] if league.get("strSport") == "Soccer"]
            return leagues[0] if leagues else None
        return None

    def get_season_events(self, league_id: str, season: str) -> List[Dict]:
        """Get all events (matches) for a league season.
        
        Args:
            league_id: League ID from TheSportsDB
            season: Season in format "2023-2024"
        
        Returns:
            List of match dictionaries
        """
        data = self._get("eventsseason.php", {"id": league_id, "s": season})
        return data.get("events", []) if data else []

    def get_league_table(self, league_id: str, season: str) -> List[Dict]:
        """Get league standings table."""
        data = self._get("lookuptable.php", {"l": league_id, "s": season})
        return data.get("table", []) if data else []

    def parse_matches_to_dataframe(self, events: List[Dict]) -> pd.DataFrame:
        """Convert TheSportsDB events to standardized DataFrame.
        
        Args:
            events: List of event dictionaries from API
        
        Returns:
            DataFrame with columns: home_team, away_team, home_goals, away_goals, date
        """
        matches = []

        for event in events:
            # Only include finished matches with scores
            if event.get("intHomeScore") is None or event.get("intAwayScore") is None:
                continue

            try:
                match = {
                    "home_team": event.get("strHomeTeam", ""),
                    "away_team": event.get("strAwayTeam", ""),
                    "home_goals": int(event.get("intHomeScore", 0)),
                    "away_goals": int(event.get("intAwayScore", 0)),
                    "date": event.get("dateEvent", ""),
                    "league": event.get("strLeague", ""),
                    "season": event.get("strSeason", ""),
                    "home_shots": 0,  # TheSportsDB free tier doesn't provide shots
                    "away_shots": 0,
                }
                matches.append(match)
            except (ValueError, TypeError) as e:
                logger.warning("Failed to parse match: %s", e)
                continue

        return pd.DataFrame(matches)


# League name mappings for common leagues
LEAGUE_NAMES = {
    "epl": "English Premier League",
    "premier": "English Premier League",
    "laliga": "Spanish La Liga",
    "liga": "Spanish La Liga",
    "bundesliga": "German Bundesliga",
    "seriea": "Italian Serie A",
    "ligue1": "French Ligue 1",
    "rpl": "Russian Premier League",
    "ucl": "UEFA Champions League",
    "champions": "UEFA Champions League",
    "europa": "UEFA Europa League",
}


def fetch_league_data(league_name: str, season: str) -> pd.DataFrame:
    """Fetch league data from TheSportsDB.
    
    Args:
        league_name: League name or alias (e.g., "epl", "laliga")
        season: Season in format "2023-2024"
    
    Returns:
        DataFrame with match data
    
    Example:
        >>> df = fetch_league_data("epl", "2023-2024")
        >>> print(f"Loaded {len(df)} matches")
    """
    client = TheSportsDBClient()

    # Normalize league name
    league_name_lower = league_name.lower()
    full_name = LEAGUE_NAMES.get(league_name_lower, league_name)

    # Search for league
    logger.info("Searching for league: %s", full_name)
    league = client.search_league(full_name)

    if not league:
        logger.error("League not found: %s", full_name)
        return pd.DataFrame()

    league_id = league.get("idLeague")
    if not league_id:
        logger.error("League ID not found for: %s", full_name)
        return pd.DataFrame()

    logger.info("Found league: %s (ID: %s)", league.get('strLeague'), league_id)

    # Get season events
    logger.info("Fetching matches for season %s", season)
    events = client.get_season_events(league_id, season)

    if not events:
        logger.warning("No matches found for %s season %s", full_name, season)
        return pd.DataFrame()

    # Parse to DataFrame
    df = client.parse_matches_to_dataframe(events)
    logger.info("Loaded %d matches from TheSportsDB", len(df))

    return df

# Made with Bob
