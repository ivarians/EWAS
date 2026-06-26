"""Odds collector — fetches and stores bookmaker odds.

Supports multiple sources:
    - The Odds API (api.the-odds-api.com) — free tier, covers many sportsbooks
    - Manual entry via CLI (existing tracker workflow)

Stored in DuckDB odds table with bookmaker, market, selection, odds,
timestamp, and is_closing flag for CLV analysis.
"""

import logging
import os
import time
from typing import Optional

import pandas as pd
import requests

logger = logging.getLogger(__name__)

_ODDS_API_BASE = "https://api.the-odds-api.com/v4"

# The Odds API sport keys for football
SPORT_KEYS = {
    "EPL": "soccer_epl",
    "Championship": "soccer_england_championship",
    "La_Liga": "soccer_spain_la_liga",
    "Bundesliga": "soccer_germany_bundesliga",
    "Serie_A": "soccer_italy_serie_a",
    "Ligue_1": "soccer_france_ligue_one",
    "Primeira": "soccer_portugal_primeira_liga",
    "Eredivisie": "soccer_netherlands_eredivisie",
    "SPL": "soccer_scotland_premiership",
    "MLS": "soccer_usa_mls",
}


class OddsCollector:
    """Fetch odds from The Odds API and store in DuckDB."""

    def __init__(self, api_key: Optional[str] = None, min_interval: float = 1.0):
        self.api_key = api_key or os.getenv("ODDS_API_KEY")
        if not self.api_key:
            logger.warning("ODDS_API_KEY not set — odds collection will fail")
        self._min_interval = min_interval
        self._last_request = 0.0

    def _wait(self):
        elapsed = time.time() - self._last_request
        if elapsed < self._min_interval:
            time.sleep(self._min_interval - elapsed)

    def fetch_odds(
        self,
        sport: str,
        regions: str = "eu,uk",
        markets: str = "h2h,totals",
    ) -> pd.DataFrame:
        """Fetch current odds for a sport from The Odds API.

        Args:
            sport: Sport key (e.g. "soccer_epl") or league alias ("EPL").
            regions: Bookmaker regions (eu, uk, us, au).
            markets: Market types (h2h = 1x2, totals = O/U).

        Returns:
            DataFrame with columns: match_id, bookmaker, market, selection, odds, timestamp.
        """
        sport_key = SPORT_KEYS.get(sport, sport)
        if not self.api_key:
            return pd.DataFrame()

        self._wait()
        try:
            resp = requests.get(
                f"{_ODDS_API_BASE}/sports/{sport_key}/odds",
                params={
                    "apiKey": self.api_key,
                    "regions": regions,
                    "markets": markets,
                    "oddsFormat": "decimal",
                },
                timeout=30,
            )
            self._last_request = time.time()
            resp.raise_for_status()
        except requests.RequestException as e:
            logger.error("Odds API request failed: %s", e)
            return pd.DataFrame()

        data = resp.json()
        return self._parse_odds_response(data, sport_key)

    def _parse_odds_response(self, data: list, sport_key: str) -> pd.DataFrame:
        """Parse The Odds API response into normalised DataFrame."""
        rows = []
        for event in data:
            event_id = event.get("id", "")
            home = event.get("home_team", "")
            away = event.get("away_team", "")

            import hashlib
            match_hash = int(hashlib.md5(
                f"{sport_key}|{event_id}".encode()
            ).hexdigest()[:8], 16)

            for bookmaker in event.get("bookmakers", []):
                book = bookmaker.get("title", "unknown")
                for market in bookmaker.get("markets", []):
                    market_key = market.get("key", "")
                    for outcome in market.get("outcomes", []):
                        selection = outcome.get("name", "")
                        price = outcome.get("price", 0)

                        selection_norm = selection
                        if market_key == "h2h":
                            if selection == home:
                                selection_norm = "home"
                            elif selection == away:
                                selection_norm = "away"
                            elif selection == "Draw":
                                selection_norm = "draw"
                        elif market_key == "totals":
                            point = outcome.get("point", 0)
                            sel_type = "over" if outcome.get("name") == "Over" else "under"
                            selection_norm = f"{sel_type}_{point}"

                        rows.append({
                            "match_id": match_hash,
                            "bookmaker": book,
                            "market": market_key,
                            "selection": selection_norm,
                            "odds": float(price),
                            "timestamp": pd.Timestamp.now(),
                            "is_closing": False,
                        })

        return pd.DataFrame(rows)

    def fetch_closing_odds(self, sport: str) -> pd.DataFrame:
        """Fetch odds marked as closing (for CLV analysis).

        The Odds API doesn't distinguish opening vs closing; this is a
        placeholder for a future integration with a historical odds provider.
        """
        df = self.fetch_odds(sport)
        if not df.empty:
            df["is_closing"] = True
        return df
