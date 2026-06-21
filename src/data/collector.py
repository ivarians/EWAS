import logging
import time
from typing import Dict, Optional

import requests

from config.settings import API_KEYS, CACHE_TTL

logger = logging.getLogger(__name__)


class FootballDataCollector:
    """API-football client with caching, retry, and rate limiting."""

    def __init__(self):
        self.api_key = API_KEYS.get("football_api")
        if not self.api_key:
            logger.warning("FOOTBALL_API_KEY not set - API calls will fail")
        self.base_url = "https://v3.football.api-sports.io"
        self.headers = {"x-apisports-key": self.api_key} if self.api_key else {}

        # Simple in-memory cache: {cache_key: (timestamp, data)}
        self._cache: Dict[str, tuple] = {}

        # Rate limiting: minimum seconds between API calls
        self._min_interval = 1.0  # 60 req/min for api-sports.io free tier
        self._last_request_time = 0.0

        # Retry configuration
        self._max_retries = 3
        self._retry_backoff = 2.0  # exponential backoff base

    def _wait_rate_limit(self):
        """Enforce minimum interval between API calls."""
        elapsed = time.time() - self._last_request_time
        if elapsed < self._min_interval:
            time.sleep(self._min_interval - elapsed)

    def _cache_key(self, endpoint: str, params: dict) -> str:
        """Build a deterministic cache key from endpoint + params."""
        param_str = "&".join(f"{k}={v}" for k, v in sorted(params.items()))
        return f"{endpoint}?{param_str}"

    def _get_cached(self, key: str) -> Optional[dict]:
        """Return cached data if still valid, else None."""
        if key in self._cache:
            ts, data = self._cache[key]
            if time.time() - ts < CACHE_TTL:
                logger.debug("Cache hit for %s", key)
                return data
            else:
                del self._cache[key]
        return None

    def _set_cached(self, key: str, data: dict):
        """Store data in cache with current timestamp."""
        self._cache[key] = (time.time(), data)

    def _get(self, endpoint: str, params: dict) -> dict:
        """GET with caching, retry, and rate limiting."""
        cache_key = self._cache_key(endpoint, params)

        # Check cache first
        cached = self._get_cached(cache_key)
        if cached is not None:
            return cached

        # Retry loop
        for attempt in range(self._max_retries):
            try:
                self._wait_rate_limit()
                resp = requests.get(
                    f"{self.base_url}/{endpoint}",
                    headers=self.headers,
                    params=params,
                    timeout=30,
                )
                self._last_request_time = time.time()

                # Handle rate limit (429) with retry
                if resp.status_code == 429:
                    wait = self._retry_backoff ** (attempt + 1)
                    logger.warning("Rate limited (429), retrying in %.1fs (attempt %d/%d)",
                                   wait, attempt + 1, self._max_retries)
                    time.sleep(wait)
                    continue

                resp.raise_for_status()
                data = resp.json()

                # Cache successful response
                self._set_cached(cache_key, data)
                return data

            except (requests.RequestException, ValueError) as e:
                if attempt < self._max_retries - 1:
                    wait = self._retry_backoff ** attempt
                    logger.warning("API request failed for %s (attempt %d/%d): %s, retrying in %.1fs",
                                   endpoint, attempt + 1, self._max_retries, e, wait)
                    time.sleep(wait)
                else:
                    logger.error("API request failed for %s after %d retries: %s",
                                 endpoint, self._max_retries, e)
                    return {}

        return {}

    def get_team_statistics(self, team_id: int, league_id: int, season: int) -> dict:
        return self._get("teams/statistics",
                         {"team": team_id, "league": league_id, "season": season}).get("response", {})

    def get_fixtures(self, league_id: int, season: int, date: Optional[str] = None) -> list:
        params = {"league": league_id, "season": season}
        if date:
            params["date"] = date
        return self._get("fixtures", params).get("response", [])

    def get_head_to_head(self, team1_id: int, team2_id: int) -> list:
        return self._get("fixtures/headtohead",
                         {"h2h": f"{team1_id}-{team2_id}"}).get("response", [])

    def get_injuries(self, league_id: int, season: int) -> list:
        return self._get("injuries",
                         {"league": league_id, "season": season}).get("response", [])
