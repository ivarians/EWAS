import json
import logging
import re

import pandas as pd
import requests

logger = logging.getLogger(__name__)

# Understat league name mapping
LEAGUE_MAP = {
    "EPL": "EPL",
    "La Liga": "La_liga",
    "Bundesliga": "Bundesliga",
    "Serie A": "Serie_A",
    "Ligue 1": "Ligue_1",
    "RFPL": "RFPL",
}

_HEADERS = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36"}


def fetch_league_xg(league: str, season: int) -> pd.DataFrame:
    """Fetch completed match xG data from Understat for a given league/season.

    Returns a DataFrame with columns:
        home_team, away_team, home_goals, away_goals, xg_home, xg_away, date
    Returns an empty DataFrame on any error.
    """
    league_key = LEAGUE_MAP.get(league, league.replace(" ", "_"))
    url = f"https://understat.com/league/{league_key}/{season}"

    try:
        resp = requests.get(url, headers=_HEADERS, timeout=15)
        resp.raise_for_status()
    except requests.RequestException as e:
        logger.error("Understat request failed: %s", e)
        return pd.DataFrame()

    if "var datesData" not in resp.text:
        logger.error(
            "Understat page structure changed for %s %d — 'var datesData' not found. "
            "The site may have been redesigned; parser needs updating.",
            league, season,
        )
        return pd.DataFrame()

    # Data is embedded as JSON.parse('...') in a <script> block
    m = re.search(r"var datesData\s*=\s*JSON\.parse\('(.+?)'\)", resp.text)
    if not m:
        logger.error("Could not locate datesData JSON in Understat page for %s %d", league, season)
        return pd.DataFrame()

    try:
        # The string is unicode-escaped inside the JS literal
        json_str = m.group(1).encode().decode("unicode_escape")
        data = json.loads(json_str)
    except (json.JSONDecodeError, UnicodeDecodeError) as e:
        logger.error("Understat JSON parse error: %s", e)
        return pd.DataFrame()

    rows = []
    for match in data:
        if not match.get("isResult"):
            continue
        try:
            rows.append({
                "home_team": match["h"]["title"],
                "away_team": match["a"]["title"],
                "home_goals": int(match["goals"]["h"]),
                "away_goals": int(match["goals"]["a"]),
                "xg_home": float(match["xG"]["h"]),
                "xg_away": float(match["xG"]["a"]),
                "date": str(match["datetime"])[:10],
            })
        except (KeyError, ValueError, TypeError) as e:
            logger.warning("Skipping malformed match record: %s", e)

    if not rows:
        logger.warning("No completed matches in Understat response for %s %d", league, season)
        return pd.DataFrame()

    df = pd.DataFrame(rows)
    logger.info("Understat: fetched %d matches (%s %d)", len(df), league, season)
    return df
