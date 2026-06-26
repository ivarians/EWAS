"""League registry — maps league codes to data sources and metadata.

Central source of truth for which leagues are tracked, where their data
comes from, and what markets are available for each.

Tier system (by bookmaker margin / edge potential):
    tier_1 — Top leagues, low margin (~2%), low edge potential
    tier_2 — Second divisions, medium margin (~4%), moderate edge
    tier_3 — Lower leagues, high margin (~6%), high edge potential
    tier_4 — Minor leagues / props, very high margin (~8%+), best edge
"""

import logging
from dataclasses import dataclass
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)


@dataclass
class LeagueInfo:
    code: str
    name: str
    country: str
    tier: int  # 1 (top) to 4 (minor)
    fbref_code: Optional[str] = None
    understat_name: Optional[str] = None
    thesportsdb_name: Optional[str] = None
    api_football_id: Optional[int] = None
    odds_api_sport: Optional[str] = None
    has_xg: bool = False
    season_start_month: int = 8
    n_teams: int = 20


_REGISTRY: Dict[str, LeagueInfo] = {
    # ── Tier 1: Top leagues (low margin, low edge) ──
    "EPL": LeagueInfo(
        code="EPL", name="Premier League", country="England", tier=1,
        fbref_code="EPL", understat_name="EPL",
        thesportsdb_name="English Premier League",
        api_football_id=39, odds_api_sport="soccer_epl",
        has_xg=True, n_teams=20,
    ),
    "La_Liga": LeagueInfo(
        code="La_Liga", name="La Liga", country="Spain", tier=1,
        fbref_code="La_Liga", understat_name="La Liga",
        thesportsdb_name="Spanish La Liga",
        api_football_id=140, odds_api_sport="soccer_spain_la_liga",
        has_xg=True, n_teams=20,
    ),
    "Bundesliga": LeagueInfo(
        code="Bundesliga", name="Bundesliga", country="Germany", tier=1,
        fbref_code="Bundesliga", understat_name="Bundesliga",
        thesportsdb_name="German Bundesliga",
        api_football_id=78, odds_api_sport="soccer_germany_bundesliga",
        has_xg=True, n_teams=18,
    ),
    "Serie_A": LeagueInfo(
        code="Serie_A", name="Serie A", country="Italy", tier=1,
        fbref_code="Serie_A", understat_name="Serie A",
        thesportsdb_name="Italian Serie A",
        api_football_id=135, odds_api_sport="soccer_italy_serie_a",
        has_xg=True, n_teams=20,
    ),
    "Ligue_1": LeagueInfo(
        code="Ligue_1", name="Ligue 1", country="France", tier=1,
        fbref_code="Ligue_1", understat_name="Ligue 1",
        thesportsdb_name="French Ligue 1",
        api_football_id=61, odds_api_sport="soccer_france_ligue_one",
        has_xg=True, n_teams=18,
    ),

    # ── Tier 2: Second divisions (medium margin, moderate edge) ──
    "Championship": LeagueInfo(
        code="Championship", name="Championship", country="England", tier=2,
        fbref_code="Championship",
        thesportsdb_name="English Championship",
        api_football_id=40, odds_api_sport="soccer_england_championship",
        has_xg=True, n_teams=24,
    ),
    "La_Liga_2": LeagueInfo(
        code="La_Liga_2", name="La Liga 2", country="Spain", tier=2,
        fbref_code="La_Liga_2",
        api_football_id=141,
        has_xg=True, n_teams=22,
    ),
    "Bundesliga_2": LeagueInfo(
        code="Bundesliga_2", name="2. Bundesliga", country="Germany", tier=2,
        fbref_code="Bundesliga_2",
        api_football_id=79,
        has_xg=True, n_teams=18,
    ),
    "Serie_B": LeagueInfo(
        code="Serie_B", name="Serie B", country="Italy", tier=2,
        fbref_code="Serie_B",
        api_football_id=136,
        has_xg=True, n_teams=20,
    ),
    "Ligue_2": LeagueInfo(
        code="Ligue_2", name="Ligue 2", country="France", tier=2,
        fbref_code="Ligue_2",
        api_football_id=62,
        has_xg=True, n_teams=18,
    ),

    # ── Tier 3: Lower leagues (high margin, high edge) ──
    "League_One": LeagueInfo(
        code="League_One", name="League One", country="England", tier=3,
        fbref_code="League_One",
        api_football_id=41,
        has_xg=True, n_teams=24,
    ),
    "League_Two": LeagueInfo(
        code="League_Two", name="League Two", country="England", tier=3,
        fbref_code="League_Two",
        api_football_id=42,
        has_xg=True, n_teams=24,
    ),
    "Primeira": LeagueInfo(
        code="Primeira", name="Primeira Liga", country="Portugal", tier=3,
        fbref_code="Primeira",
        thesportsdb_name="Portuguese Primeira Liga",
        api_football_id=94, odds_api_sport="soccer_portugal_primeira_liga",
        has_xg=True, n_teams=18,
    ),
    "Eredivisie": LeagueInfo(
        code="Eredivisie", name="Eredivisie", country="Netherlands", tier=3,
        fbref_code="Eredivisie",
        thesportsdb_name="Dutch Eredivisie",
        api_football_id=88, odds_api_sport="soccer_netherlands_eredivisie",
        has_xg=True, n_teams=18,
    ),
    "SPL": LeagueInfo(
        code="SPL", name="Scottish Premiership", country="Scotland", tier=3,
        fbref_code="SPL",
        api_football_id=179, odds_api_sport="soccer_scotland_premiership",
        has_xg=True, n_teams=12,
    ),

    # ── Tier 4: Minor / exotic (very high margin, best edge) ──
    "MLS": LeagueInfo(
        code="MLS", name="Major League Soccer", country="USA", tier=4,
        fbref_code="MLS",
        api_football_id=253, odds_api_sport="soccer_usa_mls",
        has_xg=True, n_teams=29,
    ),
    "J1": LeagueInfo(
        code="J1", name="J1 League", country="Japan", tier=4,
        api_football_id=98,
        has_xg=False, n_teams=18,
    ),
    "Brasileirao": LeagueInfo(
        code="Brasileirao", name="Brasileirão", country="Brazil", tier=4,
        api_football_id=71,
        has_xg=False, n_teams=20,
    ),
    "Super_Lig": LeagueInfo(
        code="Super_Lig", name="Süper Lig", country="Turkey", tier=4,
        api_football_id=203,
        has_xg=False, n_teams=20,
    ),
}


def get_league(code: str) -> Optional[LeagueInfo]:
    return _REGISTRY.get(code)


def get_leagues_by_tier(tier: int) -> List[LeagueInfo]:
    return [info for info in _REGISTRY.values() if info.tier == tier]


def get_all_leagues() -> Dict[str, LeagueInfo]:
    return dict(_REGISTRY)


def get_leagues_with_xg() -> List[str]:
    return [code for code, info in _REGISTRY.items() if info.has_xg]


def get_leagues_with_odds() -> List[str]:
    return [code for code, info in _REGISTRY.items() if info.odds_api_sport]


def best_edge_leagues(min_tier: int = 2) -> List[str]:
    """Return leagues with highest edge potential (tier >= min_tier)."""
    return [
        code for code, info in _REGISTRY.items()
        if info.tier >= min_tier and info.has_xg
    ]


def bookmaker_margin_estimate(tier: int) -> float:
    """Estimated bookmaker margin by league tier."""
    return {1: 0.020, 2: 0.035, 3: 0.050, 4: 0.080}.get(tier, 0.05)
