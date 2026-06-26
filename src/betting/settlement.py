"""Settlement — auto-resolve bet results and update P&L.

Resolves open positions by comparing the bet selection to the actual
match outcome.  Supports 1x2, totals, and prop markets.
"""

import logging
from typing import Dict, Optional

import pandas as pd

from src.betting.portfolio import Position, Portfolio

logger = logging.getLogger(__name__)


def settle_position(
    position: Position,
    home_goals: int,
    away_goals: int,
    extra: Optional[Dict] = None,
) -> str:
    """Determine the result of a position given match outcome.

    Args:
        position: The open bet position.
        home_goals: Actual home team goals.
        away_goals: Actual away team goals.
        extra: Additional context (cards, corners, etc. for prop bets).

    Returns:
        "win", "loss", or "push".
    """
    extra = extra or {}

    if position.market == "1x2":
        if position.selection == "home":
            return "win" if home_goals > away_goals else "loss"
        elif position.selection == "draw":
            return "win" if home_goals == away_goals else "loss"
        elif position.selection == "away":
            return "win" if away_goals > home_goals else "loss"

    elif position.market == "totals":
        total = home_goals + away_goals
        line_str = position.selection.split("_")  # e.g. ["over", "25"]
        if len(line_str) < 2:
            return "loss"

        side = line_str[0]
        line_val = int(line_str[1]) / 10  # "25" → 2.5

        if side == "over":
            if total > line_val:
                return "win"
            elif total == line_val:
                return "push"
            return "loss"
        elif side == "under":
            if total < line_val:
                return "win"
            elif total == line_val:
                return "push"
            return "loss"

    elif position.market == "cards":
        total_cards = extra.get("total_cards")
        if total_cards is None:
            logger.warning("No total_cards provided for cards settlement")
            return "loss"
        line = position.signal.line if position.signal else None
        if line is None:
            return "loss"
        if position.selection == "over":
            if total_cards > line:
                return "win"
            elif total_cards == line:
                return "push"
            return "loss"
        elif position.selection == "under":
            if total_cards < line:
                return "win"
            elif total_cards == line:
                return "push"
            return "loss"

    elif position.market == "corners":
        total_corners = extra.get("total_corners")
        if total_corners is None:
            logger.warning("No total_corners provided for corners settlement")
            return "loss"
        line = position.signal.line if position.signal else None
        if line is None:
            return "loss"
        if position.selection == "over":
            if total_corners > line:
                return "win"
            elif total_corners == line:
                return "push"
            return "loss"
        elif position.selection == "under":
            if total_corners < line:
                return "win"
            elif total_corners == line:
                return "push"
            return "loss"

    return "loss"


def settle_portfolio_from_matches(
    portfolio: Portfolio,
    matches: pd.DataFrame,
) -> int:
    """Auto-settle all open positions that have completed matches.

    Args:
        portfolio: Portfolio with open positions.
        matches: DataFrame of completed matches with home_team, away_team,
                 home_goals, away_goals.

    Returns:
        Number of positions settled.
    """
    if matches.empty or not portfolio.open_positions:
        return 0

    settled_count = 0
    for pos in portfolio.open_positions:
        teams = pos.match.split(" vs ")
        if len(teams) != 2:
            continue

        home_team, away_team = teams[0].strip(), teams[1].strip()

        match = matches[
            (matches["home_team"] == home_team) &
            (matches["away_team"] == away_team)
        ]
        if match.empty:
            continue

        m = match.iloc[0]
        hg = int(m["home_goals"])
        ag = int(m["away_goals"])

        extra = {}
        if "home_cards" in m and "away_cards" in m:
            extra["total_cards"] = int(m["home_cards"]) + int(m["away_cards"])
        if "home_corners" in m and "away_corners" in m:
            extra["total_corners"] = int(m["home_corners"]) + int(m["away_corners"])

        result = settle_position(pos, hg, ag, extra)
        portfolio.settle(pos.id, result)
        settled_count += 1

    logger.info("Settled %d positions from matches", settled_count)
    return settled_count
