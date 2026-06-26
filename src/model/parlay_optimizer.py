"""
Parlay (Express) Optimizer - finds optimal multi-match bets.
Considers both probability and value (expected value).
"""

import logging
from itertools import combinations
from typing import Dict, List

import numpy as np

logger = logging.getLogger(__name__)


class BetOption:
    """Represents a single betting option."""

    def __init__(self, match_id: str, home_team: str, away_team: str,
                 bet_type: str, odds: float, prob: float):
        """
        Args:
            match_id: Unique match identifier
            home_team: Home team name
            away_team: Away team name
            bet_type: Type of bet (W1, X, W2, O2.5, U2.5, O1.5, U1.5)
            odds: Bookmaker odds
            prob: Model probability
        """
        self.match_id = match_id
        self.home_team = home_team
        self.away_team = away_team
        self.bet_type = bet_type
        if odds <= 0:
            raise ValueError(f"odds must be positive, got {odds}")
        self.odds = odds
        self.prob = prob
        self.value = self._calculate_value()

    def _calculate_value(self) -> float:
        """Calculate expected value (EV)."""
        return (self.odds * self.prob) - 1.0

    def __repr__(self):
        return f"{self.home_team} vs {self.away_team}: {self.bet_type} @{self.odds:.2f} (EV: {self.value:+.1%})"


class Parlay:
    """Represents a parlay (express) bet."""

    def __init__(self, bets: List[BetOption]):
        self.bets = bets
        self.total_odds = np.prod([b.odds for b in bets])
        self.total_prob = np.prod([b.prob for b in bets])
        self.expected_value = (self.total_odds * self.total_prob) - 1.0
        self.kelly_fraction = self._calculate_kelly()

    def _calculate_kelly(self) -> float:
        """Calculate Kelly criterion fraction.

        Uses fractional Kelly adjusted for number of legs to account for the
        fact that parlay legs are rarely perfectly independent.
        """
        if self.expected_value <= 0:
            return 0.0
        # Full Kelly = (odds * prob - 1) / (odds - 1)
        kelly = self.expected_value / (self.total_odds - 1)
        # Conservative fractional Kelly: divide by number of legs
        # (correlation between matches → higher variance → lower bet size)
        fractional = kelly / max(len(self.bets), 1)
        return max(0.0, min(0.25, float(fractional)))

    def __repr__(self):
        return (f"Parlay ({len(self.bets)} legs): "
                f"Odds={self.total_odds:.2f}, "
                f"Prob={self.total_prob:.1%}, "
                f"EV={self.expected_value:+.1%}, "
                f"Kelly={self.kelly_fraction:.2%}")


class ParlayOptimizer:
    """Optimizer for finding best parlay bets."""

    def __init__(self, min_value: float = 0.05, min_prob: float = 0.10,
                 min_leg_prob: float = 0.40, max_legs: int = 5):
        """
        Args:
            min_value: Minimum expected value (EV) for parlay (default 5%)
            min_prob: Minimum total probability for parlay (default 10%)
            min_leg_prob: Minimum probability for single leg (default 40%)
            max_legs: Maximum number of legs in parlay (default 5)
        """
        self.min_value = min_value
        self.min_prob = min_prob
        self.min_leg_prob = min_leg_prob
        self.max_legs = max_legs

    def create_bet_options(self, predictions: List[Dict]) -> List[BetOption]:
        """Create bet options from match predictions.
        
        Args:
            predictions: List of prediction dicts with keys:
                - match_id, home_team, away_team
                - prob_home_win, prob_draw, prob_away_win
                - prob_over_2_5, prob_under_2_5
                - prob_over_1_5, prob_under_1_5
                - odds_home, odds_draw, odds_away
                - odds_over_2_5, odds_under_2_5
                - odds_over_1_5, odds_under_1_5
        
        Returns:
            List of BetOption objects
        """
        options = []

        for pred in predictions:
            match_id = pred.get("match_id", f"{pred['home_team']}_vs_{pred['away_team']}")
            home = pred["home_team"]
            away = pred["away_team"]

            # Main outcomes (W1, X, W2)
            if "odds_home" in pred and pred["odds_home"]:
                options.append(BetOption(
                    match_id, home, away, "П1",
                    pred["odds_home"], pred["prob_home_win"]
                ))

            if "odds_draw" in pred and pred["odds_draw"]:
                options.append(BetOption(
                    match_id, home, away, "X",
                    pred["odds_draw"], pred["prob_draw"]
                ))

            if "odds_away" in pred and pred["odds_away"]:
                options.append(BetOption(
                    match_id, home, away, "П2",
                    pred["odds_away"], pred["prob_away_win"]
                ))

            # Totals
            if "odds_over_2_5" in pred and pred["odds_over_2_5"]:
                options.append(BetOption(
                    match_id, home, away, "ТБ2.5",
                    pred["odds_over_2_5"], pred["prob_over_2_5"]
                ))

            if "odds_under_2_5" in pred and pred["odds_under_2_5"]:
                options.append(BetOption(
                    match_id, home, away, "ТМ2.5",
                    pred["odds_under_2_5"], pred["prob_under_2_5"]
                ))

            if "odds_over_1_5" in pred and pred["odds_over_1_5"]:
                options.append(BetOption(
                    match_id, home, away, "ТБ1.5",
                    pred["odds_over_1_5"], pred["prob_over_1_5"]
                ))

            if "odds_under_1_5" in pred and pred["odds_under_1_5"]:
                options.append(BetOption(
                    match_id, home, away, "ТМ1.5",
                    pred["odds_under_1_5"], pred["prob_under_1_5"]
                ))

        return options

    def filter_value_bets(self, options: List[BetOption]) -> List[BetOption]:
        """Filter options to only value bets with sufficient probability."""
        return [
            opt for opt in options
            if opt.value > 0 and opt.prob >= self.min_leg_prob
        ]

    def find_optimal_parlays(self, options: List[BetOption],
                            n_legs: int = 3) -> List[Parlay]:
        """Find optimal parlays with n legs.
        
        Args:
            options: List of bet options
            n_legs: Number of legs in parlay (3-5)
        
        Returns:
            List of Parlay objects sorted by expected value
        """
        if n_legs < 2 or n_legs > self.max_legs:
            raise ValueError(f"n_legs must be between 2 and {self.max_legs}")

        # Filter to value bets
        value_bets = self.filter_value_bets(options)

        if len(value_bets) < n_legs:
            logger.warning("Not enough value bets (%d) for %d-leg parlay", len(value_bets), n_legs)
            return []

        # Group by match to avoid multiple bets on same match
        match_groups = {}
        for bet in value_bets:
            if bet.match_id not in match_groups:
                match_groups[bet.match_id] = []
            match_groups[bet.match_id].append(bet)

        # Select best bet per match
        best_per_match = []
        for match_id, bets in match_groups.items():
            # Sort by value, take best
            best = max(bets, key=lambda b: b.value)
            best_per_match.append(best)

        if len(best_per_match) < n_legs:
            logger.warning("Not enough matches (%d) for %d-leg parlay", len(best_per_match), n_legs)
            return []

        # Generate all combinations
        parlays = []
        for combo in combinations(best_per_match, n_legs):
            parlay = Parlay(list(combo))

            # Filter by criteria
            if (parlay.expected_value >= self.min_value and
                parlay.total_prob >= self.min_prob):
                parlays.append(parlay)

        # Sort by expected value
        parlays.sort(key=lambda p: p.expected_value, reverse=True)

        return parlays

    def optimize_round(self, predictions: List[Dict],
                      min_legs: int = 3, max_legs: int = 5,
                      top_n: int = 5) -> Dict:
        """Find optimal parlays for a round of matches.
        
        Args:
            predictions: List of match predictions with odds
            min_legs: Minimum number of legs (default 3)
            max_legs: Maximum number of legs (default 5)
            top_n: Number of top parlays to return per leg count
        
        Returns:
            Dict with results for each leg count
        """
        options = self.create_bet_options(predictions)

        logger.info("Created %d bet options from %d matches", len(options), len(predictions))

        value_bets = self.filter_value_bets(options)
        logger.info("Found %d value bets", len(value_bets))

        results = {
            "total_options": len(options),
            "value_bets": len(value_bets),
            "parlays": {}
        }

        for n_legs in range(min_legs, max_legs + 1):
            parlays = self.find_optimal_parlays(options, n_legs)
            results["parlays"][n_legs] = parlays[:top_n]
            logger.info("Found %d valid %d-leg parlays", len(parlays), n_legs)

        return results

    def format_results(self, results: Dict) -> str:
        """Format optimization results as readable string."""
        lines = []
        lines.append("=" * 80)
        lines.append("ОПТИМИЗАЦИЯ ЭКСПРЕССОВ")
        lines.append("=" * 80)
        lines.append(f"Всего вариантов ставок: {results['total_options']}")
        lines.append(f"Value-ставок (EV > 0): {results['value_bets']}")
        lines.append("")

        for n_legs, parlays in results["parlays"].items():
            lines.append(f"\n{'=' * 80}")
            lines.append(f"ЭКСПРЕССЫ НА {n_legs} МАТЧА")
            lines.append(f"{'=' * 80}")

            if not parlays:
                lines.append("Не найдено подходящих экспрессов")
                continue

            for i, parlay in enumerate(parlays, 1):
                lines.append(f"\n#{i}. {parlay}")
                lines.append(f"   Рекомендуемая ставка (Kelly): {parlay.kelly_fraction:.1%} банка")
                lines.append("   Состав:")
                for j, bet in enumerate(parlay.bets, 1):
                    lines.append(f"      {j}. {bet}")
                lines.append("")

        return "\n".join(lines)


def calculate_totals_probabilities(prob_matrix: np.ndarray) -> Dict[str, float]:
    """Calculate probabilities for totals from score probability matrix.
    
    Args:
        prob_matrix: Matrix of score probabilities [home_goals, away_goals]
    
    Returns:
        Dict with probabilities for O/U 1.5 and 2.5
    """
    total_goals = np.zeros((prob_matrix.shape[0], prob_matrix.shape[1]))
    for i in range(prob_matrix.shape[0]):
        for j in range(prob_matrix.shape[1]):
            total_goals[i, j] = i + j

    # Over/Under 1.5
    prob_over_1_5 = prob_matrix[total_goals > 1.5].sum()
    prob_under_1_5 = prob_matrix[total_goals <= 1.5].sum()

    # Over/Under 2.5
    prob_over_2_5 = prob_matrix[total_goals > 2.5].sum()
    prob_under_2_5 = prob_matrix[total_goals <= 2.5].sum()

    return {
        "prob_over_1_5": float(prob_over_1_5),
        "prob_under_1_5": float(prob_under_1_5),
        "prob_over_2_5": float(prob_over_2_5),
        "prob_under_2_5": float(prob_under_2_5),
    }

# Made with Bob
