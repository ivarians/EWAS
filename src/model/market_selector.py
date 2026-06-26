"""Market selector — finds betting markets where model edge exceeds bookmaker margin.

Scans all available markets (1x2, totals, cards, corners, props) and
returns a ranked list of BetSignal objects representing value bets.

A bet is considered +EV when:
    edge = model_prob - implied_prob > bookmaker_margin + min_edge_buffer

The selector uses league tier to estimate margin when actual odds
for all selections are not available.
"""

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from src.data.league_registry import bookmaker_margin_estimate, get_league
from src.model.props.base import PropPrediction
from src.model.staking import bayesian_kelly, kelly_point
from src.model.xg_predictor import _compute_prob_samples_vectorized

logger = logging.getLogger(__name__)

_MAX_GOALS = 10  # matches MAX_GOALS in settings; imported lazily to avoid circular


@dataclass
class BetSignal:
    """A value bet identified by the market selector."""
    match: str
    league: str
    market: str
    selection: str
    odds: float
    model_prob: float
    implied_prob: float
    edge: float
    margin: float
    kelly: float
    tier: int
    confidence: float = 0.0
    prob_samples: Optional[np.ndarray] = None
    context: dict = field(default_factory=dict)

    @property
    def is_value(self) -> bool:
        return self.edge > self.margin

    def __repr__(self):
        flag = "★" if self.is_value else " "
        return (
            f"{flag} {self.match:<35} {self.market:<12} {self.selection:<8} "
            f"@ {self.odds:.2f}  edge={self.edge:+.1%}  kelly={self.kelly:.2%}"
        )


class MarketSelector:
    """Scans markets and identifies value bets."""

    def __init__(
        self,
        min_edge: float = 0.01,
        max_kelly: float = 0.25,
        min_confidence: float = 0.0,
    ):
        self.min_edge = min_edge
        self.max_kelly = max_kelly
        self.min_confidence = min_confidence

    def scan_1x2(
        self,
        predictions: List[Dict],
        odds: List[Dict],
    ) -> List[BetSignal]:
        """Scan 1x2 (home/draw/away) market for value.

        Args:
            predictions: List of dicts with prob_home_win, prob_draw, prob_away_win, etc.
            odds: List of dicts with odds_home, odds_draw, odds_away, league, etc.
        """
        signals = []
        for pred, odd in zip(predictions, odds):
            league = odd.get("league", "unknown")
            league_info = get_league(league)
            tier = league_info.tier if league_info else 4
            margin_est = bookmaker_margin_estimate(tier)

            match = f"{odd.get('home_team', '?')} vs {odd.get('away_team', '?')}"

            for sel, prob_key, odds_key in [
                ("home", "prob_home_win", "odds_home"),
                ("draw", "prob_draw", "odds_draw"),
                ("away", "prob_away_win", "odds_away"),
            ]:
                model_prob = pred.get(prob_key, 0)
                book_odds = odd.get(odds_key)
                if book_odds is None or book_odds <= 0:
                    continue

                implied = 1.0 / book_odds
                edge = model_prob - implied

                # Derive posterior probability samples from lambda samples
                lh_samples = pred.get("lambda_home_samples")
                la_samples = pred.get("lambda_away_samples")
                if lh_samples is not None and la_samples is not None:
                    prob_samples_all = _compute_prob_samples_vectorized(
                        lh_samples, la_samples, _MAX_GOALS, pred.get("rho", 0),
                    )
                    col = {"home": 0, "draw": 1, "away": 2}[sel]
                    prob_samples = prob_samples_all[:, col]
                else:
                    prob_samples = np.array([model_prob])

                kelly = bayesian_kelly(book_odds, prob_samples, max_fraction=self.max_kelly)

                sig = BetSignal(
                    match=match,
                    league=league,
                    market="1x2",
                    selection=sel,
                    odds=book_odds,
                    model_prob=model_prob,
                    implied_prob=implied,
                    edge=edge,
                    margin=margin_est / 2,  # per-selection margin share
                    kelly=kelly,
                    tier=tier,
                    confidence=pred.get("edge_confidence", 0),
                    prob_samples=prob_samples,
                )
                signals.append(sig)

        return self._filter_signals(signals)

    def scan_totals(
        self,
        predictions: List[Dict],
        odds: List[Dict],
    ) -> List[BetSignal]:
        """Scan over/under totals market."""
        signals = []
        for pred, odd in zip(predictions, odds):
            league = odd.get("league", "unknown")
            league_info = get_league(league)
            tier = league_info.tier if league_info else 4
            margin_est = bookmaker_margin_estimate(tier)

            match = f"{odd.get('home_team', '?')} vs {odd.get('away_team', '?')}"

            for sel, prob_key, odds_key in [
                ("over_25", "prob_over_2_5", "odds_over_2_5"),
                ("under_25", "prob_under_2_5", "odds_under_2_5"),
                ("over_15", "prob_over_1_5", "odds_over_1_5"),
                ("under_15", "prob_under_1_5", "odds_under_1_5"),
            ]:
                model_prob = pred.get(prob_key)
                book_odds = odd.get(odds_key)
                if model_prob is None or book_odds is None or book_odds <= 0:
                    continue

                implied = 1.0 / book_odds
                edge = model_prob - implied
                kelly = kelly_point(book_odds, model_prob, max_fraction=self.max_kelly)

                sig = BetSignal(
                    match=match,
                    league=league,
                    market="totals",
                    selection=sel,
                    odds=book_odds,
                    model_prob=model_prob,
                    implied_prob=implied,
                    edge=edge,
                    margin=margin_est / 2,
                    kelly=kelly,
                    tier=tier,
                    confidence=pred.get("edge_confidence", 0),
                )
                signals.append(sig)

        return self._filter_signals(signals)

    def scan_props(
        self,
        prop_predictions: List[PropPrediction],
        odds: List[Dict],
        matches: List[str],
        leagues: List[str],
    ) -> List[BetSignal]:
        """Scan prop markets (cards, corners, player shots)."""
        signals = []
        for prop_pred, odd, match, league in zip(prop_predictions, odds, matches, leagues):
            league_info = get_league(league)
            tier = league_info.tier if league_info else 4
            margin_est = bookmaker_margin_estimate(tier)

            sel_odds_key = f"odds_{prop_pred.selection}"
            book_odds = odd.get(sel_odds_key)
            if book_odds is None or book_odds <= 0:
                continue

            implied = 1.0 / book_odds
            edge = prop_pred.probability - implied
            kelly = kelly_point(book_odds, prop_pred.probability, max_fraction=self.max_kelly)

            sig = BetSignal(
                match=match,
                league=league,
                market=prop_pred.market,
                selection=prop_pred.selection,
                odds=book_odds,
                model_prob=prop_pred.probability,
                implied_prob=implied,
                edge=edge,
                margin=margin_est / 2,
                kelly=kelly,
                tier=tier,
                confidence=prop_pred.confidence or 0,
            )
            signals.append(sig)

        return self._filter_signals(signals)

    def _filter_signals(self, signals: List[BetSignal]) -> List[BetSignal]:
        """Filter and sort by edge."""
        filtered = [
            s for s in signals
            if s.edge > self.min_edge
            and s.kelly > 0
            and s.confidence >= self.min_confidence
        ]
        filtered.sort(key=lambda s: s.edge * s.kelly, reverse=True)
        return filtered

    def format_signals(self, signals: List[BetSignal], top_n: int = 20) -> str:
        """Format signals as a readable report."""
        if not signals:
            return "No value bets found."

        lines = ["=" * 100, "VALUE BET SIGNALS", "=" * 100, ""]

        by_tier: Dict[int, List[BetSignal]] = {}
        for s in signals[:top_n]:
            by_tier.setdefault(s.tier, []).append(s)

        for tier in sorted(by_tier.keys()):
            tier_signals = by_tier[tier]
            lines.append(f"─ Tier {tier} (margin ~{bookmaker_margin_estimate(tier):.1%}) ─")
            for s in tier_signals:
                lines.append(f"  {s}")
            lines.append("")

        total_edge = sum(s.edge for s in signals[:top_n])
        avg_kelly = np.mean([s.kelly for s in signals[:top_n]]) if signals else 0
        lines.append(f"Top {min(top_n, len(signals))}: avg edge={total_edge / max(len(signals[:top_n]), 1):+.1%}  avg kelly={avg_kelly:.2%}")

        return "\n".join(lines)
