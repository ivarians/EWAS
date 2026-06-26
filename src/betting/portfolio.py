"""Portfolio management — bankroll allocation with risk constraints.

Implements:
    - Max exposure cap (e.g. 10% of bankroll across all open bets)
    - Per-cluster limit (matches in same league/weekend are correlated)
    - Max drawdown circuit breaker (stop betting if DD > threshold)
    - Fractional Kelly with bankroll scaling
    - Bet tracking ledger (open positions, settled P&L, rolling stats)
"""

import logging
from dataclasses import dataclass
from datetime import datetime
from typing import Dict, List, Optional

from src.model.market_selector import BetSignal

logger = logging.getLogger(__name__)


@dataclass
class Position:
    """An open or settled bet."""
    id: str
    match: str
    league: str
    market: str
    selection: str
    odds: float
    stake: float
    kelly: float
    edge: float
    opened_at: str = ""
    settled: bool = False
    result: Optional[str] = None  # "win" | "loss" | "push"
    pnl: Optional[float] = None
    signal: Optional[BetSignal] = None

    @property
    def potential_return(self) -> float:
        return self.stake * (self.odds - 1) if self.result is None else 0.0


@dataclass
class PortfolioConfig:
    """Risk management parameters."""
    max_total_exposure: float = 0.10  # max 10% of bankroll in open bets
    max_per_cluster: float = 0.04    # max 4% per correlated cluster
    max_drawdown: float = 0.15       # stop betting after 15% drawdown
    min_bankroll: float = 100.0      # minimum bankroll to keep operating
    kelly_fraction: float = 0.50     # half-Kelly by default
    max_single_bet: float = 0.025    # max 2.5% on any single bet
    cooldown_after_loss_streak: int = 5  # pause after 5 consecutive losses


class Portfolio:
    """Bankroll management with risk constraints.

    Tracks open positions, settled P&L, and enforces exposure limits
    before accepting new bets.
    """

    def __init__(self, initial_bankroll: float = 1000.0, config: Optional[PortfolioConfig] = None):
        self.initial_bankroll = initial_bankroll
        self.bankroll = initial_bankroll
        self.config = config or PortfolioConfig()
        self._positions: List[Position] = []
        self._peak = initial_bankroll
        self._loss_streak = 0

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def open_positions(self) -> List[Position]:
        return [p for p in self._positions if not p.settled]

    @property
    def settled_positions(self) -> List[Position]:
        return [p for p in self._positions if p.settled]

    @property
    def total_exposure(self) -> float:
        return sum(p.stake for p in self.open_positions)

    @property
    def exposure_pct(self) -> float:
        return self.total_exposure / self.bankroll if self.bankroll > 0 else 0.0

    @property
    def drawdown(self) -> float:
        return (self._peak - self.bankroll) / self._peak if self._peak > 0 else 0.0

    @property
    def total_pnl(self) -> float:
        return sum(p.pnl or 0 for p in self.settled_positions)

    @property
    def roi(self) -> float:
        total_staked = sum(p.stake for p in self.settled_positions)
        return self.total_pnl / total_staked if total_staked > 0 else 0.0

    @property
    def win_rate(self) -> float:
        wins = sum(1 for p in self.settled_positions if p.result == "win")
        total = len(self.settled_positions)
        return wins / total if total > 0 else 0.0

    @property
    def is_betting_active(self) -> bool:
        if self.bankroll < self.config.min_bankroll:
            return False
        if self.drawdown > self.config.max_drawdown:
            return False
        if self._loss_streak >= self.config.cooldown_after_loss_streak:
            return False
        return True

    # ------------------------------------------------------------------
    # Allocation
    # ------------------------------------------------------------------

    def allocate(self, signals: List[BetSignal]) -> List[Position]:
        """Convert signals to positions with risk-adjusted stake sizing.

        Applies:
        1. Kelly fraction scaling
        2. Per-bet cap
        3. Cluster correlation grouping (same league = correlated)
        4. Total exposure cap
        5. Drawdown circuit breaker
        """
        if not self.is_betting_active:
            logger.warning(
                "Betting inactive: bankroll=%.2f DD=%.1f%% loss_streak=%d",
                self.bankroll, self.drawdown * 100, self._loss_streak,
            )
            return []

        if not signals:
            return []

        clusters = self._cluster_signals(signals)
        positions: List[Position] = []

        for cluster_key, cluster_signals in clusters.items():
            cluster_budget = self.bankroll * self.config.max_per_cluster
            cluster_allocated = 0.0

            for sig in cluster_signals:
                kelly_stake = sig.kelly * self.config.kelly_fraction * self.bankroll
                max_bet = self.bankroll * self.config.max_single_bet
                stake = min(kelly_stake, max_bet)
                if stake <= 0:
                    continue

                remaining_cluster = cluster_budget - cluster_allocated
                remaining_total = (self.bankroll * self.config.max_total_exposure) - self.total_exposure
                stake = min(stake, remaining_cluster, remaining_total)

                if stake < self.bankroll * 0.001:  # dust filter
                    continue

                pos = Position(
                    id=f"pos_{len(self._positions)}_{datetime.now().strftime('%H%M%S')}",
                    match=sig.match,
                    league=sig.league,
                    market=sig.market,
                    selection=sig.selection,
                    odds=sig.odds,
                    stake=stake,
                    kelly=sig.kelly,
                    edge=sig.edge,
                    opened_at=datetime.now().isoformat(),
                    signal=sig,
                )
                positions.append(pos)
                self._positions.append(pos)
                cluster_allocated += stake

                logger.info(
                    "Allocated: %s %s @ %.2f stake=%.2f edge=%+.1f%%",
                    pos.match, pos.selection, pos.odds, stake, pos.edge * 100,
                )

        logger.info(
            "Portfolio: %d positions, exposure=%.2f/%.2f (%.1f%%)",
            len(positions), self.total_exposure,
            self.bankroll * self.config.max_total_exposure,
            self.exposure_pct * 100,
        )
        return positions

    def _cluster_signals(self, signals: List[BetSignal]) -> Dict[str, List[BetSignal]]:
        """Group signals by correlated clusters (same league).

        Matches in the same league on the same weekend are correlated
        (shared weather, referee pool, scheduling congestion).  Currently
        we cluster by league only; a future enhancement could add date
        proximity.
        """
        clusters: Dict[str, List[BetSignal]] = {}
        for sig in signals:
            key = f"{sig.league}"
            clusters.setdefault(key, []).append(sig)
        return clusters

    # ------------------------------------------------------------------
    # Settlement
    # ------------------------------------------------------------------

    def settle(self, position_id: str, result: str) -> Optional[float]:
        """Settle a position and update bankroll.

        Args:
            position_id: Position ID to settle.
            result: "win", "loss", or "push".

        Returns:
            P&L for this position, or None if not found.
        """
        pos = next((p for p in self._positions if p.id == position_id and not p.settled), None)
        if pos is None:
            return None

        pos.settled = True
        pos.result = result

        if result == "win":
            pos.pnl = pos.stake * (pos.odds - 1)
            self.bankroll += pos.pnl
            self._loss_streak = 0
        elif result == "loss":
            pos.pnl = -pos.stake
            self.bankroll += pos.pnl
            self._loss_streak += 1
        elif result == "push":
            pos.pnl = 0.0
        else:
            pos.pnl = 0.0

        self._peak = max(self._peak, self.bankroll)

        logger.info(
            "Settled %s: %s pnl=%+.2f bankroll=%.2f",
            position_id, result, pos.pnl or 0, self.bankroll,
        )
        return pos.pnl

    # ------------------------------------------------------------------
    # Reporting
    # ------------------------------------------------------------------

    def summary(self) -> Dict:
        settled = self.settled_positions
        wins = [p for p in settled if p.result == "win"]
        losses = [p for p in settled if p.result == "loss"]

        by_market: Dict[str, Dict] = {}
        for p in settled:
            m = p.market
            if m not in by_market:
                by_market[m] = {"bets": 0, "pnl": 0.0, "wins": 0}
            by_market[m]["bets"] += 1
            by_market[m]["pnl"] += p.pnl or 0
            if p.result == "win":
                by_market[m]["wins"] += 1

        by_league: Dict[str, Dict] = {}
        for p in settled:
            lg = p.league
            if lg not in by_league:
                by_league[lg] = {"bets": 0, "pnl": 0.0, "wins": 0}
            by_league[lg]["bets"] += 1
            by_league[lg]["pnl"] += p.pnl or 0
            if p.result == "win":
                by_league[lg]["wins"] += 1

        return {
            "bankroll": round(self.bankroll, 2),
            "initial_bankroll": self.initial_bankroll,
            "total_pnl": round(self.total_pnl, 2),
            "roi": round(self.roi * 100, 2),
            "drawdown": round(self.drawdown * 100, 2),
            "win_rate": round(self.win_rate * 100, 1),
            "total_bets": len(settled),
            "wins": len(wins),
            "losses": len(losses),
            "open_positions": len(self.open_positions),
            "exposure": round(self.total_exposure, 2),
            "exposure_pct": round(self.exposure_pct * 100, 1),
            "is_active": self.is_betting_active,
            "loss_streak": self._loss_streak,
            "by_market": by_market,
            "by_league": by_league,
        }

    def format_summary(self) -> str:
        s = self.summary()
        lines = [
            "=" * 60,
            "PORTFOLIO SUMMARY",
            "=" * 60,
            f"Bankroll:          {s['bankroll']:.2f} (start: {s['initial_bankroll']:.2f})",
            f"Total P&L:         {s['total_pnl']:+.2f}",
            f"ROI:               {s['roi']:+.1f}%",
            f"Drawdown:          {s['drawdown']:.1f}%",
            f"Win rate:          {s['win_rate']:.1f}% ({s['wins']}/{s['total_bets']})",
            f"Open positions:    {s['open_positions']}",
            f"Exposure:          {s['exposure']:.2f} ({s['exposure_pct']:.1f}%)",
            f"Betting active:    {'✓' if s['is_active'] else '✗'}",
            f"Loss streak:       {s['loss_streak']}",
        ]
        if s["by_market"]:
            lines.append("")
            lines.append("By market:")
            for m, stats in s["by_market"].items():
                wr = stats["wins"] / stats["bets"] * 100 if stats["bets"] > 0 else 0
                lines.append(f"  {m:<12} {stats['bets']:>4} bets  P&L {stats['pnl']:+.2f}  WR {wr:.0f}%")
        if s["by_league"]:
            lines.append("")
            lines.append("By league:")
            for lg, stats in s["by_league"].items():
                wr = stats["wins"] / stats["bets"] * 100 if stats["bets"] > 0 else 0
                lines.append(f"  {lg:<15} {stats['bets']:>4} bets  P&L {stats['pnl']:+.2f}  WR {wr:.0f}%")
        lines.append("=" * 60)
        return "\n".join(lines)
