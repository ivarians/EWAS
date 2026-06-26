"""Tests for portfolio management, settlement, and drift detection."""

import numpy as np
import pandas as pd
import pytest

from src.betting.portfolio import Portfolio, PortfolioConfig, Position
from src.betting.settlement import settle_position, settle_portfolio_from_matches
from src.model.market_selector import BetSignal
from src.monitoring.drift import (
    compute_rolling_brier,
    detect_drift,
    detect_calibration_drift,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def signals():
    """Bet signals for testing allocation."""
    return [
        BetSignal(
            match="Arsenal vs Chelsea", league="EPL", market="1x2",
            selection="home", odds=2.10, model_prob=0.60, implied_prob=0.476,
            edge=0.124, margin=0.01, kelly=0.15, tier=1, confidence=0.7,
        ),
        BetSignal(
            match="Leeds vs Brighton", league="Championship", market="1x2",
            selection="away", odds=2.50, model_prob=0.50, implied_prob=0.40,
            edge=0.10, margin=0.017, kelly=0.12, tier=2, confidence=0.6,
        ),
        BetSignal(
            match="Arsenal vs Chelsea", league="EPL", market="totals",
            selection="over_25", odds=1.95, model_prob=0.60, implied_prob=0.513,
            edge=0.087, margin=0.01, kelly=0.10, tier=1, confidence=0.5,
        ),
    ]


@pytest.fixture
def portfolio():
    return Portfolio(initial_bankroll=1000.0, config=PortfolioConfig(
        max_total_exposure=0.10,
        max_per_cluster=0.04,
        max_single_bet=0.025,
        kelly_fraction=0.50,
    ))


# ---------------------------------------------------------------------------
# Portfolio tests
# ---------------------------------------------------------------------------


class TestPortfolio:
    def test_initial_state(self, portfolio):
        assert portfolio.bankroll == 1000.0
        assert portfolio.total_exposure == 0
        assert portfolio.is_betting_active

    def test_allocate_creates_positions(self, portfolio, signals):
        positions = portfolio.allocate(signals)
        assert len(positions) > 0
        assert portfolio.total_exposure > 0

    def test_total_exposure_cap(self, portfolio, signals):
        """Total exposure should not exceed max_total_exposure."""
        portfolio.allocate(signals)
        max_exposure = portfolio.bankroll * portfolio.config.max_total_exposure
        assert portfolio.total_exposure <= max_exposure + 0.01

    def test_single_bet_cap(self, portfolio, signals):
        """No single bet should exceed max_single_bet."""
        positions = portfolio.allocate(signals)
        max_bet = portfolio.bankroll * portfolio.config.max_single_bet
        for pos in positions:
            assert pos.stake <= max_bet + 0.01

    def test_cluster_limit(self, portfolio, signals):
        """Same-league bets are clustered; total per cluster ≤ max_per_cluster."""
        positions = portfolio.allocate(signals)
        epl_positions = [p for p in positions if p.league == "EPL"]
        epl_stake = sum(p.stake for p in epl_positions)
        max_cluster = portfolio.bankroll * portfolio.config.max_per_cluster
        assert epl_stake <= max_cluster + 0.01

    def test_settle_win(self, portfolio, signals):
        positions = portfolio.allocate(signals)
        if not positions:
            return
        pos = positions[0]
        pnl = portfolio.settle(pos.id, "win")
        assert pnl is not None
        assert pnl > 0
        assert portfolio.bankroll > portfolio.initial_bankroll

    def test_settle_loss(self, portfolio, signals):
        positions = portfolio.allocate(signals)
        if not positions:
            return
        pos = positions[0]
        pnl = portfolio.settle(pos.id, "loss")
        assert pnl is not None
        assert pnl < 0
        assert portfolio.bankroll < portfolio.initial_bankroll

    def test_settle_push(self, portfolio, signals):
        positions = portfolio.allocate(signals)
        if not positions:
            return
        pos = positions[0]
        pnl = portfolio.settle(pos.id, "push")
        assert pnl == 0.0

    def test_drawdown_circuit_breaker(self, portfolio):
        """Betting should stop after max drawdown."""
        portfolio.bankroll = 800.0  # 20% drawdown from 1000
        portfolio._peak = 1000.0
        assert not portfolio.is_betting_active

    def test_loss_streak_cooldown(self, portfolio):
        """Betting should pause after N consecutive losses."""
        portfolio._loss_streak = 5
        assert not portfolio.is_betting_active

    def test_loss_streak_resets_on_win(self, portfolio, signals):
        positions = portfolio.allocate(signals)
        if not positions:
            return
        portfolio._loss_streak = 3
        portfolio.settle(positions[0].id, "win")
        assert portfolio._loss_streak == 0

    def test_summary_has_all_fields(self, portfolio, signals):
        portfolio.allocate(signals)
        s = portfolio.summary()
        assert "bankroll" in s
        assert "total_pnl" in s
        assert "roi" in s
        assert "drawdown" in s
        assert "win_rate" in s
        assert "by_market" in s
        assert "by_league" in s

    def test_format_summary(self, portfolio, signals):
        portfolio.allocate(signals)
        report = portfolio.format_summary()
        assert "PORTFOLIO" in report
        assert "Bankroll" in report


# ---------------------------------------------------------------------------
# Settlement tests
# ---------------------------------------------------------------------------


class TestSettlement:
    @pytest.fixture
    def position_1x2_home(self):
        return Position(
            id="p1", match="Arsenal vs Chelsea", league="EPL",
            market="1x2", selection="home", odds=2.10,
            stake=25, kelly=0.15, edge=0.12,
        )

    @pytest.fixture
    def position_totals_over(self):
        sig = BetSignal(
            match="A vs B", league="EPL", market="totals",
            selection="over_25", odds=1.95, model_prob=0.60,
            implied_prob=0.513, edge=0.087, margin=0.01, kelly=0.10, tier=1,
        )
        return Position(
            id="p2", match="A vs B", league="EPL",
            market="totals", selection="over_25", odds=1.95,
            stake=20, kelly=0.10, edge=0.087, signal=sig,
        )

    def test_settle_1x2_home_win(self, position_1x2_home):
        result = settle_position(position_1x2_home, home_goals=2, away_goals=1)
        assert result == "win"

    def test_settle_1x2_home_loss(self, position_1x2_home):
        result = settle_position(position_1x2_home, home_goals=0, away_goals=1)
        assert result == "loss"

    def test_settle_1x2_draw(self, position_1x2_home):
        result = settle_position(position_1x2_home, home_goals=1, away_goals=1)
        assert result == "loss"  # bet was on home, not draw

    def test_settle_totals_over_win(self, position_totals_over):
        result = settle_position(position_totals_over, home_goals=2, away_goals=1)
        assert result == "win"  # 3 > 2.5

    def test_settle_totals_under(self, position_totals_over):
        result = settle_position(position_totals_over, home_goals=1, away_goals=0)
        assert result == "loss"  # 1 < 2.5

    def test_settle_portfolio_from_matches(self, portfolio, signals):
        positions = portfolio.allocate(signals)
        if not positions:
            return

        matches = pd.DataFrame({
            "home_team": ["Arsenal"],
            "away_team": ["Chelsea"],
            "home_goals": [2],
            "away_goals": [1],
        })
        n = settle_portfolio_from_matches(portfolio, matches)
        assert n > 0

    def test_settle_cards(self):
        sig = BetSignal(
            match="A vs B", league="EPL", market="cards",
            selection="over", odds=1.85, model_prob=0.55,
            implied_prob=0.541, edge=0.009, margin=0.01, kelly=0.02, tier=1,
        )
        sig.line = 3.5
        pos = Position(
            id="p3", match="A vs B", league="EPL",
            market="cards", selection="over", odds=1.85,
            stake=10, kelly=0.02, edge=0.009, signal=sig,
        )
        result = settle_position(pos, 1, 0, extra={"total_cards": 5})
        assert result == "win"

    def test_settle_no_match_skips(self, portfolio, signals):
        portfolio.allocate(signals)
        matches = pd.DataFrame({
            "home_team": ["Unknown"],
            "away_team": ["AlsoUnknown"],
            "home_goals": [1],
            "away_goals": [0],
        })
        n = settle_portfolio_from_matches(portfolio, matches)
        assert n == 0


# ---------------------------------------------------------------------------
# Drift detection tests
# ---------------------------------------------------------------------------


class TestDriftDetection:
    @pytest.fixture
    def good_predictions(self):
        """Predictions that match outcomes well (low Brier, calibrated)."""
        rng = np.random.default_rng(42)
        preds = []
        actuals = []
        for _ in range(200):
            # Pick a "true" outcome with high confidence
            true_outcome = rng.choice(["H", "D", "A"], p=[0.45, 0.25, 0.30])
            # Model prediction: concentrated near truth with small noise
            noise = rng.dirichlet([1, 1, 1]) * 0.15
            base = {"H": [0.75, 0.15, 0.10], "D": [0.20, 0.60, 0.20], "A": [0.10, 0.15, 0.75]}[true_outcome]
            probs = np.array(base) * 0.85 + noise
            probs = probs / probs.sum()
            preds.append({
                "prob_home_win": float(probs[0]),
                "prob_draw": float(probs[1]),
                "prob_away_win": float(probs[2]),
            })
            # Outcome drawn stochastically from the prediction (calibrated)
            r = rng.random()
            if r < probs[0]:
                actuals.append("H")
            elif r < probs[0] + probs[1]:
                actuals.append("D")
            else:
                actuals.append("A")
        return preds, actuals

    @pytest.fixture
    def drifted_predictions(self):
        """Predictions that are systematically wrong (high Brier)."""
        rng = np.random.default_rng(42)
        preds = []
        actuals = []
        for _ in range(100):
            preds.append({"prob_home_win": 0.70, "prob_draw": 0.20, "prob_away_win": 0.10})
            # Model says home win, but actuals are mostly away
            r = rng.random()
            if r < 0.3:
                actuals.append("H")
            elif r < 0.4:
                actuals.append("D")
            else:
                actuals.append("A")
        return preds, actuals

    def test_rolling_brier_shape(self, good_predictions):
        preds, actuals = good_predictions
        rolling = compute_rolling_brier(preds, actuals, window=20)
        assert len(rolling) == len(preds)

    def test_good_model_no_drift(self, good_predictions):
        preds, actuals = good_predictions
        # 3-class Brier for calibrated model ≈ 1 - sum(p_i^2) ≈ 0.40
        alerts = detect_drift(preds, actuals, baseline_brier=0.45, threshold=0.10, window=20)
        # Good model should not trigger critical
        assert not any(a.severity == "critical" for a in alerts)

    def test_drifted_model_triggers_alert(self, drifted_predictions):
        preds, actuals = drifted_predictions
        alerts = detect_drift(preds, actuals, baseline_brier=0.20, threshold=0.05, window=20)
        assert any(a.severity in ("critical", "warning") for a in alerts)

    def test_insufficient_data_returns_info(self):
        preds = [{"prob_home_win": 0.5, "prob_draw": 0.3, "prob_away_win": 0.2}]
        actuals = ["H"]
        alerts = detect_drift(preds, actuals, baseline_brier=0.20, threshold=0.02, window=50)
        assert any(a.severity == "info" for a in alerts)

    def test_calibration_drift_detected(self, drifted_predictions):
        preds, actuals = drifted_predictions
        alerts = detect_calibration_drift(preds, actuals, n_bins=5)
        # Should detect miscalibration
        assert any(a.severity == "warning" for a in alerts)

    def test_good_calibration_no_alert(self, good_predictions):
        preds, actuals = good_predictions
        alerts = detect_calibration_drift(preds, actuals, n_bins=5)
        # Well-calibrated model should not trigger
        assert not any(a.severity == "warning" for a in alerts)
