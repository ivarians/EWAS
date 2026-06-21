"""Regression tests for bugs fixed in the audit."""

import math
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
import pytest

from src.cli.menu import run_menu
from src.data.collector import FootballDataCollector
from src.model.calibrator import ProbabilityCalibrator
from src.model.ensemble import build_features
from src.model.parlay_optimizer import BetOption, Parlay
from src.model.trainer import ModelTrainer

# ---------------------------------------------------------------------------
# 1. collector.py — JSON decode errors must be caught gracefully
# ---------------------------------------------------------------------------

class FakeResponse:
    def __init__(self, json_data=None, text="bad", status=200):
        self._json = json_data
        self.text = text
        self.status_code = status

    def raise_for_status(self):
        if self.status_code >= 400:
            raise Exception("HTTP error")

    def json(self):
        if self._json is None:
            import json
            raise json.JSONDecodeError("Invalid JSON", self.text, 0)
        return self._json


def test_collector_handles_json_decode_error():
    """API returning HTML/empty body must not crash the collector."""
    collector = FootballDataCollector()
    with patch("src.data.collector.requests.get", return_value=FakeResponse(json_data=None)):
        result = collector._get("fixtures", {"league": 1, "season": 2024})
    assert result == {}


def test_collector_handles_successful_response():
    collector = FootballDataCollector()
    with patch("src.data.collector.requests.get", return_value=FakeResponse(json_data={"response": [1, 2]})):
        result = collector._get("fixtures", {"league": 1, "season": 2024})
    assert result == {"response": [1, 2]}


# ---------------------------------------------------------------------------
# 2. calibrator.py — multivariate calibration preserves correlation
# ---------------------------------------------------------------------------

def test_calibrator_is_single_multinomial_model():
    """After fitting, calibrator should use a single LogisticRegression model."""
    cal = ProbabilityCalibrator()
    preds = [
        {"prob_home_win": 0.5, "prob_draw": 0.3, "prob_away_win": 0.2},
        {"prob_home_win": 0.2, "prob_draw": 0.5, "prob_away_win": 0.3},
        {"prob_home_win": 0.3, "prob_draw": 0.2, "prob_away_win": 0.5},
    ] * 15  # 45 samples > 30 threshold
    actuals = ["H", "D", "A"] * 15
    cal.fit(preds, actuals)
    assert cal._fitted
    assert cal._model is not None
    # Single model, not 3 independent regressors
    assert not hasattr(cal, "_ir_home")


def test_calibrator_output_normalised():
    cal = ProbabilityCalibrator()
    preds = [
        {"prob_home_win": 0.5, "prob_draw": 0.3, "prob_away_win": 0.2},
        {"prob_home_win": 0.2, "prob_draw": 0.5, "prob_away_win": 0.3},
        {"prob_home_win": 0.3, "prob_draw": 0.2, "prob_away_win": 0.5},
    ] * 15
    actuals = ["H", "D", "A"] * 15
    cal.fit(preds, actuals)
    out = cal.transform({"prob_home_win": 0.6, "prob_draw": 0.3, "prob_away_win": 0.1})
    assert math.isclose(sum(out.values()), 1.0, abs_tol=1e-9)
    assert out["prob_home_win"] >= out["prob_away_win"]


# ---------------------------------------------------------------------------
# 3. parlay_optimizer.py — fractional Kelly conservative for parlays
# ---------------------------------------------------------------------------

def test_parlay_fractional_kelly_divided_by_legs():
    """Kelly fraction must be divided by number of legs."""
    bets = [
        BetOption("m1", "A", "B", "W1", 2.0, 0.6),
        BetOption("m2", "C", "D", "W1", 2.0, 0.6),
        BetOption("m3", "E", "F", "W1", 2.0, 0.6),
    ]
    parlay = Parlay(bets)
    assert parlay.kelly_fraction > 0
    # Simple kelly would be EV / (odds-1) = (2.0^3 * 0.6^3 - 1) / (8-1)
    simple_kelly = parlay.expected_value / (parlay.total_odds - 1)
    assert parlay.kelly_fraction == pytest.approx(simple_kelly / 3, abs=1e-6)
    assert parlay.kelly_fraction <= 0.25


def test_parlay_negative_ev_returns_zero_kelly():
    bets = [BetOption("m1", "A", "B", "W1", 1.5, 0.4)]
    parlay = Parlay(bets)
    assert parlay.expected_value < 0
    assert parlay.kelly_fraction == 0.0


# ---------------------------------------------------------------------------
# 4. menu.py — KeyboardInterrupt handled gracefully
# ---------------------------------------------------------------------------

def test_menu_keyboard_interrupt_exits_cleanly():
    """Ctrl+C during input should exit without traceback."""
    # Mock all dependencies
    db = Mock()
    pred = Mock()
    trainer = Mock()
    collector = Mock()
    ref = Mock()

    with patch("src.cli.menu.print_menu"):
        with patch("src.cli.menu.input", side_effect=KeyboardInterrupt):
            with pytest.raises(SystemExit) as exc_info:
                run_menu(db, pred, trainer, collector, ref)
    assert exc_info.value.code == 0


def test_menu_eof_exits_cleanly():
    db = Mock()
    pred = Mock()
    trainer = Mock()
    collector = Mock()
    ref = Mock()

    with patch("src.cli.menu.print_menu"):
        with patch("src.cli.menu.input", side_effect=EOFError):
            with pytest.raises(SystemExit) as exc_info:
                run_menu(db, pred, trainer, collector, ref)
    assert exc_info.value.code == 0


# ---------------------------------------------------------------------------
# 5. trainer.py — ELO cache rebuilt when dataset changes
# ---------------------------------------------------------------------------

def test_trainer_elo_cache_rebuilt_on_longer_dataset():
    """_get_elo must rebuild when passed a larger DataFrame."""
    trainer = ModelTrainer()
    small = pd.DataFrame({
        "home_team": ["A"], "away_team": ["B"],
        "home_goals": [1], "away_goals": [0],
    })
    big = pd.DataFrame({
        "home_team": ["A", "B"], "away_team": ["B", "A"],
        "home_goals": [1, 2], "away_goals": [0, 1],
    })

    elo_small = trainer._get_elo(small)
    elo_big = trainer._get_elo(big)
    assert elo_small is not elo_big  # cache invalidated and rebuilt


# ---------------------------------------------------------------------------
# 6. ensemble.py — zero away_lambda does not explode ratio
# ---------------------------------------------------------------------------

def test_build_features_zero_away_lambda():
    """When away_lambda = 0, ratio must not be artificially huge."""
    feats = build_features(
        home_lambda=1.5,
        away_lambda=0.0,
        elo_home=1500.0,
        elo_away=1400.0,
        form_h=0.5,
        form_a=0.3,
        h2h=1.2,
        probs={"prob_home_win": 0.6, "prob_draw": 0.2, "prob_away_win": 0.2},
    )
    ratio = float(feats[3])
    assert ratio == pytest.approx(1.5, abs=1e-6)  # 1.5 / (0.0 + 1.0)
    assert not np.isinf(ratio)
    assert not np.isnan(ratio)
