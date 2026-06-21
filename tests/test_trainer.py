import math

import numpy as np

from src.model.trainer import (
    ModelTrainer,
    _outcome_label,
    _outcome_vector,
    brier_score,
    log_loss_one,
)


def test_outcome_vector():
    assert list(_outcome_vector(2, 0)) == [1.0, 0.0, 0.0]
    assert list(_outcome_vector(1, 1)) == [0.0, 1.0, 0.0]
    assert list(_outcome_vector(0, 3)) == [0.0, 0.0, 1.0]


def test_outcome_label():
    assert _outcome_label(2, 0) == "H"
    assert _outcome_label(1, 1) == "D"
    assert _outcome_label(0, 1) == "A"


def test_brier_perfect_is_zero():
    assert brier_score(np.array([1.0, 0.0, 0.0]), np.array([1.0, 0.0, 0.0])) == 0.0


def test_log_loss_clipped():
    assert log_loss_one(0.0) < 30  # clipped, not inf


def test_backtest_runs(poisson_matches):
    r = ModelTrainer().backtest(poisson_matches)
    assert r["total_matches"] > 0
    assert 0.0 <= r["result_accuracy"] <= 1.0
    assert r["brier_score"] is not None


def test_holdout_no_leakage_keys(poisson_matches):
    from src.utils.helpers import normalize_matches
    r = ModelTrainer().evaluate_holdout(normalize_matches(poisson_matches), 0.8)
    assert "error" not in r
    assert r["n_train"] + r["n_test"] == len(poisson_matches)


def test_calibrator_heldout_eval(poisson_matches):
    """Calibrator must fit on train slice and not crash on held-out eval path."""
    cal = ModelTrainer().train_calibrator(poisson_matches)
    assert cal._fitted

    # transform output is normalized
    out = cal.transform({"prob_home_win": 0.5, "prob_draw": 0.3, "prob_away_win": 0.2})
    assert math.isclose(sum(out.values()), 1.0, abs_tol=1e-9)
