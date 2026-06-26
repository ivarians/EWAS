"""New tests for audit-round-2 fixes: tracker ID collision, summary key consistency,
predictor final normalization, and vectorized PMF correctness."""

import math

import numpy as np
import pandas as pd
import pytest

from src.tracking.tracker import PredictionRecord, PredictionTracker


# ---------------------------------------------------------------------------
# 1. tracker.py — ID collision fix (microsecond precision)
# ---------------------------------------------------------------------------

def test_prediction_record_id_has_microsecond_precision():
    """Two records created in quick succession must have different IDs."""
    r1 = PredictionRecord("TeamA", "TeamB", 0.5, 0.3, 0.2, "1-0")
    r2 = PredictionRecord("TeamA", "TeamB", 0.5, 0.3, 0.2, "1-0")
    assert r1.id != r2.id, "IDs must be unique even when created in same second"


def test_prediction_record_id_contains_microseconds():
    """ID format should include microseconds for collision resistance."""
    rec = PredictionRecord("TeamA", "TeamB", 0.5, 0.3, 0.2, "1-0")
    # ID format: TeamA_TeamB_YYYYMMDDHHMMSSffffff
    parts = rec.id.rsplit("_", 1)
    assert len(parts) == 2
    timestamp = parts[1]
    assert len(timestamp) >= 20, f"Timestamp should include microseconds, got: {timestamp}"


# ---------------------------------------------------------------------------
# 2. tracker.py — summary() key consistency
# ---------------------------------------------------------------------------

def test_summary_empty_uses_total_predictions_key(tmp_path):
    """summary() must use 'total_predictions' key, not 'total'."""
    tracker = PredictionTracker(path=tmp_path / "empty.jsonl")
    s = tracker.summary()
    assert "total_predictions" in s, f"summary() must return 'total_predictions' key, got: {list(s.keys())}"
    assert s["total_predictions"] == 0


def test_summary_with_resolved_records(tmp_path):
    """summary() with resolved records should have consistent keys."""
    tracker = PredictionTracker(path=tmp_path / "test.jsonl")
    rec = PredictionRecord(
        "TeamA", "TeamB", 0.6, 0.2, 0.2, "1-0",
        opening_odds_home=2.0, opening_odds_draw=3.5, opening_odds_away=4.0,
    )
    tracker.add(rec)
    tracker.resolve_match(rec.id, 1, 0)
    s = tracker.summary()
    assert "total_predictions" in s
    assert s["total_predictions"] == 1
    assert s["correct_predictions"] == 1
    assert s["accuracy"] == 1.0


# ---------------------------------------------------------------------------
# 3. predictor.py — final normalization after calibrator/ensemble
# ---------------------------------------------------------------------------

def test_predictor_probs_sum_to_one_without_calibrator():
    """Predicted probabilities must sum to 1.0 even without calibrator."""
    from src.model.predictor import ScorePredictor
    df = pd.DataFrame({
        "home_team": ["A", "B", "A", "B", "A", "B"],
        "away_team": ["B", "A", "B", "A", "B", "A"],
        "home_goals": [2, 1, 3, 0, 2, 1],
        "away_goals": [0, 1, 1, 2, 0, 1],
        "home_shots": [10, 8, 12, 5, 11, 7],
        "away_shots": [5, 10, 6, 12, 4, 9],
        "date": pd.date_range("2024-01-01", periods=6),
    })
    pred = ScorePredictor()
    result = pred.predict(df, "A", "B")
    total = result["prob_home_win"] + result["prob_draw"] + result["prob_away_win"]
    assert math.isclose(total, 1.0, abs_tol=1e-9), f"Probs sum to {total}, expected 1.0"


def test_predictor_probs_sum_to_one_with_mock_calibrator():
    """Probabilities must sum to 1.0 even if calibrator returns unnormalized output."""
    from src.model.predictor import ScorePredictor

    class BadCalibrator:
        """Mock calibrator that returns unnormalized probs (simulates a bug)."""
        def transform(self, probs):
            # Deliberately unnormalized — simulates a calibrator edge case
            return {
                "prob_home_win": probs["prob_home_win"] * 1.5,
                "prob_draw": probs["prob_draw"] * 0.8,
                "prob_away_win": probs["prob_away_win"] * 0.9,
            }

    df = pd.DataFrame({
        "home_team": ["A", "B", "A", "B", "A", "B"],
        "away_team": ["B", "A", "B", "A", "B", "A"],
        "home_goals": [2, 1, 3, 0, 2, 1],
        "away_goals": [0, 1, 1, 2, 0, 1],
        "home_shots": [10, 8, 12, 5, 11, 7],
        "away_shots": [5, 10, 6, 12, 4, 9],
        "date": pd.date_range("2024-01-01", periods=6),
    })
    pred = ScorePredictor()
    pred.set_calibrator(BadCalibrator())
    result = pred.predict(df, "A", "B")
    total = result["prob_home_win"] + result["prob_draw"] + result["prob_away_win"]
    assert math.isclose(total, 1.0, abs_tol=1e-9), f"Probs sum to {total} after bad calibrator, expected 1.0"


# ---------------------------------------------------------------------------
# 4. predictor.py — vectorized PMF correctness
# ---------------------------------------------------------------------------

def test_goal_pmf_vectorized_matches_scalar_poisson():
    """Vectorized PMF must produce same results as scalar Poisson."""
    from src.model.predictor import ScorePredictor
    pred = ScorePredictor(use_zip=False, use_negbinom=False)
    k_array = np.arange(6)
    lam = 1.5
    vec_result = pred._goal_pmf_vectorized(k_array, lam, r=10.0, pi=0.0)
    scalar_result = np.array([pred._poisson(int(k), lam) for k in k_array])
    np.testing.assert_allclose(vec_result, scalar_result, rtol=1e-10)


def test_goal_pmf_vectorized_matches_scalar_negbinom():
    """Vectorized PMF must produce same results as scalar NegBinom."""
    from src.model.predictor import ScorePredictor
    pred = ScorePredictor(use_zip=False, use_negbinom=True)
    k_array = np.arange(6)
    lam = 1.5
    r = 5.0
    vec_result = pred._goal_pmf_vectorized(k_array, lam, r, pi=0.0)
    scalar_result = np.array([pred._negbinom(int(k), lam, r) for k in k_array])
    np.testing.assert_allclose(vec_result, scalar_result, rtol=1e-10)


def test_goal_pmf_vectorized_zip_negbinom_matches_scalar():
    """Vectorized ZIP-NegBinom must produce same results as scalar."""
    from src.model.predictor import ScorePredictor
    pred = ScorePredictor(use_zip=True, use_negbinom=True)
    k_array = np.arange(6)
    lam = 1.5
    r = 5.0
    pi = 0.1
    vec_result = pred._goal_pmf_vectorized(k_array, lam, r, pi)
    scalar_result = np.array([pred._zip_negbinom(int(k), lam, r, pi) for k in k_array])
    np.testing.assert_allclose(vec_result, scalar_result, rtol=1e-10)


def test_goal_pmf_vectorized_sums_to_one():
    """PMF over 0..MAX_GOALS should sum to approximately 1."""
    from src.model.predictor import ScorePredictor
    pred = ScorePredictor(use_zip=True, use_negbinom=True)
    k_array = np.arange(pred.max_goals + 1)
    vec_result = pred._goal_pmf_vectorized(k_array, lam=1.5, r=5.0, pi=0.1)
    # Truncation to 0..MAX_GOALS leaves a small tail; allow 1e-4 tolerance.
    assert vec_result.sum() == pytest.approx(1.0, abs=1e-4)


def test_goal_pmf_vectorized_zero_lambda():
    """Zero lambda should give probability 1.0 for k=0 and 0 for k>0."""
    from src.model.predictor import ScorePredictor
    pred = ScorePredictor(use_zip=True, use_negbinom=True)
    k_array = np.arange(6)
    vec_result = pred._goal_pmf_vectorized(k_array, lam=0.0, r=5.0, pi=0.0)
    assert vec_result[0] == pytest.approx(1.0, abs=1e-10)
    assert all(v == pytest.approx(0.0, abs=1e-10) for v in vec_result[1:])


# ---------------------------------------------------------------------------
# 5. tracker.py — round-trip with extra fields preserves data
# ---------------------------------------------------------------------------

def test_prediction_record_roundtrip_with_extra_fields(tmp_path):
    """Extra fields must survive to_dict -> from_dict round-trip."""
    rec = PredictionRecord(
        "TeamA", "TeamB", 0.5, 0.3, 0.2, "1-0",
        opening_odds_home=2.0,
        custom_field="test_value",
        model_version="v2.1",
    )
    d = rec.to_dict()
    assert d["custom_field"] == "test_value"
    assert d["model_version"] == "v2.1"
    restored = PredictionRecord.from_dict(d)
    assert restored.extra["custom_field"] == "test_value"
    assert restored.extra["model_version"] == "v2.1"
    assert restored.home_team == "TeamA"
    assert restored.prob_home == 0.5
