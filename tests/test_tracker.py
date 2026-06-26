"""Tests for prediction tracking and CLV analysis."""

import pytest

from src.tracking.tracker import PredictionRecord, PredictionTracker


@pytest.fixture
def tmp_tracker_path(tmp_path):
    return tmp_path / "predictions.jsonl"


@pytest.fixture
def sample_record():
    return PredictionRecord(
        home_team="Arsenal",
        away_team="Chelsea",
        prob_home=0.45,
        prob_draw=0.28,
        prob_away=0.27,
        predicted_score="2:1",
        opening_odds_home=2.10,
        opening_odds_draw=3.40,
        opening_odds_away=3.60,
        match_date="2024-03-15",
    )


def test_record_resolve_home(sample_record):
    sample_record.resolve(2, 1)
    assert sample_record.actual_result == "H"
    assert sample_record.actual_home_goals == 2
    assert sample_record.actual_away_goals == 1


def test_record_resolve_draw(sample_record):
    sample_record.resolve(1, 1)
    assert sample_record.actual_result == "D"


def test_record_resolve_away(sample_record):
    sample_record.resolve(0, 2)
    assert sample_record.actual_result == "A"


def test_record_clv_positive(sample_record):
    """Model says 45%, closing line implies 40% → positive CLV."""
    sample_record.resolve(2, 1)
    sample_record.set_closing_odds(home=2.50, draw=3.40, away=3.60)
    assert sample_record.clv_home > 0


def test_record_clv_negative(sample_record):
    """Model says 45%, closing line implies 50% → negative CLV."""
    sample_record.resolve(2, 1)
    sample_record.set_closing_odds(home=2.00, draw=3.40, away=3.60)
    assert sample_record.clv_home < 0


def test_record_profit_loss_win(sample_record):
    sample_record.resolve(2, 1)
    pnl = sample_record.compute_profit_loss(stake=1.0)
    assert pnl == pytest.approx(2.10 - 1.0)  # 2.10 odds, win → +1.10


def test_record_profit_loss_loss(sample_record):
    sample_record.resolve(0, 1)
    pnl = sample_record.compute_profit_loss(stake=1.0)
    assert pnl == pytest.approx(-1.0)


def test_record_profit_loss_no_odds(sample_record):
    rec = PredictionRecord(
        home_team="A", away_team="B",
        prob_home=0.5, prob_draw=0.3, prob_away=0.2,
        predicted_score="1:0",
    )
    rec.resolve(1, 0)
    assert rec.compute_profit_loss() is None


def test_record_serialization(sample_record):
    sample_record.resolve(2, 1)
    sample_record.set_closing_odds(home=2.50, draw=3.40, away=3.60)
    sample_record.compute_profit_loss()

    d = sample_record.to_dict()
    restored = PredictionRecord.from_dict(d)

    assert restored.home_team == "Arsenal"
    assert restored.actual_result == "H"
    assert restored.clv_home is not None
    assert restored.profit_loss is not None


# ------------------------------------------------------------------
# Tracker tests
# ------------------------------------------------------------------

def test_tracker_add_and_load(tmp_tracker_path):
    tracker = PredictionTracker(path=tmp_tracker_path)
    rec = PredictionRecord(
        home_team="A", away_team="B",
        prob_home=0.5, prob_draw=0.3, prob_away=0.2,
        predicted_score="1:0",
    )
    tracker.add(rec)

    # Reload from disk
    tracker2 = PredictionTracker(path=tmp_tracker_path)
    assert len(tracker2.get_records()) == 1
    assert tracker2.get_records()[0].home_team == "A"


def test_tracker_resolve_match(tmp_tracker_path):
    tracker = PredictionTracker(path=tmp_tracker_path)
    rec = PredictionRecord(
        home_team="A", away_team="B",
        prob_home=0.5, prob_draw=0.3, prob_away=0.2,
        predicted_score="1:0",
        opening_odds_home=2.0,
    )
    tracker.add(rec)

    tracker.resolve_match(rec.id, 2, 1)
    resolved = tracker.get_records(resolved_only=True)
    assert len(resolved) == 1
    assert resolved[0].actual_result == "H"
    assert resolved[0].profit_loss == pytest.approx(1.0)  # 2.0 - 1.0


def test_tracker_update_closing_odds(tmp_tracker_path):
    tracker = PredictionTracker(path=tmp_tracker_path)
    rec = PredictionRecord(
        home_team="A", away_team="B",
        prob_home=0.5, prob_draw=0.3, prob_away=0.2,
        predicted_score="1:0",
        opening_odds_home=2.0,
    )
    tracker.add(rec)
    rec.resolve(2, 1)

    tracker.update_closing_odds(rec.id, home=2.20, draw=3.40, away=3.80)
    assert rec.clv_home is not None


def test_tracker_summary_empty(tmp_tracker_path):
    tracker = PredictionTracker(path=tmp_tracker_path)
    assert tracker.summary() == {"total_predictions": 0}


def test_tracker_summary_with_data(tmp_tracker_path):
    tracker = PredictionTracker(path=tmp_tracker_path)

    # Add several resolved predictions
    for i in range(10):
        rec = PredictionRecord(
            home_team=f"Home{i}", away_team=f"Away{i}",
            prob_home=0.5, prob_draw=0.3, prob_away=0.2,
            predicted_score="1:0",
            opening_odds_home=2.0,
        )
        tracker.add(rec)
        # Alternate wins and losses
        if i % 2 == 0:
            tracker.resolve_match(rec.id, 2, 0)
        else:
            tracker.resolve_match(rec.id, 0, 1)

    summary = tracker.summary()
    assert summary["total_predictions"] == 10
    assert summary["correct_predictions"] == 5
    assert summary["accuracy"] == pytest.approx(0.5)


def test_tracker_to_dataframe(tmp_tracker_path):
    tracker = PredictionTracker(path=tmp_tracker_path)
    rec = PredictionRecord(
        home_team="A", away_team="B",
        prob_home=0.5, prob_draw=0.3, prob_away=0.2,
        predicted_score="1:0",
    )
    tracker.add(rec)
    rec.resolve(1, 0)

    df = tracker.to_dataframe()
    assert not df.empty
    assert "home_team" in df.columns
    assert len(df) == 1


def test_tracker_format_summary(tmp_tracker_path):
    tracker = PredictionTracker(path=tmp_tracker_path)
    empty_str = tracker.format_summary()
    assert "Нет" in empty_str

    rec = PredictionRecord(
        home_team="A", away_team="B",
        prob_home=0.5, prob_draw=0.3, prob_away=0.2,
        predicted_score="1:0",
        opening_odds_home=2.0,
    )
    rec_id = rec.id
    tracker.add(rec)
    tracker.resolve_match(rec_id, 2, 0)

    # Verify record was actually resolved
    records = tracker.get_records(resolved_only=True)
    assert len(records) == 1
    assert records[0].actual_result == "H"

    # Reload tracker from disk to ensure persistence
    tracker2 = PredictionTracker(path=tmp_tracker_path)
    summary_str = tracker2.format_summary()
    assert "СТАТИСТИКА" in summary_str
    assert "1" in summary_str
