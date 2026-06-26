import numpy as np
import pandas as pd

from src.analysis.fatigue import FatigueAnalyzer
from src.analysis.injuries import InjuryAnalyzer
from src.analysis.news import NewsAnalyzer
from src.analysis.referee import RefereeAnalyzer
from src.analysis.statistics import StatisticsAnalyzer


def test_form_bounds(normalized):
    sa = StatisticsAnalyzer()
    f = sa.calculate_form(normalized, normalized["home_team"].iloc[0])
    assert 0.0 <= f <= 1.0


def test_form_empty_is_neutral():
    sa = StatisticsAnalyzer()
    assert sa.calculate_form(pd.DataFrame(), "X") == 0.5


def test_momentum_bounds(normalized):
    sa = StatisticsAnalyzer()
    m = sa.calculate_momentum(normalized, normalized["home_team"].iloc[0])
    assert -1.0 <= m <= 1.0


def test_fatigue_no_date_column_is_one():
    fa = FatigueAnalyzer()
    df = pd.DataFrame({"home_team": ["A"], "away_team": ["B"],
                       "home_goals": [1], "away_goals": [0]})
    assert fa.compute_factor(df, "A", "2023-01-01") == 1.0


def test_fatigue_dense_schedule_penalizes():
    dates = pd.date_range("2023-08-01", periods=5, freq="2D")
    df = pd.DataFrame({
        "home_team": ["A"] * 5, "away_team": ["B"] * 5,
        "home_goals": [1] * 5, "away_goals": [0] * 5, "date": dates,
    })
    fa = FatigueAnalyzer()
    factor = fa.compute_factor(df, "A", dates[-1] + pd.Timedelta(days=1))
    assert factor < 1.0


def test_referee_factor_clamped():
    ra = RefereeAnalyzer()
    high = ra.calculate_referee_impact({"avg_goals_per_match": 10.0, "league_avg_goals": 2.5})
    low = ra.calculate_referee_impact({"avg_goals_per_match": 0.1, "league_avg_goals": 2.5})
    assert 0.90 <= low <= high <= 1.10


def test_injury_impact_reduces_lambda():
    ia = InjuryAnalyzer()
    assert ia.calculate_injury_impact({"impact_score": 1.0}) < 1.0
    assert ia.calculate_injury_impact({"impact_score": 0.0}) == 1.0


def test_news_morale_direction():
    na = NewsAnalyzer()
    pos = na.get_morale_impact({"sentiment": "positive", "confidence": 1.0})
    neg = na.get_morale_impact({"sentiment": "negative", "confidence": 1.0})
    assert neg < 1.0 < pos


# ---------------------------------------------------------------------------
# Edge-case tests for compute_referee_stats (audit finding C1)
# ---------------------------------------------------------------------------

def _make_referee_df(n: int = 5, all_nan: bool = False) -> pd.DataFrame:
    """Build a small DataFrame with a 'referee' column and goals."""
    rng = np.random.default_rng(42)
    if all_nan:
        hg = aw = [np.nan] * n
    else:
        hg = rng.integers(0, 4, n).tolist()
        aw = rng.integers(0, 4, n).tolist()
    return pd.DataFrame({
        "referee": ["Smith"] * n,
        "home_team": ["A"] * n,
        "away_team": ["B"] * n,
        "home_goals": hg,
        "away_goals": aw,
    })


def test_referee_stats_empty_dataframe_returns_empty_dict():
    ra = RefereeAnalyzer()
    assert ra.compute_referee_stats(pd.DataFrame(), "Smith") == {}


def test_referee_stats_none_input_returns_empty_dict():
    ra = RefereeAnalyzer()
    assert ra.compute_referee_stats(None, "Smith") == {}


def test_referee_stats_missing_referee_column_returns_empty_dict():
    ra = RefereeAnalyzer()
    df = pd.DataFrame({"home_goals": [1, 2], "away_goals": [0, 1]})
    assert ra.compute_referee_stats(df, "Smith") == {}


def test_referee_stats_all_nan_goals_returns_empty_dict():
    """All-NaN goals must not propagate NaN downstream (audit C1)."""
    ra = RefereeAnalyzer()
    df = _make_referee_df(n=5, all_nan=True)
    result = ra.compute_referee_stats(df, "Smith")
    assert result == {}, f"Expected empty dict, got {result}"


def test_referee_stats_partial_nan_works():
    """Partial NaN should still produce a valid mean (skipna=True)."""
    ra = RefereeAnalyzer()
    df = pd.DataFrame({
        "referee": ["Smith"] * 4,
        "home_team": ["A"] * 4,
        "away_team": ["B"] * 4,
        "home_goals": [1, np.nan, 2, 1],
        "away_goals": [0, 1, np.nan, 0],
    })
    result = ra.compute_referee_stats(df, "Smith")
    assert "avg_goals_per_match" in result
    assert "league_avg_goals" in result
    assert not np.isnan(result["avg_goals_per_match"])
    assert not np.isnan(result["league_avg_goals"])


def test_referee_stats_happy_path():
    ra = RefereeAnalyzer()
    df = _make_referee_df(n=5, all_nan=False)
    result = ra.compute_referee_stats(df, "Smith")
    assert "avg_goals_per_match" in result
    assert "league_avg_goals" in result
    assert result["n_matches"] == 5
    assert 0.90 <= ra.calculate_referee_impact(result) <= 1.10
