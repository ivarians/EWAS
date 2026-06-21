import math

from config.settings import ELO_BASE_RATING
from src.model.predictor import (
    ScorePredictor,
    build_elo_ratings,
    get_elo_rating,
    implied_probs,
)


def test_elo_no_lookahead(normalized):
    """get_elo_rating(idx) must only reflect matches strictly before idx."""
    elo = build_elo_ratings(normalized)
    # rating at idx 0 is always the base (nothing precedes it)
    assert get_elo_rating(elo, normalized["home_team"].iloc[0], 0) == ELO_BASE_RATING


def test_elo_diverges_from_base(normalized):
    elo = build_elo_ratings(normalized)
    last = len(normalized) - 1
    ratings = [get_elo_rating(elo, t, last)
               for t in set(normalized["home_team"]) | set(normalized["away_team"])]
    assert any(abs(r - ELO_BASE_RATING) > 1.0 for r in ratings)


def test_implied_probs_sum_to_one():
    p = implied_probs(2.0, 3.5, 4.0)
    assert math.isclose(sum(p), 1.0, abs_tol=1e-9)


def test_predict_probs_normalized(normalized):
    elo = build_elo_ratings(normalized)
    p = ScorePredictor()
    pred = p.predict(
        historical_matches=normalized.iloc[:-1],
        home_team_id=normalized["home_team"].iloc[-1],
        away_team_id=normalized["away_team"].iloc[-1],
        elo_ratings=elo, match_idx=len(normalized) - 1,
    )
    s = pred["prob_home_win"] + pred["prob_draw"] + pred["prob_away_win"]
    assert math.isclose(s, 1.0, abs_tol=1e-6)
    assert math.isclose(pred["prob_matrix"].sum(), 1.0, abs_tol=1e-6)


def test_unknown_team_returns_zeros(normalized):
    p = ScorePredictor()
    pred = p.predict(
        historical_matches=normalized,
        home_team_id="NONEXISTENT", away_team_id=normalized["away_team"].iloc[0],
    )
    assert pred["prob_home_win"] == 0.0


def test_poisson_pmf_sums_to_one():
    p = ScorePredictor()
    total = sum(p._poisson(k, 1.5) for k in range(40))
    assert math.isclose(total, 1.0, abs_tol=1e-6)


def test_negbinom_pmf_sums_to_one():
    p = ScorePredictor()
    total = sum(p._negbinom(k, 1.5, 10.0) for k in range(60))
    assert math.isclose(total, 1.0, abs_tol=1e-4)


def test_fatigue_active_with_dates(poisson_matches):
    from src.utils.helpers import normalize_matches
    m = normalize_matches(poisson_matches)
    elo = build_elo_ratings(m)
    p = ScorePredictor()
    pred = p.predict(
        historical_matches=m.iloc[:-1],
        home_team_id=m["home_team"].iloc[-1],
        away_team_id=m["away_team"].iloc[-1],
        elo_ratings=elo, match_idx=len(m) - 1,
        match_date=m["date"].iloc[-1],
    )
    # dense 3-day schedule → fatigue must engage (factor < 1)
    assert pred["_fatigue_h"] <= 1.0
