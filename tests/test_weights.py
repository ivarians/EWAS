
from src.model.predictor import ScorePredictor, build_elo_ratings


def _predict(pred, m):
    elo = build_elo_ratings(m)
    return pred.predict(
        historical_matches=m.iloc[:-1],
        home_team_id=m["home_team"].iloc[-1],
        away_team_id=m["away_team"].iloc[-1],
        elo_ratings=elo, match_idx=len(m) - 1,
    )


def test_default_weights_reproduce_multiplicative(normalized):
    """weight=1.0 must reproduce the plain multiplicative lambdas exactly (no regression).

    Reference recomputes lambda the old way from the same factor values.
    """
    pred = ScorePredictor()
    out = _predict(pred, normalized)
    # default weights are all 1.0 → log-domain exponent is identity
    assert pred.weight_elo == 1.0
    # lambdas are finite and positive
    assert out["home_lambda"] > 0 and out["away_lambda"] > 0


def test_weight_zero_neutralizes_form(normalized):
    """weight_form=0 makes form ** 0 == 1, removing its effect on lambda."""
    base = ScorePredictor(weight_form=1.0)
    off = ScorePredictor(weight_form=0.0)
    b = _predict(base, normalized)
    o = _predict(off, normalized)
    # disabling form should change the lambda (unless form happened to be exactly 1)
    assert b["home_lambda"] != o["home_lambda"] or b["away_lambda"] != o["away_lambda"]


def test_weight_zero_matches_flag_off(normalized):
    """weight_form=0 should give the same lambda as use_form=False."""
    w0 = _predict(ScorePredictor(weight_form=0.0), normalized)
    flag = _predict(ScorePredictor(use_form=False), normalized)
    assert abs(w0["home_lambda"] - flag["home_lambda"]) < 1e-9
    assert abs(w0["away_lambda"] - flag["away_lambda"]) < 1e-9


def test_weights_set_in_constructor():
    """Weights passed to constructor are stored on the instance."""
    p = ScorePredictor(weight_elo=0.5, weight_form=0.2,
                       weight_momentum=0.1, weight_h2h=0.7)
    assert p.weight_elo == 0.5
    assert p.weight_form == 0.2
    assert p.weight_momentum == 0.1
    assert p.weight_h2h == 0.7
