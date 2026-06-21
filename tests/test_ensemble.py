import numpy as np

from src.model.ensemble import XGBEnsemble, build_features


def test_build_features_length():
    probs = {"prob_home_win": 0.5, "prob_draw": 0.3, "prob_away_win": 0.2}
    feat = build_features(1.5, 1.0, 1550, 1450, 1.0, 0.95, 1.0, probs)
    assert feat.shape == (15,)
    assert feat.dtype == np.float32


def test_ensemble_label_ordering():
    """XGB/LGBM use 0=away,1=draw,2=home; predict_proba must return [home,draw,away]
    with home dominant when features clearly favor home."""
    np.random.seed(0)
    n = 300
    X = np.random.randn(n, 15).astype(np.float32)
    # label depends on feature 2 (home_lambda - away_lambda)
    y = np.where(X[:, 2] > 0.4, 2, np.where(X[:, 2] < -0.4, 0, 1))
    ens = XGBEnsemble()
    ens.fit(X, y)
    if not ens._fitted:
        return  # no backend installed
    strong_home = X[y == 2][0]
    bayes = {"prob_home_win": 0.34, "prob_draw": 0.33, "prob_away_win": 0.33}
    out = ens.predict_proba(strong_home, bayes)
    assert out["prob_home_win"] > out["prob_away_win"]


def test_ensemble_unfitted_passthrough():
    ens = XGBEnsemble()
    bayes = {"prob_home_win": 0.5, "prob_draw": 0.3, "prob_away_win": 0.2}
    feat = np.zeros(15, dtype=np.float32)
    assert ens.predict_proba(feat, bayes) == bayes


def test_ensemble_blend_normalized():
    np.random.seed(1)
    X = np.random.randn(120, 15).astype(np.float32)
    y = np.random.randint(0, 3, 120)
    ens = XGBEnsemble()
    ens.fit(X, y)
    if not ens._fitted:
        return
    out = ens.predict_proba(X[0], {"prob_home_win": 0.4, "prob_draw": 0.3, "prob_away_win": 0.3})
    assert abs(sum(out.values()) - 1.0) < 1e-6
