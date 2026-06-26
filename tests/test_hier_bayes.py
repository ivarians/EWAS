"""Tests for the Hier-Bayes (Dixon-Coles MLE) model and predictor."""

import numpy as np
import pandas as pd
import pytest

from src.model.hier_bayes import DixonColesModel, MultiLeagueDixonColes
from src.model.staking import bayesian_kelly, kelly_point


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def hier_matches():
    """Synthetic matches with known team strengths for model recovery."""
    rng = np.random.default_rng(42)
    teams = [f"Team_{i}" for i in range(6)]
    attack = {t: rng.normal(1.5, 0.3) for t in teams}
    defense = {t: rng.normal(1.2, 0.25) for t in teams}

    rows = []
    date = pd.Timestamp("2023-08-01")
    for _ in range(80):
        h, a = rng.choice(teams, 2, replace=False)
        lam_h = max(0.3, attack[h] / defense[a] * 1.15)
        lam_a = max(0.2, attack[a] / defense[h] * 0.95)
        rows.append({
            "date": date,
            "home_team": h,
            "away_team": a,
            "home_goals": int(rng.poisson(lam_h)),
            "away_goals": int(rng.poisson(lam_a)),
            "home_shots": int(rng.normal(12, 3)),
            "away_shots": int(rng.normal(10, 3)),
        })
        date += pd.Timedelta(days=1)

    return pd.DataFrame(rows)


@pytest.fixture
def hier_matches_xg(hier_matches):
    """Same matches with xG columns (slightly noisy version of goals)."""
    rng = np.random.default_rng(99)
    df = hier_matches.copy()
    df["xg_home"] = df["home_goals"] + rng.normal(0, 0.3, len(df))
    df["xg_away"] = df["away_goals"] + rng.normal(0, 0.3, len(df))
    df["xg_home"] = df["xg_home"].clip(0)
    df["xg_away"] = df["xg_away"].clip(0)
    return df


# ---------------------------------------------------------------------------
# DixonColesModel tests
# ---------------------------------------------------------------------------


class TestDixonColesModel:
    def test_fit_produces_valid_params(self, hier_matches):
        model = DixonColesModel(shrinkage=0.01, decay_rate=0.0)
        model.fit(hier_matches, target="goals")

        assert model.fitted
        assert np.exp(model.mu) > 0  # baseline rate should be positive
        assert model.gamma > 0  # home advantage should be positive
        assert -1 < model.rho < 1

    def test_rho_is_estimated_not_hardcoded(self, hier_matches):
        model = DixonColesModel(shrinkage=0.01, decay_rate=0.0)
        model.fit(hier_matches, target="goals")

        assert model.rho != 0.25, "rho should be estimated, not the old hardcoded 0.25"

    def test_predict_params_positive(self, hier_matches):
        model = DixonColesModel(shrinkage=0.01, decay_rate=0.0)
        model.fit(hier_matches)

        lh, la = model.predict_params("Team_0", "Team_1")
        assert lh > 0
        assert la > 0

    def test_unknown_team_uses_baseline(self, hier_matches):
        model = DixonColesModel(shrinkage=0.01, decay_rate=0.0)
        model.fit(hier_matches)

        lh, la = model.predict_params("Unknown_FC", "Also_Unknown")
        assert lh > 0
        assert la > 0

    def test_shrinkage_pulls_weak_teams_to_mean(self, hier_matches):
        """High shrinkage → alphas closer to zero (less extreme)."""
        low_shrink = DixonColesModel(shrinkage=0.001, decay_rate=0.0)
        low_shrink.fit(hier_matches)

        high_shrink = DixonColesModel(shrinkage=1.0, decay_rate=0.0)
        high_shrink.fit(hier_matches)

        low_spread = np.std(low_shrink.alpha)
        high_spread = np.std(high_shrink.alpha)
        assert high_spread < low_spread, (
            f"High shrinkage should reduce alpha spread: {high_spread} >= {low_spread}"
        )

    def test_xg_target(self, hier_matches_xg):
        model = DixonColesModel(shrinkage=0.01, decay_rate=0.0)
        model.fit(hier_matches_xg, target="xg")

        assert model.fitted
        assert model.rho == 0.0  # DC correction disabled for xG
        lh, la = model.predict_params("Team_0", "Team_1")
        assert lh > 0 and la > 0

    def test_save_load_roundtrip(self, hier_matches, tmp_path):
        model = DixonColesModel(shrinkage=0.05, decay_rate=0.0)
        model.fit(hier_matches)

        path = tmp_path / "test_model.npz"
        model.save(path)

        loaded = DixonColesModel()
        assert loaded.load(path)
        assert loaded.fitted
        assert abs(loaded.mu - model.mu) < 1e-6
        assert abs(loaded.gamma - model.gamma) < 1e-6

        lh1, la1 = model.predict_params("Team_0", "Team_1")
        lh2, la2 = loaded.predict_params("Team_0", "Team_1")
        assert abs(lh1 - lh2) < 1e-8
        assert abs(la1 - la2) < 1e-8

    def test_too_few_matches_raises(self):
        df = pd.DataFrame({
            "home_team": ["A", "B", "C"],
            "away_team": ["B", "C", "A"],
            "home_goals": [1, 2, 0],
            "away_goals": [0, 1, 1],
        })
        with pytest.raises(ValueError, match=">= 5"):
            DixonColesModel().fit(df)

    def test_sample_params_shapes(self, hier_matches):
        model = DixonColesModel(shrinkage=0.01, decay_rate=0.0)
        model.fit(hier_matches)

        samples = model.sample_params("Team_0", "Team_1", n_samples=500)
        assert samples["lambda_home"].shape == (500,)
        assert samples["lambda_away"].shape == (500,)
        assert np.all(samples["lambda_home"] > 0)
        assert np.all(samples["lambda_away"] > 0)

    def test_sample_params_uncertainty_wider_for_unknown(self, hier_matches):
        """Unknown teams should get zero variance (baseline fallback)."""
        model = DixonColesModel(shrinkage=0.01, decay_rate=0.0)
        model.fit(hier_matches)

        known = model.sample_params("Team_0", "Team_1", n_samples=200)
        unknown = model.sample_params("Mystery", "Stranger", n_samples=200)

        known_var = np.var(known["lambda_home"])
        unknown_var = np.var(unknown["lambda_home"])
        assert unknown_var < known_var


# ---------------------------------------------------------------------------
# HierBayesPredictor tests
# ---------------------------------------------------------------------------


class TestHierBayesPredictor:
    def test_predict_returns_valid_probs(self, hier_matches):
        from src.model.xg_predictor import HierBayesPredictor

        pred = HierBayesPredictor(shrinkage=0.01, decay_rate=0.0)
        pred.fit(hier_matches)
        result = pred.predict(
            home_team_id="Team_0",
            away_team_id="Team_1",
            n_samples=200,
        )

        assert 0 <= result["prob_home_win"] <= 1
        assert 0 <= result["prob_draw"] <= 1
        assert 0 <= result["prob_away_win"] <= 1
        total = result["prob_home_win"] + result["prob_draw"] + result["prob_away_win"]
        assert abs(total - 1.0) < 0.01

    def test_predict_prob_matrix_valid(self, hier_matches):
        from src.model.xg_predictor import HierBayesPredictor

        pred = HierBayesPredictor(shrinkage=0.01, decay_rate=0.0)
        pred.fit(hier_matches)
        result = pred.predict(home_team_id="Team_0", away_team_id="Team_1", n_samples=0)

        pm = result["prob_matrix"]
        assert pm.ndim == 2
        assert pm.shape[0] == pm.shape[1]
        assert pm.sum() > 0.99
        assert np.all(pm >= 0)

    def test_uncertainty_intervals(self, hier_matches):
        from src.model.xg_predictor import HierBayesPredictor

        pred = HierBayesPredictor(shrinkage=0.01, decay_rate=0.0)
        pred.fit(hier_matches)
        result = pred.predict(
            home_team_id="Team_0",
            away_team_id="Team_1",
            n_samples=500,
            uncertainty=True,
        )

        assert result["prob_home_win_p05"] < result["prob_home_win"]
        assert result["prob_home_win"] < result["prob_home_win_p95"]
        assert result["prob_away_win_p05"] < result["prob_away_win_p95"]
        assert 0 <= result["edge_confidence"] <= 1

    def test_no_uncertainty_when_disabled(self, hier_matches):
        from src.model.xg_predictor import HierBayesPredictor

        pred = HierBayesPredictor(shrinkage=0.01, decay_rate=0.0)
        pred.fit(hier_matches)
        result = pred.predict(
            home_team_id="Team_0",
            away_team_id="Team_1",
            n_samples=0,
            uncertainty=False,
        )

        assert "prob_home_win_p05" not in result
        assert result["lambda_home_samples"] is None

    def test_odds_blending(self, hier_matches):
        from src.model.xg_predictor import HierBayesPredictor

        pred = HierBayesPredictor(shrinkage=0.01, decay_rate=0.0)
        pred.fit(hier_matches)
        result = pred.predict(
            home_team_id="Team_0",
            away_team_id="Team_1",
            home_odds=1.80,
            draw_odds=3.50,
            away_odds=4.20,
            n_samples=0,
            uncertainty=False,
        )

        total = result["prob_home_win"] + result["prob_draw"] + result["prob_away_win"]
        assert abs(total - 1.0) < 0.01

    def test_save_load(self, hier_matches, tmp_path):
        from src.model.xg_predictor import HierBayesPredictor

        pred = HierBayesPredictor(shrinkage=0.05, decay_rate=0.0)
        pred.fit(hier_matches)

        path = tmp_path / "hier.npz"
        pred.save(path)

        loaded = HierBayesPredictor()
        assert loaded.load(path)
        assert loaded.fitted

        r1 = pred.predict(home_team_id="Team_0", away_team_id="Team_1", n_samples=0, uncertainty=False)
        r2 = loaded.predict(home_team_id="Team_0", away_team_id="Team_1", n_samples=0, uncertainty=False)
        assert abs(r1["prob_home_win"] - r2["prob_home_win"]) < 1e-8


# ---------------------------------------------------------------------------
# Staking tests
# ---------------------------------------------------------------------------


class TestStaking:
    def test_bayesian_kelly_reduces_with_uncertainty(self):
        """Wide posterior → lower Kelly than tight posterior at same mean."""
        odds = 2.0

        confident = np.full(500, 0.60)
        uncertain = np.random.default_rng(42).uniform(0.40, 0.80, size=500)

        k_confident = bayesian_kelly(odds, confident, max_fraction=0.5)
        k_uncertain = bayesian_kelly(odds, uncertain, max_fraction=0.5)

        assert k_confident > k_uncertain, (
            f"Confident Kelly ({k_confident:.4f}) should exceed uncertain ({k_uncertain:.4f})"
        )

    def test_bayesian_kelly_zero_when_no_edge(self):
        odds = 2.0
        probs = np.full(100, 0.40)  # 0.40 * 2.0 = 0.80 < 1 → no edge
        assert bayesian_kelly(odds, probs) < 0.01

    def test_kelly_point_matches_bayesian_with_certainty(self):
        """When all samples are identical (certainty), Bayesian = point Kelly."""
        odds = 2.5
        prob = 0.50
        samples = np.full(1000, prob)

        kp = kelly_point(odds, prob, max_fraction=1.0)
        kb = bayesian_kelly(odds, samples, max_fraction=1.0)

        assert abs(kp - kb) < 0.01

    def test_bayesian_kelly_lower_percentile_more_conservative(self):
        """Lower percentile → more conservative → smaller or equal Kelly."""
        odds = 3.0
        rng = np.random.default_rng(42)
        samples = rng.uniform(0.20, 0.60, size=500)

        k_25 = bayesian_kelly(odds, samples, max_fraction=1.0, percentile=25.0)
        k_50 = bayesian_kelly(odds, samples, max_fraction=1.0, percentile=50.0)

        assert k_25 <= k_50, (
            f"25th percentile Kelly ({k_25:.4f}) should be <= 50th ({k_50:.4f})"
        )

    def test_bayesian_kelly_list_input(self):
        """Should accept Python lists, not just numpy arrays."""
        odds = 2.0
        k = bayesian_kelly(odds, [0.60] * 100, max_fraction=0.5)
        assert k > 0

    def test_kelly_invalid_odds(self):
        assert bayesian_kelly(0.5, np.array([0.6])) == 0.0
        assert kelly_point(0.5, 0.6) == 0.0


# ---------------------------------------------------------------------------
# MultiLeagueDixonColes tests
# ---------------------------------------------------------------------------


@pytest.fixture
def multi_league_matches():
    """Matches from two leagues with different scoring rates."""
    rng = np.random.default_rng(123)
    teams_a = [f"A_{i}" for i in range(5)]
    teams_b = [f"B_{i}" for i in range(5)]
    rows = []
    date = pd.Timestamp("2024-01-01")

    for _ in range(50):
        h, a = rng.choice(teams_a, 2, replace=False)
        rows.append({
            "date": date, "league": "LeagueA",
            "home_team": h, "away_team": a,
            "home_goals": int(rng.poisson(1.8)),
            "away_goals": int(rng.poisson(1.4)),
        })
        date += pd.Timedelta(days=1)

    for _ in range(50):
        h, a = rng.choice(teams_b, 2, replace=False)
        rows.append({
            "date": date, "league": "LeagueB",
            "home_team": h, "away_team": a,
            "home_goals": int(rng.poisson(1.0)),
            "away_goals": int(rng.poisson(0.8)),
        })
        date += pd.Timedelta(days=1)

    return pd.DataFrame(rows)


class TestMultiLeagueDixonColes:
    def test_fit_multi_league(self, multi_league_matches):
        model = MultiLeagueDixonColes(team_shrinkage=0.05, league_shrinkage=0.03, decay_rate=0.0)
        model.fit(multi_league_matches)

        assert model.fitted
        assert model.n_leagues == 2
        assert model.mu > 0 or np.exp(model.mu) > 0
        assert len(model.league_alpha) == 2

    def test_league_params_differ(self, multi_league_matches):
        """LeagueA (higher scoring) should have higher league_alpha than LeagueB."""
        model = MultiLeagueDixonColes(team_shrinkage=0.01, league_shrinkage=0.01, decay_rate=0.0)
        model.fit(multi_league_matches)

        la_a = model.league_alpha[model.league_index["LeagueA"]]
        la_b = model.league_alpha[model.league_index["LeagueB"]]
        # LeagueA has higher scoring rate → higher attack parameter
        assert la_a > la_b, f"LeagueA alpha ({la_a:.3f}) should exceed LeagueB ({la_b:.3f})"

    def test_predict_within_league(self, multi_league_matches):
        model = MultiLeagueDixonColes(team_shrinkage=0.05, league_shrinkage=0.03, decay_rate=0.0)
        model.fit(multi_league_matches)

        lh, la = model.predict_params("A_0", "A_1")
        assert lh > 0 and la > 0

    def test_predict_cross_league(self, multi_league_matches):
        """Cross-league prediction should still work (cup match scenario)."""
        model = MultiLeagueDixonColes(team_shrinkage=0.05, league_shrinkage=0.03, decay_rate=0.0)
        model.fit(multi_league_matches)

        lh, la = model.predict_params("A_0", "B_0")
        assert lh > 0 and la > 0

    def test_shrinkage_pulls_teams_to_league_mean(self, multi_league_matches):
        """High team_shrinkage → team alphas closer to league alpha."""
        low = MultiLeagueDixonColes(team_shrinkage=0.001, league_shrinkage=0.1, decay_rate=0.0)
        low.fit(multi_league_matches)

        high = MultiLeagueDixonColes(team_shrinkage=1.0, league_shrinkage=0.1, decay_rate=0.0)
        high.fit(multi_league_matches)

        low_spread = np.std(low.alpha - low.league_alpha[low._team_league])
        high_spread = np.std(high.alpha - high.league_alpha[high._team_league])
        assert high_spread < low_spread

    def test_no_league_column_treats_as_single(self, hier_matches):
        model = MultiLeagueDixonColes(team_shrinkage=0.01, decay_rate=0.0)
        model.fit(hier_matches)
        assert model.n_leagues == 1
