"""Tests for prop models and market selector."""

import numpy as np
import pandas as pd
import pytest

from src.data.league_registry import (
    best_edge_leagues,
    bookmaker_margin_estimate,
    get_all_leagues,
    get_league,
    get_leagues_by_tier,
    get_leagues_with_xg,
)
from src.model.props.cards import CardsModel
from src.model.props.corners import CornersModel
from src.model.props.player_shots import PlayerShotsModel
from src.model.market_selector import BetSignal, MarketSelector


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def prop_matches():
    """Synthetic matches with cards, corners, and shots data."""
    rng = np.random.default_rng(42)
    teams = [f"Team_{i}" for i in range(6)]
    rows = []
    date = pd.Timestamp("2024-01-01")
    for _ in range(60):
        h, a = rng.choice(teams, 2, replace=False)
        rows.append({
            "date": date,
            "home_team": h,
            "away_team": a,
            "home_goals": int(rng.poisson(1.5)),
            "away_goals": int(rng.poisson(1.2)),
            "home_shots": int(rng.poisson(12)),
            "away_shots": int(rng.poisson(10)),
            "home_sots": int(rng.poisson(4.5)),
            "away_sots": int(rng.poisson(3.8)),
            "home_cards": int(rng.poisson(2.0)),
            "away_cards": int(rng.poisson(1.8)),
            "home_corners": int(rng.poisson(5.5)),
            "away_corners": int(rng.poisson(4.5)),
            "referee": rng.choice(["Ref_A", "Ref_B", "Ref_C"]),
            "league": "EPL",
        })
        date += pd.Timedelta(days=1)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# League registry tests
# ---------------------------------------------------------------------------


class TestLeagueRegistry:
    def test_get_league_known(self):
        info = get_league("EPL")
        assert info is not None
        assert info.name == "Premier League"
        assert info.tier == 1
        assert info.has_xg is True

    def test_get_league_unknown(self):
        assert get_league("FakeLeague") is None

    def test_get_leagues_by_tier(self):
        tier1 = get_leagues_by_tier(1)
        assert all(info.tier == 1 for info in tier1)
        assert len(tier1) >= 5

    def test_get_leagues_with_xg(self):
        xg_leagues = get_leagues_with_xg()
        assert "EPL" in xg_leagues
        assert "Championship" in xg_leagues

    def test_best_edge_leagues(self):
        edge = best_edge_leagues(min_tier=2)
        assert "EPL" not in edge  # tier 1 excluded
        assert "Championship" in edge

    def test_bookmaker_margin_by_tier(self):
        assert bookmaker_margin_estimate(1) < bookmaker_margin_estimate(3)
        assert bookmaker_margin_estimate(4) > bookmaker_margin_estimate(2)

    def test_all_leagues_have_codes(self):
        for code, info in get_all_leagues().items():
            assert info.code == code


# ---------------------------------------------------------------------------
# Cards model tests
# ---------------------------------------------------------------------------


class TestCardsModel:
    def test_fit_produces_rates(self, prop_matches):
        model = CardsModel()
        model.fit(prop_matches)
        assert model._fitted
        assert len(model._team_card_rate) > 0

    def test_predict_returns_valid_prob(self, prop_matches):
        model = CardsModel()
        model.fit(prop_matches)
        pred = model.predict("Team_0", "Team_1", line=3.5)
        assert 0 <= pred.probability <= 1
        assert pred.market == "cards"
        assert pred.line == 3.5

    def test_predict_over_under(self, prop_matches):
        model = CardsModel()
        model.fit(prop_matches)
        pred_over = model.predict("Team_0", "Team_1", line=2.5)
        assert pred_over.prob_over is not None
        assert pred_over.prob_under is not None
        assert abs(pred_over.prob_over + pred_over.prob_under - 1.0) < 0.01

    def test_predict_with_referee(self, prop_matches):
        model = CardsModel()
        model.fit(prop_matches)
        pred = model.predict("Team_0", "Team_1", line=3.5, referee="Ref_A")
        assert pred is not None

    def test_predict_unknown_team_uses_default(self, prop_matches):
        model = CardsModel()
        model.fit(prop_matches)
        pred = model.predict("Unknown_FC", "Also_Unknown", line=3.5)
        assert pred.probability > 0

    def test_no_cards_column_uses_defaults(self):
        df = pd.DataFrame({
            "home_team": ["A", "B", "C"],
            "away_team": ["B", "C", "A"],
            "home_goals": [1, 2, 0],
            "away_goals": [0, 1, 1],
        })
        model = CardsModel()
        model.fit(df)
        pred = model.predict("A", "B", line=3.5)
        assert pred.probability > 0


# ---------------------------------------------------------------------------
# Corners model tests
# ---------------------------------------------------------------------------


class TestCornersModel:
    def test_fit_produces_rates(self, prop_matches):
        model = CornersModel()
        model.fit(prop_matches)
        assert model._fitted
        assert len(model._team_attack) > 0
        assert model._dispersion > 0

    def test_predict_returns_valid_prob(self, prop_matches):
        model = CornersModel()
        model.fit(prop_matches)
        pred = model.predict("Team_0", "Team_1", line=10.5)
        assert 0 <= pred.probability <= 1
        assert pred.market == "corners"

    def test_predict_over_under(self, prop_matches):
        model = CornersModel()
        model.fit(prop_matches)
        pred = model.predict("Team_0", "Team_1", line=9.5)
        assert pred.prob_over is not None
        assert pred.prob_under is not None
        assert abs(pred.prob_over + pred.prob_under - 1.0) < 0.02

    def test_predict_no_line(self, prop_matches):
        model = CornersModel()
        model.fit(prop_matches)
        pred = model.predict("Team_0", "Team_1")
        assert pred.expected_value > 0
        assert pred.line is None


# ---------------------------------------------------------------------------
# Player shots model tests
# ---------------------------------------------------------------------------


class TestPlayerShotsModel:
    def test_fit_with_sots(self, prop_matches):
        model = PlayerShotsModel()
        model.fit(prop_matches)
        assert model._fitted
        assert len(model._team_sot_rate) > 0

    def test_predict_team_level(self, prop_matches):
        model = PlayerShotsModel()
        model.fit(prop_matches)
        pred = model.predict("Team_0", "Team_1", line=1.5)
        assert 0 <= pred.probability <= 1

    def test_predict_with_player(self, prop_matches):
        model = PlayerShotsModel()
        model.fit(prop_matches)
        model.set_player_rates({"Star_Player": 3.0})
        pred = model.predict("Team_0", "Team_1", line=2.5, player="Star_Player")
        assert pred.expected_value == 3.0

    def test_predict_unknown_player(self, prop_matches):
        model = PlayerShotsModel()
        model.fit(prop_matches)
        pred = model.predict("Team_0", "Team_1", line=1.5, player="Unknown")
        assert pred.expected_value > 0
        # Should be ~20% of team rate
        team_rate = model._team_sot_rate.get("Team_0", model._league_avg)
        assert pred.expected_value < team_rate


# ---------------------------------------------------------------------------
# Market selector tests
# ---------------------------------------------------------------------------


class TestMarketSelector:
    @pytest.fixture
    def predictions_1x2(self):
        return [
            {
                "prob_home_win": 0.55, "prob_draw": 0.25, "prob_away_win": 0.20,
                "edge_confidence": 0.7,
                "lambda_home_samples": np.random.normal(1.5, 0.3, 200),
            },
            {
                "prob_home_win": 0.30, "prob_draw": 0.35, "prob_away_win": 0.35,
                "edge_confidence": 0.5,
            },
        ]

    @pytest.fixture
    def odds_1x2(self):
        return [
            {
                "home_team": "Arsenal", "away_team": "Chelsea", "league": "EPL",
                "odds_home": 2.10, "odds_draw": 3.40, "odds_away": 3.80,
            },
            {
                "home_team": "Leeds", "away_team": "Brighton", "league": "Championship",
                "odds_home": 3.50, "odds_draw": 3.20, "odds_away": 2.10,
            },
        ]

    def test_scan_1x2_finds_value(self, predictions_1x2, odds_1x2):
        selector = MarketSelector(min_edge=0.01)
        signals = selector.scan_1x2(predictions_1x2, odds_1x2)
        assert len(signals) > 0
        # Arsenal at 2.10: implied = 47.6%, model = 55% → edge = +7.4%
        arsenal_home = [s for s in signals if "Arsenal" in s.match and s.selection == "home"]
        assert len(arsenal_home) == 1
        assert arsenal_home[0].edge > 0.05

    def test_scan_1x2_filters_no_edge(self, predictions_1x2, odds_1x2):
        selector = MarketSelector(min_edge=0.50)  # impossibly high
        signals = selector.scan_1x2(predictions_1x2, odds_1x2)
        assert len(signals) == 0

    def test_signals_sorted_by_edge_kelly(self, predictions_1x2, odds_1x2):
        selector = MarketSelector(min_edge=0.001)
        signals = selector.scan_1x2(predictions_1x2, odds_1x2)
        if len(signals) >= 2:
            products = [s.edge * s.kelly for s in signals]
            assert products == sorted(products, reverse=True)

    def test_tier_assignment(self, predictions_1x2, odds_1x2):
        selector = MarketSelector(min_edge=0.001)
        signals = selector.scan_1x2(predictions_1x2, odds_1x2)
        epl_signals = [s for s in signals if s.league == "EPL"]
        champ_signals = [s for s in signals if s.league == "Championship"]
        for s in epl_signals:
            assert s.tier == 1
        for s in champ_signals:
            assert s.tier == 2

    def test_format_signals(self, predictions_1x2, odds_1x2):
        selector = MarketSelector(min_edge=0.001)
        signals = selector.scan_1x2(predictions_1x2, odds_1x2)
        report = selector.format_signals(signals)
        assert "VALUE BET" in report
        assert "Tier" in report

    def test_scan_totals(self):
        predictions = [
            {"prob_over_2_5": 0.60, "prob_under_2_5": 0.40, "edge_confidence": 0.6},
        ]
        odds = [
            {
                "home_team": "Arsenal", "away_team": "Chelsea", "league": "EPL",
                "odds_over_2_5": 1.95, "odds_under_2_5": 1.90,
            },
        ]
        selector = MarketSelector(min_edge=0.01)
        signals = selector.scan_totals(predictions, odds)
        over_signals = [s for s in signals if s.selection == "over_25"]
        assert len(over_signals) == 1
        assert over_signals[0].edge > 0

    def test_scan_props(self, prop_matches):
        cards_model = CardsModel()
        cards_model.fit(prop_matches)
        prop_pred = cards_model.predict("Team_0", "Team_1", line=3.5)

        odds = [{"odds_over": 1.85}]
        matches = ["Team_0 vs Team_1"]
        leagues = ["EPL"]

        selector = MarketSelector(min_edge=-0.10)  # low threshold to catch signal
        signals = selector.scan_props([prop_pred], odds, matches, leagues)
        assert len(signals) > 0

    def test_bet_signal_is_value(self):
        sig = BetSignal(
            match="A vs B", league="EPL", market="1x2", selection="home",
            odds=2.0, model_prob=0.60, implied_prob=0.50, edge=0.10,
            margin=0.01, kelly=0.10, tier=1,
        )
        assert sig.is_value is True

        sig_no_value = BetSignal(
            match="A vs B", league="EPL", market="1x2", selection="home",
            odds=2.0, model_prob=0.48, implied_prob=0.50, edge=-0.02,
            margin=0.01, kelly=0.0, tier=1,
        )
        assert sig_no_value.is_value is False
