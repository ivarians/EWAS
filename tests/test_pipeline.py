"""Tests for data quality checks and feature store."""

import pandas as pd
import pytest

from src.pipeline.quality import (
    check_anomalies,
    check_coverage,
    check_freshness,
    run_all_checks,
)
from src.pipeline.features import compute_team_features, build_feature_matrix


@pytest.fixture
def clean_matches():
    return pd.DataFrame({
        "league": ["EPL"] * 10,
        "season": [2024] * 10,
        "date": pd.to_datetime(["2024-08-01", "2024-08-08", "2024-08-15",
                                "2024-08-22", "2024-08-29", "2024-09-05",
                                "2024-09-12", "2024-09-19", "2024-09-26",
                                "2024-10-03"]),
        "home_team": ["A", "B", "C", "A", "B", "C", "A", "B", "C", "A"],
        "away_team": ["B", "C", "A", "B", "C", "A", "B", "C", "A", "B"],
        "home_goals": [2, 1, 0, 3, 1, 2, 0, 1, 2, 1],
        "away_goals": [1, 0, 1, 0, 2, 0, 1, 1, 0, 1],
        "xg_home": [1.8, 1.2, 0.3, 2.5, 0.9, 1.7, 0.2, 1.1, 2.0, 1.0],
        "xg_away": [0.7, 0.4, 1.1, 0.1, 1.9, 0.2, 1.0, 0.9, 0.3, 1.2],
        "home_shots": [12, 8, 5, 15, 7, 13, 4, 9, 14, 8],
        "away_shots": [8, 5, 11, 3, 14, 4, 10, 9, 5, 10],
        "ingested_at": [pd.Timestamp.now()] * 10,
    })


class TestQualityChecks:
    def test_fresh_data_passes(self, clean_matches):
        issues = check_freshness(clean_matches, max_age_hours=48)
        assert all(i.severity != "critical" for i in issues)

    def test_stale_data_warns(self, clean_matches):
        stale = clean_matches.copy()
        stale["ingested_at"] = pd.Timestamp.now() - pd.Timedelta(hours=72)
        issues = check_freshness(stale, max_age_hours=48)
        assert any(i.severity == "warning" for i in issues)

    def test_no_ingested_at_column(self):
        df = pd.DataFrame({"home_team": ["A"], "away_team": ["B"]})
        issues = check_freshness(df)
        assert any(i.severity == "critical" for i in issues)

    def test_anomalies_detect_extreme_goals(self):
        df = pd.DataFrame({
            "home_team": ["A", "B"],
            "away_team": ["B", "A"],
            "home_goals": [20, 1],
            "away_goals": [0, 1],
        })
        issues = check_anomalies(df)
        assert any("home goals" in i.message for i in issues)

    def test_anomalies_detect_same_team(self):
        df = pd.DataFrame({
            "home_team": ["A", "B"],
            "away_team": ["A", "B"],
            "home_goals": [1, 2],
            "away_goals": [0, 1],
        })
        issues = check_anomalies(df)
        assert any(i.severity == "critical" for i in issues)

    def test_coverage_low_matches(self, clean_matches):
        issues = check_coverage(clean_matches, "EPL", 2024, min_matches=20)
        assert any("Only 10 matches" in i.message for i in issues)

    def test_coverage_sufficient(self, clean_matches):
        issues = check_coverage(clean_matches, "EPL", 2024, min_matches=5)
        assert not any(i.severity == "warning" for i in issues if "matches" in i.message)

    def test_run_all_checks_sorted(self, clean_matches):
        issues = run_all_checks(clean_matches, league="EPL", season=2024)
        severities = [i.severity for i in issues]
        severity_order = {"critical": 0, "warning": 1, "info": 2}
        indices = [severity_order.get(s, 3) for s in severities]
        assert indices == sorted(indices)


class TestFeatureStore:
    def test_compute_features_returns_expected_keys(self, clean_matches):
        feats = compute_team_features(clean_matches, "A", as_of_date=pd.Timestamp("2024-10-01"))
        expected_keys = {
            "rolling_xg_for", "rolling_xg_against",
            "rolling_goals_for", "rolling_goals_against",
            "form", "rest_days", "match_count",
        }
        assert expected_keys.issubset(feats.keys())

    def test_features_for_new_team_use_defaults(self, clean_matches):
        feats = compute_team_features(clean_matches, "NewTeam",
                                       as_of_date=pd.Timestamp("2024-10-01"))
        assert feats["match_count"] == 0
        assert feats["form"] == 0.5

    def test_features_respect_as_of_date(self, clean_matches):
        early = compute_team_features(clean_matches, "A",
                                       as_of_date=pd.Timestamp("2024-08-16"))
        late = compute_team_features(clean_matches, "A",
                                     as_of_date=pd.Timestamp("2024-10-01"))
        assert late["match_count"] > early["match_count"]

    def test_build_feature_matrix_shape(self, clean_matches):
        fm = build_feature_matrix(clean_matches, window=5)
        assert len(fm) == len(clean_matches)
        assert "elo_home" in fm.columns
        assert "h_rolling_xg_for" in fm.columns
        assert "a_form" in fm.columns

    def test_build_feature_matrix_walk_forward(self, clean_matches):
        """Feature at match i should only use matches before i."""
        fm = build_feature_matrix(clean_matches, window=5)
        # First match: no history → default match_count = 0
        assert fm.iloc[0]["h_match_count"] == 0
        # Later matches should have accumulated history
        assert fm.iloc[-1]["h_match_count"] > 0
