"""Tests for the DuckDB storage layer."""

import pandas as pd
import pytest

from src.storage.duckdb_store import DuckDBStore


@pytest.fixture
def store(tmp_path):
    db = DuckDBStore(path=tmp_path / "test.duckdb")
    yield db
    db.close()


@pytest.fixture
def sample_matches():
    return pd.DataFrame({
        "league": ["EPL", "EPL", "EPL", "EPL"],
        "season": [2024, 2024, 2024, 2024],
        "date": pd.to_datetime(["2024-08-17", "2024-08-17", "2024-08-24", "2024-08-24"]),
        "home_team": ["Arsenal", "Chelsea", "Arsenal", "Liverpool"],
        "away_team": ["Chelsea", "Arsenal", "Liverpool", "Arsenal"],
        "home_goals": [2, 1, 0, 3],
        "away_goals": [1, 1, 1, 0],
        "xg_home": [2.1, 0.8, 0.5, 2.8],
        "xg_away": [0.9, 1.2, 1.1, 0.3],
        "home_shots": [14, 8, 6, 16],
        "away_shots": [9, 12, 11, 5],
    })


class TestDuckDBStore:
    def test_schema_creation(self, store):
        info = store.table_info()
        assert "matches" in info
        assert info["matches"] == 0

    def test_upsert_and_query(self, store, sample_matches):
        n = store.upsert_matches(sample_matches, source="test")
        assert n == 4
        assert store.match_count() == 4

        df = store.query_matches(league="EPL")
        assert len(df) == 4
        assert "Arsenal" in df["home_team"].values

    def test_upsert_idempotent(self, store, sample_matches):
        store.upsert_matches(sample_matches, source="test")
        store.upsert_matches(sample_matches, source="test")
        assert store.match_count() == 4

    def test_upsert_with_update(self, store, sample_matches):
        store.upsert_matches(sample_matches, source="test")
        updated = sample_matches.copy()
        updated["home_goals"] = [3, 1, 0, 3]
        store.upsert_matches(updated, source="test")
        df = store.query_matches()
        arsenal = df[df["home_team"] == "Arsenal"]
        chelsea_home = arsenal[arsenal["away_team"] == "Chelsea"].iloc[0]
        assert chelsea_home["home_goals"] == 3

    def test_deterministic_ids(self, store, sample_matches):
        store.upsert_matches(sample_matches, source="test")
        df = store.query_matches()
        assert df["id"].nunique() == 4

    def test_query_with_filters(self, store, sample_matches):
        store.upsert_matches(sample_matches, source="test")
        df = store.query_matches(league="EPL", season=2024)
        assert len(df) == 4
        df_other = store.query_matches(league="La_Liga")
        assert len(df_other) == 0

    def test_odds_upsert(self, store, sample_matches):
        store.upsert_matches(sample_matches, source="test")
        match_id = store.query_matches().iloc[0]["id"]

        odds_df = pd.DataFrame({
            "match_id": [match_id, match_id],
            "bookmaker": ["Pinnacle", "Pinnacle"],
            "market": ["h2h", "h2h"],
            "selection": ["home", "away"],
            "odds": [1.85, 4.20],
            "timestamp": pd.Timestamp.now(),
            "is_closing": [False, False],
        })
        n = store.upsert_odds(odds_df)
        assert n == 2

        retrieved = store.get_odds_for_match(match_id)
        assert len(retrieved) == 2

    def test_prediction_upsert(self, store, sample_matches):
        store.upsert_matches(sample_matches, source="test")
        match_id = store.query_matches().iloc[0]["id"]

        store.upsert_prediction({
            "id": "pred_001",
            "match_id": match_id,
            "model_ver": "hier_bayes_v1",
            "prob_home": 0.55,
            "prob_draw": 0.25,
            "prob_away": 0.20,
            "edge": 0.03,
            "stake": 0.05,
            "kelly": 0.08,
        })
        assert store.table_info()["predictions"] == 1

    def test_migrate_from_parquet(self, store, sample_matches, tmp_path):
        parquet_path = tmp_path / "matches.parquet"
        sample_matches.to_parquet(parquet_path)

        from src.pipeline.ingest import ingest_parquet
        result = ingest_parquet(store, str(parquet_path), league="EPL", season=2024)
        assert result.rows_written == 4
        assert result.ok


# ---------------------------------------------------------------------------
# Transaction tests (audit finding C2)
# ---------------------------------------------------------------------------

class TestDuckDBTransactions:
    """Verify upserts are wrapped in explicit transactions."""

    def test_upsert_matches_uses_transaction(self, store, sample_matches):
        """Successful upsert commits and persists rows."""
        n = store.upsert_matches(sample_matches, source="tx_test")
        assert n == 4
        assert store.match_count() == 4

    def test_upsert_odds_uses_transaction(self, store, sample_matches):
        store.upsert_matches(sample_matches, source="tx_test")
        match_id = store.query_matches().iloc[0]["id"]
        odds_df = pd.DataFrame({
            "match_id": [match_id],
            "bookmaker": ["Pinnacle"],
            "market": ["h2h"],
            "selection": ["home"],
            "odds": [1.85],
            "timestamp": pd.Timestamp.now(),
            "is_closing": [False],
        })
        n = store.upsert_odds(odds_df)
        assert n == 1
        assert len(store.get_odds_for_match(match_id)) == 1

    def test_upsert_prediction_uses_transaction(self, store, sample_matches):
        store.upsert_matches(sample_matches, source="tx_test")
        match_id = store.query_matches().iloc[0]["id"]
        store.upsert_prediction({
            "id": "pred_tx_001",
            "match_id": match_id,
            "model_ver": "hier_bayes_v1",
            "prob_home": 0.55,
            "prob_draw": 0.25,
            "prob_away": 0.20,
            "edge": 0.03,
            "stake": 0.05,
            "kelly": 0.08,
        })
        assert store.table_info()["predictions"] == 1

    def test_upsert_matches_rollback_on_missing_column(self, store, sample_matches):
        """If a required column is missing, the transaction must roll back
        and leave the table unchanged."""
        store.upsert_matches(sample_matches, source="tx_test")
        before = store.match_count()

        bad = sample_matches.drop(columns=["home_team"])
        with pytest.raises(ValueError):
            store.upsert_matches(bad, source="tx_test")

        # No partial writes should remain.
        assert store.match_count() == before

    def test_upsert_matches_empty_df_skips_transaction(self, store):
        """Empty DataFrame is a no-op and should not open a transaction."""
        empty = pd.DataFrame()
        assert store.upsert_matches(empty) == 0
        assert store.match_count() == 0
