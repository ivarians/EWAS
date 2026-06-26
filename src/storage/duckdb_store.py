"""DuckDB storage layer — replaces Parquet files with a queryable database.

Schema:
    matches    — fixture results with goals, xG, shots
    odds       — bookmaker odds (opening + closing) per match/market
    predictions— model predictions with edge and stake
    features   — materialized feature store (rolling xG, ELO, form)

All writes are idempotent via INSERT OR REPLACE on natural keys.
Migrations are version-tracked in the _meta table.

All upsert operations are wrapped in explicit transactions with
ROLLBACK on error to ensure atomicity under concurrent access.
"""

import logging
from pathlib import Path
from typing import Dict, Optional

import duckdb
import pandas as pd

from config.settings import BASE_DIR

logger = logging.getLogger(__name__)

DB_PATH = BASE_DIR / "data" / "ewas.duckdb"

_SCHEMA_VERSION = 1

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS matches (
    id           BIGINT PRIMARY KEY,
    league       VARCHAR NOT NULL,
    season       INTEGER NOT NULL,
    date         DATE NOT NULL,
    home_team    VARCHAR NOT NULL,
    away_team    VARCHAR NOT NULL,
    home_goals   INTEGER,
    away_goals   INTEGER,
    xg_home      DOUBLE,
    xg_away      DOUBLE,
    home_shots   INTEGER DEFAULT 0,
    away_shots   INTEGER DEFAULT 0,
    source       VARCHAR DEFAULT 'unknown',
    ingested_at  TIMESTAMP DEFAULT now()
);

CREATE TABLE IF NOT EXISTS odds (
    id           BIGINT PRIMARY KEY,
    match_id     BIGINT REFERENCES matches(id),
    bookmaker    VARCHAR NOT NULL,
    market       VARCHAR NOT NULL,
    selection    VARCHAR NOT NULL,
    odds         DOUBLE NOT NULL,
    timestamp    TIMESTAMP DEFAULT now(),
    is_closing   BOOLEAN DEFAULT false
);

CREATE TABLE IF NOT EXISTS predictions (
    id           VARCHAR PRIMARY KEY,
    match_id     BIGINT REFERENCES matches(id),
    model_ver    VARCHAR NOT NULL,
    prob_home    DOUBLE,
    prob_draw    DOUBLE,
    prob_away    DOUBLE,
    edge         DOUBLE,
    stake        DOUBLE,
    kelly        DOUBLE,
    created_at   TIMESTAMP DEFAULT now()
);

CREATE TABLE IF NOT EXISTS _meta (
    key   VARCHAR PRIMARY KEY,
    value VARCHAR
);

CREATE INDEX IF NOT EXISTS idx_matches_league_season
    ON matches(league, season);
CREATE INDEX IF NOT EXISTS idx_matches_date
    ON matches(date);
CREATE INDEX IF NOT EXISTS idx_odds_match
    ON odds(match_id);
CREATE INDEX IF NOT EXISTS idx_predictions_match
    ON predictions(match_id);
"""


class DuckDBStore:
    """Thin wrapper around DuckDB with schema management and CRUD.

    All write operations are wrapped in explicit transactions to ensure
    atomicity and protect against partial writes under concurrent access.
    """

    def __init__(self, path: Optional[Path] = None, read_only: bool = False):
        self.path = Path(path) if path else DB_PATH
        self.read_only = read_only
        self._conn: Optional[duckdb.DuckDBPyConnection] = None
        self._connect()

    def _connect(self):
        if self.read_only:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._conn = duckdb.connect(str(self.path), read_only=True)
        else:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._conn = duckdb.connect(str(self.path))
            self._migrate()

    def _migrate(self):
        """Apply schema migrations inside an explicit transaction.

        Wrapping the DDL and the _meta version update in a single
        BEGIN/COMMIT ensures that if the meta update fails after the
        schema changes, the entire migration is rolled back, preventing
        inconsistency between the actual schema and the recorded version.
        """
        self.conn.execute("BEGIN TRANSACTION")
        try:
            self.conn.execute(_SCHEMA_SQL)
            row = self.conn.execute(
                "SELECT value FROM _meta WHERE key='schema_version'"
            ).fetchone()
            current = int(row[0]) if row else 0
            if current < _SCHEMA_VERSION:
                self.conn.execute(
                    "INSERT OR REPLACE INTO _meta VALUES ('schema_version', ?)",
                    [str(_SCHEMA_VERSION)],
                )
                logger.info("DuckDB migrated to schema version %d", _SCHEMA_VERSION)
            self.conn.execute("COMMIT")
        except Exception:
            try:
                self.conn.execute("ROLLBACK")
            except Exception as rb_exc:  # pragma: no cover
                logger.error("ROLLBACK failed during migration: %s", rb_exc)
            raise

    @property
    def conn(self) -> duckdb.DuckDBPyConnection:
        if self._conn is None:
            self._connect()
        return self._conn

    def close(self):
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    # ------------------------------------------------------------------
    # Transaction helpers
    # ------------------------------------------------------------------

    def _run_in_transaction(self, fn, *args, **kwargs):
        """Execute fn(*args, **kwargs) inside an explicit transaction.

        Uses BEGIN TRANSACTION ... COMMIT on success and ROLLBACK on
        exception. DuckDB's default isolation is snapshot isolation;
        wrapping writes explicitly prevents partial writes from being
        visible to concurrent readers.
        """
        if self.read_only:
            return fn(*args, **kwargs)
        self.conn.execute("BEGIN TRANSACTION")
        try:
            result = fn(*args, **kwargs)
            self.conn.execute("COMMIT")
            return result
        except Exception:
            try:
                self.conn.execute("ROLLBACK")
            except Exception as rb_exc:  # pragma: no cover
                logger.error("ROLLBACK failed: %s", rb_exc)
            raise

    # ------------------------------------------------------------------
    # Matches
    # ------------------------------------------------------------------

    def upsert_matches(self, df: pd.DataFrame, source: str = "unknown") -> int:
        """Insert or replace matches. Returns number of rows written."""
        if df.empty:
            return 0

        def _do_upsert():
            df_local = df.copy()
            if "source" not in df_local.columns:
                df_local["source"] = source
            if "ingested_at" not in df_local.columns:
                df_local["ingested_at"] = pd.Timestamp.now()

            required = ["league", "season", "date", "home_team", "away_team"]
            for col in required:
                if col not in df_local.columns:
                    raise ValueError(f"upsert_matches: missing column '{col}'")

            if "id" not in df_local.columns:
                df_local["id"] = self._assign_match_ids(df_local)

            for col in ("home_goals", "away_goals", "xg_home", "xg_away",
                         "home_shots", "away_shots"):
                if col not in df_local.columns:
                    df_local[col] = pd.NA

            df_local["home_goals"] = pd.to_numeric(df_local["home_goals"], errors="coerce")
            df_local["away_goals"] = pd.to_numeric(df_local["away_goals"], errors="coerce")
            df_local["home_shots"] = pd.to_numeric(df_local["home_shots"], errors="coerce").fillna(0).astype(int)
            df_local["away_shots"] = pd.to_numeric(df_local["away_shots"], errors="coerce").fillna(0).astype(int)
            df_local["date"] = pd.to_datetime(df_local["date"])

            self.conn.register("_tmp_matches", df_local)
            self.conn.execute(
                """
                INSERT OR REPLACE INTO matches
                (id, league, season, date, home_team, away_team,
                 home_goals, away_goals, xg_home, xg_away,
                 home_shots, away_shots, source, ingested_at)
                SELECT id, league, season, date, home_team, away_team,
                       home_goals, away_goals, xg_home, xg_away,
                       home_shots, away_shots, source, ingested_at
                FROM _tmp_matches
                """
            )
            self.conn.unregister("_tmp_matches")
            return len(df_local)

        n = self._run_in_transaction(_do_upsert)
        logger.info("Upserted %d matches (source=%s)", n, source)
        return n

    def _assign_match_ids(self, df: pd.DataFrame) -> pd.Series:
        """Deterministic ID: hash of (league, season, date, home_team, away_team)."""
        import hashlib

        keys = (
            df["league"].astype(str) + "|"
            + df["season"].astype(str) + "|"
            + df["date"].astype(str) + "|"
            + df["home_team"].astype(str) + "|"
            + df["away_team"].astype(str)
        )
        return keys.apply(lambda k: int(hashlib.md5(k.encode()).hexdigest()[:8], 16))

    def query_matches(
        self,
        league: Optional[str] = None,
        season: Optional[int] = None,
        limit: Optional[int] = None,
    ) -> pd.DataFrame:
        """Query matches with optional filters."""
        sql = "SELECT * FROM matches WHERE 1=1"
        params: list = []
        if league:
            sql += " AND league = ?"
            params.append(league)
        if season:
            sql += " AND season = ?"
            params.append(season)
        sql += " ORDER BY date"
        if limit:
            sql += f" LIMIT {limit}"
        return self.conn.execute(sql, params).fetchdf()

    def get_matches_df(self, normalize: bool = True) -> pd.DataFrame:
        """Return all matches as a DataFrame, optionally normalised."""
        df = self.conn.execute("SELECT * FROM matches ORDER BY date").fetchdf()
        if normalize and not df.empty and "date" in df.columns:
            df["date"] = pd.to_datetime(df["date"])
        return df

    def match_count(self) -> int:
        return self.conn.execute("SELECT COUNT(*) FROM matches").fetchone()[0]

    # ------------------------------------------------------------------
    # Odds
    # ------------------------------------------------------------------

    def upsert_odds(self, df: pd.DataFrame) -> int:
        if df.empty:
            return 0

        def _do_upsert():
            df_local = df.copy()
            if "id" not in df_local.columns:
                import hashlib
                def _hash_row(row):
                    key = f"{row['match_id']}|{row['bookmaker']}|{row['market']}|{row['selection']}|{row.get('timestamp', '')}"
                    return int(hashlib.md5(key.encode()).hexdigest()[:8], 16)
                df_local["id"] = df_local.apply(_hash_row, axis=1)

            self.conn.register("_tmp_odds", df_local)
            self.conn.execute(
                """
                INSERT OR REPLACE INTO odds
                (id, match_id, bookmaker, market, selection, odds, timestamp, is_closing)
                SELECT id, match_id, bookmaker, market, selection, odds, timestamp, is_closing
                FROM _tmp_odds
                """
            )
            self.conn.unregister("_tmp_odds")
            return len(df_local)

        n = self._run_in_transaction(_do_upsert)
        logger.info("Upserted %d odds rows", n)
        return n

    def get_odds_for_match(self, match_id: int) -> pd.DataFrame:
        return self.conn.execute(
            "SELECT * FROM odds WHERE match_id = ? ORDER BY timestamp",
            [int(match_id)],
        ).fetchdf()

    # ------------------------------------------------------------------
    # Predictions
    # ------------------------------------------------------------------

    def upsert_prediction(self, pred: Dict) -> None:
        def _do_upsert():
            self.conn.execute(
                """
                INSERT OR REPLACE INTO predictions
                (id, match_id, model_ver, prob_home, prob_draw, prob_away, edge, stake, kelly)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    str(pred["id"]),
                    int(pred["match_id"]) if pred.get("match_id") is not None else None,
                    str(pred.get("model_ver", "unknown")),
                    pred.get("prob_home"),
                    pred.get("prob_draw"),
                    pred.get("prob_away"),
                    pred.get("edge"),
                    pred.get("stake"),
                    pred.get("kelly"),
                ],
            )

        self._run_in_transaction(_do_upsert)

    # ------------------------------------------------------------------
    # Utility
    # ------------------------------------------------------------------

    def table_info(self) -> Dict:
        """Return row counts per table for diagnostics."""
        tables = ["matches", "odds", "predictions"]
        return {
            t: self.conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
            for t in tables
        }

    def execute(self, sql: str, params: Optional[list] = None):
        """Execute raw SQL."""
        if params:
            return self.conn.execute(sql, params)
        return self.conn.execute(sql)
