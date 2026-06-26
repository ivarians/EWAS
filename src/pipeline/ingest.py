"""Incremental ingestion — upsert scraped data into DuckDB with dedup.

Each ingest function:
1. Fetches data from a source (FBref, Understat, API-football, CSV)
2. Normalises to the unified schema
3. Runs quality checks
4. Upserts into DuckDB (INSERT OR REPLACE)
5. Returns an IngestResult with stats and any issues
"""

import logging
from dataclasses import dataclass, field
from typing import List, Optional

import pandas as pd

from src.data.understat import fetch_league_xg
from src.data.thesportsdb import fetch_league_data
from src.pipeline.quality import Issue, run_all_checks
from src.storage.duckdb_store import DuckDBStore
from src.utils.helpers import normalize_matches

logger = logging.getLogger(__name__)


@dataclass
class IngestResult:
    source: str
    rows_written: int
    issues: List[Issue] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not any(i.severity == "critical" for i in self.issues)


def ingest_fbref(
    store: DuckDBStore,
    league: str,
    season: int,
) -> IngestResult:
    """Ingest a league season from FBref into DuckDB."""
    from src.data.fbref import fetch_league

    df = fetch_league(league, season)
    if df.empty:
        return IngestResult(
            source=f"fbref:{league}:{season}",
            rows_written=0,
            issues=[Issue("critical", "matches", f"FBref returned no data for {league} {season}")],
        )

    issues = run_all_checks(df, league=league, season=season)
    n = store.upsert_matches(df, source="fbref")
    return IngestResult(source=f"fbref:{league}:{season}", rows_written=n, issues=issues)


def ingest_understat(
    store: DuckDBStore,
    league: str,
    season: int,
) -> IngestResult:
    """Ingest xG data from Understat (top leagues only)."""
    df = fetch_league_xg(league, season)
    if df.empty:
        return IngestResult(
            source=f"understat:{league}:{season}",
            rows_written=0,
            issues=[Issue("warning", "matches", f"Understat returned no data for {league} {season}")],
        )

    df["league"] = league
    df["season"] = season
    df["home_shots"] = 0
    df["away_shots"] = 0

    issues = run_all_checks(df, league=league, season=season)
    n = store.upsert_matches(df, source="understat")
    return IngestResult(source=f"understat:{league}:{season}", rows_written=n, issues=issues)


def ingest_thesportsdb(
    store: DuckDBStore,
    league_name: str,
    season: str,
) -> IngestResult:
    """Ingest from TheSportsDB (free, covers many leagues)."""
    df = fetch_league_data(league_name, season)
    if df.empty:
        return IngestResult(
            source=f"thesportsdb:{league_name}:{season}",
            rows_written=0,
            issues=[Issue("warning", "matches", f"TheSportsDB returned no data for {league_name} {season}")],
        )

    df = normalize_matches(df)
    df["league"] = league_name
    df["season"] = int(season.split("-")[0])
    if "home_shots" not in df.columns:
        df["home_shots"] = 0
        df["away_shots"] = 0

    issues = run_all_checks(df, league=league_name, season=df["season"].iloc[0])
    n = store.upsert_matches(df, source="thesportsdb")
    return IngestResult(source=f"thesportsdb:{league_name}:{season}", rows_written=n, issues=issues)


def ingest_csv(store: DuckDBStore, csv_path: str, league: str = "unknown", season: int = 0) -> IngestResult:
    """Ingest from a CSV file (football-data.co.uk format)."""
    df = pd.read_csv(csv_path, encoding="latin1")
    df = normalize_matches(df)
    df["league"] = league
    df["season"] = season
    if "home_shots" not in df.columns:
        df["home_shots"] = 0
        df["away_shots"] = 0

    issues = run_all_checks(df, league=league, season=season)
    n = store.upsert_matches(df, source="csv")
    return IngestResult(source=f"csv:{csv_path}", rows_written=n, issues=issues)


def ingest_parquet(store: DuckDBStore, parquet_path: str, league: str = "unknown", season: int = 0) -> IngestResult:
    """Ingest from a Parquet file (existing EWAS format)."""
    df = pd.read_parquet(parquet_path)
    df = normalize_matches(df)
    if "league" not in df.columns:
        df["league"] = league
    if "season" not in df.columns:
        df["season"] = season
    if "home_shots" not in df.columns:
        df["home_shots"] = 0
        df["away_shots"] = 0
    if "ingested_at" not in df.columns:
        df["ingested_at"] = pd.Timestamp.now()

    issues = run_all_checks(df)
    n = store.upsert_matches(df, source="parquet")
    return IngestResult(source=f"parquet:{parquet_path}", rows_written=n, issues=issues)


def migrate_parquet_to_duckdb(parquet_path: str, db_path: Optional[str] = None) -> IngestResult:
    """One-time migration: load existing matches.parquet into DuckDB."""
    store = DuckDBStore(path=db_path) if db_path else DuckDBStore()
    return ingest_parquet(store, parquet_path)
