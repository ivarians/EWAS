"""Pipeline scheduler — orchestrates data ingestion, model fitting, and edge detection.

Can be run:
    - Manually: python -m src.pipeline.scheduler daily
    - Via cron: 0 6 * * * cd /path/to/EWAS && python -m src.pipeline.scheduler daily
    - Via Prefect (optional, if installed): imported as flows

Commands:
    daily    — Full refresh: ingest data, run quality checks, refit model
    hourly   — Odds scan: fetch odds, detect edge, log signals
    backfill — Historical backfill: ingest multiple seasons
    status   — Show DB stats and data freshness
"""

import argparse
import logging
import sys
from typing import List

import numpy as np
import pandas as pd

from src.pipeline.ingest import IngestResult, ingest_fbref
from src.storage.duckdb_store import DuckDBStore

logger = logging.getLogger(__name__)

# Default leagues to track (Phase 3 will expand this)
DEFAULT_LEAGUES = [
    ("EPL", 2024),
    ("Championship", 2024),
    ("La_Liga", 2024),
    ("Bundesliga", 2024),
    ("Serie_A", 2024),
    ("Ligue_1", 2024),
]


def cmd_daily(leagues: List[tuple] = None, db_path: str = None):
    """Daily pipeline: ingest → quality → model refit."""
    leagues = leagues or DEFAULT_LEAGUES
    store = DuckDBStore(path=db_path) if db_path else DuckDBStore()

    results: List[IngestResult] = []
    for league, season in leagues:
        logger.info("Ingesting %s %d...", league, season)
        result = ingest_fbref(store, league, season)
        results.append(result)
        _report_result(result)

    _report_summary(results)

    if all(r.ok for r in results):
        logger.info("Daily pipeline complete — refitting model")
        _refit_model(store)
    else:
        logger.warning("Daily pipeline complete with issues — model refit skipped")

    store.close()


def cmd_hourly(sport: str = "EPL", db_path: str = None):
    """Hourly pipeline: fetch odds, detect edge."""
    from src.data.odds_collector import OddsCollector

    store = DuckDBStore(path=db_path) if db_path else DuckDBStore()
    collector = OddsCollector()

    if not collector.api_key:
        logger.warning("ODDS_API_KEY not set — hourly odds scan skipped")
        store.close()
        return

    logger.info("Fetching odds for %s...", sport)
    odds_df = collector.fetch_odds(sport)
    if odds_df.empty:
        logger.warning("No odds returned for %s", sport)
        store.close()
        return

    n = store.upsert_odds(odds_df)
    logger.info("Stored %d odds rows", n)

    signals = _detect_edge(store, sport)
    for s in signals:
        logger.info("EDGE: %s %s — edge=%.1f%% kelly=%.2f%%",
                     s.get("match", ""), s.get("market", ""),
                     s.get("edge", 0) * 100, s.get("kelly", 0) * 100)

    store.close()


def cmd_backfill(league: str, start_season: int, end_season: int, db_path: str = None):
    """Backfill multiple seasons for a league."""
    store = DuckDBStore(path=db_path) if db_path else DuckDBStore()

    for season in range(start_season, end_season + 1):
        logger.info("Backfilling %s %d...", league, season)
        result = ingest_fbref(store, league, season)
        _report_result(result)

    logger.info("Backfill complete for %s (%d-%d)", league, start_season, end_season)
    store.close()


def cmd_status(db_path: str = None):
    """Show database stats and data freshness."""
    store = DuckDBStore(path=db_path) if db_path else DuckDBStore()

    info = store.table_info()
    print("\n=== EWAS Database Status ===")
    for table, count in info.items():
        print(f"  {table:<15} {count:>8} rows")

    df = store.query_matches(limit=5)
    if not df.empty:
        print("\n  Latest matches:")
        for _, m in df.iloc[::-1].head(5).iterrows():
            print(f"    {m['date']}  {m['home_team']} {m.get('home_goals', '?')}-{m.get('away_goals', '?')} {m['away_team']}  ({m['league']})")

    from src.pipeline.quality import check_freshness
    all_matches = store.query_matches()
    issues = check_freshness(all_matches)
    for issue in issues:
        prefix = {"critical": "✗", "warning": "⚠", "info": "✓"}.get(issue.severity, "?")
        print(f"  {prefix} {issue.message}")

    store.close()


def _refit_model(store: DuckDBStore):
    """Refit the Hier-Bayes model on the latest data."""
    from config.settings import HIER_DECAY_RATE, HIER_SHRINKAGE
    from src.model.xg_predictor import HierBayesPredictor

    matches = store.get_matches_df()
    if matches.empty or len(matches) < 20:
        logger.warning("Not enough matches (%d) for model refit", len(matches))
        return

    from src.utils.helpers import normalize_matches
    matches = normalize_matches(matches)

    target = "goals"
    if "xg_home" in matches.columns and matches["xg_home"].notna().sum() > len(matches) * 0.5:
        target = "xg"
        logger.info("Using xG as target (coverage > 50%%)")

    pred = HierBayesPredictor(shrinkage=HIER_SHRINKAGE, decay_rate=HIER_DECAY_RATE, target=target)
    pred.fit(matches, target=target)
    pred.save()
    logger.info("Model refitted on %d matches (target=%s)", len(matches), target)


def _detect_edge(store: DuckDBStore, sport: str) -> List[dict]:
    """Detect betting edge by comparing model probabilities to odds."""
    from src.model.xg_predictor import HierBayesPredictor, _compute_prob_samples_vectorized
    from src.model.staking import bayesian_kelly

    pred = HierBayesPredictor()
    if not pred.load():
        logger.warning("No model loaded — edge detection skipped")
        return []

    matches = store.get_matches_df()
    if matches.empty:
        return []

    signals = []
    odds_df = store.execute("SELECT * FROM odds WHERE is_closing = false").fetchdf()
    if odds_df.empty:
        return []

    for match_id in odds_df["match_id"].unique():
        match_odds = odds_df[odds_df["match_id"] == match_id]
        home_odds_row = match_odds[
            (match_odds["market"] == "h2h") & (match_odds["selection"] == "home")
        ]
        if home_odds_row.empty:
            continue

        home_odds = float(home_odds_row.iloc[0]["odds"])
        match_row = matches[matches["id"] == match_id] if "id" in matches.columns else pd.DataFrame()
        if match_row.empty:
            continue

        m = match_row.iloc[0]
        prediction = pred.predict(
            home_team_id=m["home_team"],
            away_team_id=m["away_team"],
            home_odds=home_odds,
            n_samples=200,
            uncertainty=True,
        )

        edge = prediction.get("edge")
        if edge is not None and edge > 0.02:
            lh_s = prediction.get("lambda_home_samples")
            la_s = prediction.get("lambda_away_samples")
            if lh_s is not None and la_s is not None:
                prob_samples_all = _compute_prob_samples_vectorized(
                    lh_s, la_s, 10, prediction.get("rho", 0),
                )
                home_prob_samples = prob_samples_all[:, 0]
            else:
                home_prob_samples = np.array([prediction["prob_home_win"]])
            kelly = bayesian_kelly(home_odds, home_prob_samples)
            signals.append({
                "match": f"{m['home_team']} vs {m['away_team']}",
                "market": "1x2_home",
                "edge": edge,
                "kelly": kelly,
                "confidence": prediction.get("edge_confidence", 0),
            })

    return sorted(signals, key=lambda s: s["edge"], reverse=True)


def _report_result(result: IngestResult):
    status = "✓" if result.ok else "✗"
    logger.info("%s %s: %d rows", status, result.source, result.rows_written)
    for issue in result.issues:
        if issue.severity == "critical":
            logger.error("  CRITICAL: %s", issue.message)
        elif issue.severity == "warning":
            logger.warning("  WARNING: %s", issue.message)


def _report_summary(results: List[IngestResult]):
    total = sum(r.rows_written for r in results)
    criticals = sum(1 for r in results for i in r.issues if i.severity == "critical")
    warnings = sum(1 for r in results for i in r.issues if i.severity == "warning")
    logger.info("Summary: %d rows, %d critical, %d warnings", total, criticals, warnings)


def main():
    parser = argparse.ArgumentParser(description="EWAS Pipeline Scheduler")
    sub = parser.add_subparsers(dest="command")

    sub.add_parser("daily", help="Full daily refresh")
    sub.add_parser("hourly", help="Hourly odds scan")
    sub.add_parser("status", help="Show database status")

    bf = sub.add_parser("backfill", help="Historical backfill")
    bf.add_argument("league", type=str)
    bf.add_argument("start", type=int)
    bf.add_argument("end", type=int)

    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    if args.command == "daily":
        cmd_daily()
    elif args.command == "hourly":
        cmd_hourly()
    elif args.command == "status":
        cmd_status()
    elif args.command == "backfill":
        cmd_backfill(args.league, args.start, args.end)
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
