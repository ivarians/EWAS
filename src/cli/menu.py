"""CLI menu and user interaction handlers."""

import logging
import sys

import numpy as np
import pandas as pd

from config.settings import DATA_DIR
from src.analysis.referee import RefereeAnalyzer
from src.data.collector import FootballDataCollector
from src.data.database import Database
from src.data.understat import LEAGUE_MAP, fetch_league_xg
from src.model.ablation import run_ablation
from src.model.optimizer import optimize_hyperparameters
from src.model.parlay_optimizer import ParlayOptimizer, calculate_totals_probabilities
from src.model.predictor import ScorePredictor
from src.model.trainer import ModelTrainer
from src.utils.helpers import format_match_result, normalize_matches

logger = logging.getLogger(__name__)


def print_menu():
    print("\n--- Меню ---")
    print("1. Прогноз матча")
    print("2. Собрать данные (API / CSV)")
    print("3. Загрузить xG из Understat")
    print("4. Обучить модель (backtest accuracy)")
    print("5. Backtest")
    print("6. Holdout оценка (train/test split)")
    print("7. Оптимизация гиперпараметров (Optuna)")
    print("8. Обучить калибровку")
    print("9. Обучить XGBoost/LightGBM/MLP ансамбль")
    print("10. Ablation study (вклад каждого фактора)")
    print("11. Оптимизация экспрессов (тур)")
    print("12. Зафиксировать результат матча")
    print("13. Обновить closing line")
    print("14. Статистика прогнозов (P&L, CLV)")
    print("15. Обучить Hier-Bayes (Dixon-Coles MLE)")
    print("16. Backtest Hier-Bayes + сравнение моделей")
    print("17. Прогноз Hier-Bayes (с uncertainty)")
    print("18. Pipeline: миграция в DuckDB")
    print("19. Pipeline: статус БД")
    print("20. Pipeline: backfill (FBref)")
    print("21. Props: прогноз (карточки, угловые, удары)")
    print("22. Market selector: поиск value-ставок")
    print("23. Multi-league: обучение + прогноз")
    print("24. Portfolio: статус + P&L")
    print("25. Dashboard: запустить web-интерфейс")
    print("26. Drift: проверка качества модели")
    print("0. Выход\n")


def run_menu(database: Database, predictor: ScorePredictor,
             trainer: ModelTrainer, collector: FootballDataCollector,
             referee_analyzer: RefereeAnalyzer):
    from src.tracking.tracker import PredictionTracker
    tracker = PredictionTracker()

    while True:
        print_menu()
        try:
            choice = input("Выберите действие: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nВыход.")
            sys.exit(0)

        if choice == "1":
            cmd_predict_match(database, predictor, referee_analyzer, tracker)
        elif choice == "2":
            cmd_collect_data(collector, database)
        elif choice == "3":
            cmd_load_understat_xg(database)
        elif choice == "4":
            cmd_train_model(trainer)
        elif choice == "5":
            cmd_run_backtest(trainer)
        elif choice == "6":
            cmd_run_holdout(trainer)
        elif choice == "7":
            cmd_run_optimize(trainer, predictor)
        elif choice == "8":
            cmd_run_calibrate(trainer, predictor)
        elif choice == "9":
            cmd_run_train_ensemble(trainer, predictor)
        elif choice == "10":
            cmd_run_ablation_study()
        elif choice == "11":
            cmd_optimize_parlays(database, predictor)
        elif choice == "12":
            cmd_resolve_match(tracker)
        elif choice == "13":
            cmd_update_closing_odds(tracker)
        elif choice == "14":
            cmd_show_stats(tracker)
        elif choice == "15":
            cmd_train_hier_bayes()
        elif choice == "16":
            cmd_compare_models(trainer)
        elif choice == "17":
            cmd_predict_hier_bayes(database, tracker)
        elif choice == "18":
            cmd_pipeline_migrate(database)
        elif choice == "19":
            cmd_pipeline_status()
        elif choice == "20":
            cmd_pipeline_backfill()
        elif choice == "21":
            cmd_predict_props(database)
        elif choice == "22":
            cmd_market_selector(database, predictor)
        elif choice == "23":
            cmd_multi_league(database)
        elif choice == "24":
            cmd_portfolio_status()
        elif choice == "25":
            cmd_run_dashboard()
        elif choice == "26":
            cmd_drift_check(trainer)
        elif choice == "0":
            print("До свидания!")
            sys.exit(0)
        else:
            print("Неверный выбор")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _find_team(name: str, team_names: set):
    name = name.strip()
    if name in team_names:
        return name
    nl = name.lower()
    for t in team_names:
        if str(t).lower() == nl:
            return t
    return None


def _ask_float(prompt: str):
    raw = input(prompt).strip()
    if not raw:
        return None
    try:
        return float(raw)
    except ValueError:
        return None


def _print_metrics(result: dict):
    if result.get("brier_score") is not None:
        print(f"Brier score:  {result['brier_score']:.4f}  (ниже = лучше, идеал 0)")
    if result.get("log_loss") is not None:
        print(f"Log-loss:     {result['log_loss']:.4f}  (ниже = лучше)")


def _load_matches():
    matches_path = DATA_DIR / "matches.parquet"
    csv_path = DATA_DIR / "E0.csv"
    if matches_path.exists():
        return pd.read_parquet(matches_path)
    if csv_path.exists():
        return pd.read_csv(csv_path, encoding="latin1")
    print("Нет данных. Загрузите CSV или соберите через API (пункты 2–3).\n")
    return None


# ---------------------------------------------------------------------------
# Menu actions
# ---------------------------------------------------------------------------

def cmd_predict_match(database: Database, predictor: ScorePredictor,
                      referee_analyzer: RefereeAnalyzer, tracker=None):
    print("\n--- Прогноз матча ---")
    home_team = input("Домашняя команда: ").strip()
    away_team = input("Гостевая команда: ").strip()

    raw = database.load_dataframe("matches")
    if raw.empty:
        print("Нет данных. Загрузите данные (пункт 2 или 3).\n")
        return

    all_matches = normalize_matches(raw)
    team_names = set(all_matches["home_team"]) | set(all_matches["away_team"])

    h_id = _find_team(home_team, team_names)
    a_id = _find_team(away_team, team_names)
    if h_id is None:
        print(f"Команда '{home_team}' не найдена.\n")
        return
    if a_id is None:
        print(f"Команда '{away_team}' не найдена.\n")
        return

    # Optional inputs
    print("\nКотировки (Enter — пропустить):")
    home_odds = _ask_float(f"  П1 ({home_team}): ")
    draw_odds = _ask_float("  X: ")
    away_odds = _ask_float(f"  П2 ({away_team}): ")

    print("Важность матча [0.9–1.1, Enter — авто]:")
    hi = _ask_float(f"  {home_team}: ")
    ai = _ask_float(f"  {away_team}: ")

    # Optional referee
    ref_factor = 1.0
    ref_name = input("Имя арбитра (Enter — пропустить): ").strip()
    if ref_name:
        ref_stats = referee_analyzer.compute_referee_stats(all_matches, ref_name)
        if ref_stats:
            ref_factor = referee_analyzer.calculate_referee_impact(ref_stats)
            print(f"  Арбитр {ref_name}: avg_goals={ref_stats['avg_goals_per_match']:.2f}"
                  f" → фактор {ref_factor:.3f}")
        else:
            print(f"  Недостаточно данных по арбитру '{ref_name}'")

    # Optional match date (for fatigue calculation)
    match_date_str = input("Дата матча YYYY-MM-DD (Enter — пропустить): ").strip() or None

    prediction = predictor.predict(
        historical_matches=all_matches,
        home_team_id=h_id,
        away_team_id=a_id,
        home_odds=home_odds,
        draw_odds=draw_odds,
        away_odds=away_odds,
        home_importance=hi,
        away_importance=ai,
        referee_factor=ref_factor,
        match_date=match_date_str,
    )

    print(f"\n{format_match_result(prediction, home_team, away_team)}\n")

    # Diagnostic factors
    fh = prediction.get("_fatigue_h", 1.0)
    fa = prediction.get("_fatigue_a", 1.0)
    mh = prediction.get("_momentum_h", 1.0)
    ma = prediction.get("_momentum_a", 1.0)
    if fh < 0.99 or fa < 0.99:
        print(f"  Усталость:  {home_team}={fh:.3f}  {away_team}={fa:.3f}")
    if abs(mh - 1.0) > 0.01 or abs(ma - 1.0) > 0.01:
        print(f"  Моментум:   {home_team}={mh:.3f}  {away_team}={ma:.3f}")

    probs = prediction["prob_matrix"]
    n = min(6, probs.shape[0])
    flat = [(i, j, float(probs[i][j]))
            for i in range(n) for j in range(min(6, probs.shape[1]))]
    flat.sort(key=lambda x: -x[2])
    print("\nТоп-5 счетов:")
    for row in flat[:5]:
        print(f"  {row[0]}:{row[1]} — {row[2]:.1%}")
    print()

    # Save to tracker
    if tracker is not None:
        from src.tracking.tracker import PredictionRecord
        score_pred = f"{prediction['home_goals']}:{prediction['away_goals']}"
        rec = PredictionRecord(
            home_team=home_team,
            away_team=away_team,
            prob_home=prediction["prob_home_win"],
            prob_draw=prediction["prob_draw"],
            prob_away=prediction["prob_away_win"],
            predicted_score=score_pred,
            opening_odds_home=home_odds,
            opening_odds_draw=draw_odds,
            opening_odds_away=away_odds,
            match_date=match_date_str,
            _fatigue_h=fh,
            _fatigue_a=fa,
            _momentum_h=mh,
            _momentum_a=ma,
            _home_lambda=prediction["home_lambda"],
            _away_lambda=prediction["away_lambda"],
        )
        tracker.add(rec)
        print(f"Прогноз сохранён (ID: {rec.id}) для последующего трекинга.\n")


def cmd_collect_data(collector: FootballDataCollector, database: Database):
    print("\n--- Сбор данных ---")
    print("1. API (football-api-sports.io)")
    print("2. CSV (data/E0.csv или data/matches.csv)")
    print("3. TheSportsDB API (бесплатный)")
    source = input("Источник: ").strip()

    if source == "1":
        try:
            league_id = int(input("ID лиги: ").strip())
            season = int(input("Сезон (год): ").strip())
            if league_id <= 0 or season < 1900 or season > 2100:
                raise ValueError("Invalid range")
        except ValueError:
            print("Неверный формат (ID > 0, сезон 1900-2100).\n")
            return
        print("Загрузка...")
        try:
            fixtures = collector.get_fixtures(league_id, season)
        except (ValueError, RuntimeError, KeyError) as e:
            print(f"Ошибка API: {e}\n")
            return
        rows = []
        for f in fixtures:
            teams = f.get("teams", {})
            goals = f.get("goals", {})
            if goals.get("home") is None or goals.get("away") is None:
                continue
            rows.append({
                "home_team_id": teams.get("home", {}).get("id"),
                "away_team_id": teams.get("away", {}).get("id"),
                "home_goals": goals["home"],
                "away_goals": goals["away"],
                "league_id": league_id,
                "season": season,
            })
        if not rows:
            print("Нет завершённых матчей.\n")
            return
        df = pd.DataFrame(rows)
        database.save_dataframe(df, "matches")
        print(f"Сохранено {len(df)} матчей.\n")

    elif source == "2":
        for csv_name in ("E0.csv", "matches.csv"):
            p = DATA_DIR / csv_name
            if p.exists():
                df = pd.read_csv(p, encoding="latin1")
                database.save_dataframe(df, "matches")
                print(f"Загружено {len(df)} матчей из {csv_name}.\n")
                return
        print("CSV не найден в data/.\n")

    elif source == "3":
        from src.data.thesportsdb import fetch_league_data

        print("\nПримеры лиг: epl, laliga, bundesliga, seriea, ligue1, ucl, europa")
        league = input("Название лиги: ").strip()
        season = input("Сезон (например, 2023-2024): ").strip()

        if not league or not season:
            print("Неверный формат.\n")
            return

        print(f"Загрузка {league} сезон {season} из TheSportsDB...")
        df = fetch_league_data(league, season)

        if df.empty:
            print("Данные не получены. Проверьте название лиги и сезон.\n")
            return

        database.save_dataframe(df, "matches")
        print(f"Сохранено {len(df)} матчей из TheSportsDB.\n")

    else:
        print("Неверный выбор.\n")


def cmd_load_understat_xg(database: Database):
    print("\n--- Загрузка xG из Understat ---")
    print("Доступные лиги:", ", ".join(LEAGUE_MAP.keys()))
    league = input("Лига: ").strip()
    try:
        season = int(input("Сезон (год начала, например 2023): ").strip())
    except ValueError:
        print("Неверный формат.\n")
        return

    print(f"Загрузка {league} {season} из Understat...")
    df = fetch_league_xg(league, season)
    if df.empty:
        print("Данные не получены (проверьте название лиги и год).\n")
        return

    # Merge with existing matches or save standalone
    existing = database.load_dataframe("matches")
    if not existing.empty:
        norm = normalize_matches(existing)
        # Try to match on home_team + away_team + date
        if "date" in df.columns and "date" in norm.columns:
            df = df.copy()
            df["date"] = pd.to_datetime(df["date"], errors="coerce")
            merged = norm.merge(
                df[["home_team", "away_team", "date", "xg_home", "xg_away"]],
                on=["home_team", "away_team", "date"],
                how="left",
            )
        else:
            merged = norm.merge(
                df[["home_team", "away_team", "xg_home", "xg_away"]],
                on=["home_team", "away_team"],
                how="left",
            )
        database.save_dataframe(merged, "matches")
        filled = merged["xg_home"].notna().sum()
        print(f"xG добавлен для {filled}/{len(merged)} матчей.\n")
    else:
        df["home_shots"] = 0
        df["away_shots"] = 0
        database.save_dataframe(df, "matches")
        print(f"Сохранено {len(df)} матчей с xG.\n")


def cmd_train_model(trainer: ModelTrainer):
    print("\n--- Обучение модели ---")
    league_input = input("ID лиги (Enter — все): ").strip()
    season_input = input("Сезон (Enter — все): ").strip()
    league_id = int(league_input) if league_input else None
    season = int(season_input) if season_input else None
    result = trainer.train_on_historical_data(league_id=league_id, season=season)
    print(f"Статус: {result['status']}")
    if result["status"] == "trained":
        print(f"Точность счёта:  {result['accuracy']:.2%}")
        print(f"Прогнозов всего: {result['total_predictions']}")
        print(f"Верных:          {result['correct_predictions']}")
        _print_metrics(result)
    print()


def cmd_run_backtest(trainer: ModelTrainer):
    print("\n--- Backtest ---")
    matches = _load_matches()
    if matches is None:
        return
    result = trainer.backtest(matches)
    print(f"Точность счёта:    {result['exact_match_accuracy']:.2%}")
    print(f"Точность результата: {result['result_accuracy']:.2%}")
    print(f"Матчей:            {result['total_matches']}")
    _print_metrics(result)
    print()


def cmd_run_holdout(trainer: ModelTrainer):
    print("\n--- Holdout оценка ---")
    matches = _load_matches()
    if matches is None:
        return
    try:
        ratio_str = input("Доля обучения [0.8]: ").strip()
        ratio = float(ratio_str) if ratio_str else 0.8
    except ValueError:
        ratio = 0.8
    result = trainer.evaluate_holdout(matches, train_ratio=ratio)
    if "error" in result:
        print(f"Ошибка: {result['error']}\n")
        return
    print(f"Обучение: {result['n_train']} матчей  |  Тест: {result['n_test']} матчей")
    print(f"Точность результата: {result['result_accuracy']:.2%}")
    _print_metrics(result)
    print()


def cmd_run_optimize(trainer: ModelTrainer, predictor: ScorePredictor):
    print("\n--- Оптимизация (Optuna) ---")
    matches = _load_matches()
    if matches is None:
        return
    try:
        n_trials = int(input("Испытаний (Enter = 50): ").strip() or "50")
    except ValueError:
        n_trials = 50
    matches = normalize_matches(matches)
    print(f"Запуск ({n_trials} испытаний)...")
    best = optimize_hyperparameters(matches, n_trials=n_trials)
    if not best:
        print("Не удалось (установите: pip install optuna).\n")
        return
    print("\nЛучшие параметры:")
    for k, v in best.items():
        print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")
    if input("\nПрименить? (y/N): ").strip().lower() == "y":
        predictor.prior_strength = best.get("prior_strength", predictor.prior_strength)
        predictor.dc_rho = best.get("dc_rho", predictor.dc_rho)
        predictor.decay_rate = best.get("decay_rate", predictor.decay_rate)
        predictor.use_zip = best.get("use_zip", predictor.use_zip)
        predictor.weight_elo = best.get("weight_elo", predictor.weight_elo)
        predictor.weight_form = best.get("weight_form", predictor.weight_form)
        predictor.weight_momentum = best.get("weight_momentum", predictor.weight_momentum)
        predictor.weight_h2h = best.get("weight_h2h", predictor.weight_h2h)
        print("Параметры применены и сохранены.\n")


def cmd_run_calibrate(trainer: ModelTrainer, predictor: ScorePredictor):
    print("\n--- Калибровка ---")
    matches = _load_matches()
    if matches is None:
        return
    print("Обучение logistic regression калибровки...")
    cal = trainer.train_calibrator(matches)
    if cal._fitted:
        predictor.set_calibrator(cal)
        print("Калибровка обучена и сохранена.\n")
    else:
        print("Недостаточно данных (нужно ≥30 матчей).\n")


def cmd_run_train_ensemble(trainer: ModelTrainer, predictor: ScorePredictor):
    print("\n--- XGBoost/LightGBM ансамбль ---")
    matches = _load_matches()
    if matches is None:
        return
    print("Обучение ансамбля...")
    ens = trainer.train_ensemble(matches)
    if ens._fitted:
        predictor.set_ensemble(ens)
        print("Ансамбль обучен и сохранён.\n")
    else:
        print("Не удалось (установите: pip install xgboost lightgbm).\n")


def cmd_run_ablation_study():
    print("\n--- Ablation Study ---")
    matches = _load_matches()
    if matches is None:
        return
    try:
        window = int(input("Начальное окно матчей (Enter = 10): ").strip() or "10")
    except ValueError:
        window = 10
    print(f"Запуск ablation study (window={window})…\n")
    result = run_ablation(matches, window=window)
    print(f"{'Фактор':<14} {'Baseline':>10} {'Ablated':>10} {'Δ Brier':>10} {'%':>7}  Вывод")
    print("-" * 60)
    for _, row in result.iterrows():
        verdict_ru = {"helps": "✓ помогает", "noise": "✗ шум", "neutral": "~ нейтрально"}.get(
            row["verdict"], row["verdict"])
        print(f"{row['factor']:<14} {row['baseline_brier']:>10.4f} {row['ablated_brier']:>10.4f} "
              f"{row['delta']:>+10.4f} {row['pct_change']:>+6.1f}%  {verdict_ru}")
    print()


def cmd_optimize_parlays(database: Database, predictor: ScorePredictor):
    print("\n--- Оптимизация экспрессов ---")
    matches = _load_matches()
    if matches is None:
        return

    matches = normalize_matches(matches)

    # Get unique teams
    all_teams = sorted(set(matches["home_team"]) | set(matches["away_team"]))

    print(f"\nДоступно команд: {len(all_teams)}")
    print("Введите команды для тура (по одной на строку, пустая строка для завершения):")
    print("Формат: Домашняя команда, Гостевая команда, П1, X, П2, ТБ2.5, ТМ2.5, ТБ1.5, ТМ1.5")
    print("Пример: Arsenal, Chelsea, 1.85, 3.50, 4.20, 1.95, 1.90, 1.25, 4.00\n")

    round_matches = []
    while True:
        line = input(f"Матч {len(round_matches) + 1} (или Enter для завершения): ").strip()
        if not line:
            break

        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 2:
            print("Ошибка: нужно минимум 2 команды")
            continue

        home_team = parts[0]
        away_team = parts[1]

        # Parse odds (optional)
        odds_home = float(parts[2]) if len(parts) > 2 and parts[2] else None
        odds_draw = float(parts[3]) if len(parts) > 3 and parts[3] else None
        odds_away = float(parts[4]) if len(parts) > 4 and parts[4] else None
        odds_over_2_5 = float(parts[5]) if len(parts) > 5 and parts[5] else None
        odds_under_2_5 = float(parts[6]) if len(parts) > 6 and parts[6] else None
        odds_over_1_5 = float(parts[7]) if len(parts) > 7 and parts[7] else None
        odds_under_1_5 = float(parts[8]) if len(parts) > 8 and parts[8] else None

        round_matches.append({
            'home_team': home_team,
            'away_team': away_team,
            'odds_home': odds_home,
            'odds_draw': odds_draw,
            'odds_away': odds_away,
            'odds_over_2_5': odds_over_2_5,
            'odds_under_2_5': odds_under_2_5,
            'odds_over_1_5': odds_over_1_5,
            'odds_under_1_5': odds_under_1_5,
        })

    if not round_matches:
        print("Не введено ни одного матча.\n")
        return

    print(f"\nПолучение прогнозов для {len(round_matches)} матчей...")
    predictions = []

    for match in round_matches:
        try:
            pred = predictor.predict(
                historical_matches=matches,
                home_team_id=match['home_team'],
                away_team_id=match['away_team'],
                home_odds=match['odds_home'],
                draw_odds=match['odds_draw'],
                away_odds=match['odds_away'],
            )

            # Calculate totals probabilities
            totals = calculate_totals_probabilities(pred['prob_matrix'])

            predictions.append({
                'match_id': f"{match['home_team']}_vs_{match['away_team']}",
                'home_team': match['home_team'],
                'away_team': match['away_team'],
                'prob_home_win': pred['prob_home_win'],
                'prob_draw': pred['prob_draw'],
                'prob_away_win': pred['prob_away_win'],
                'prob_over_2_5': totals['prob_over_2_5'],
                'prob_under_2_5': totals['prob_under_2_5'],
                'prob_over_1_5': totals['prob_over_1_5'],
                'prob_under_1_5': totals['prob_under_1_5'],
                'odds_home': match['odds_home'],
                'odds_draw': match['odds_draw'],
                'odds_away': match['odds_away'],
                'odds_over_2_5': match['odds_over_2_5'],
                'odds_under_2_5': match['odds_under_2_5'],
                'odds_over_1_5': match['odds_over_1_5'],
                'odds_under_1_5': match['odds_under_1_5'],
            })
            print(f"  ✓ {match['home_team']} vs {match['away_team']}")
        except (ValueError, TypeError, KeyError) as e:
            print(f"  ✗ Ошибка для {match['home_team']} vs {match['away_team']}: {e}")

    if not predictions:
        print("Не удалось получить прогнозы.\n")
        return

    # Optimize parlays
    print("\nОптимизация экспрессов...")
    optimizer = ParlayOptimizer(
        min_value=0.05,
        min_prob=0.10,
        min_leg_prob=0.40,
        max_legs=5
    )

    results = optimizer.optimize_round(
        predictions,
        min_legs=3,
        max_legs=5,
        top_n=5
    )

    print("\n" + optimizer.format_results(results))


def cmd_resolve_match(tracker):
    """Зафиксировать результат матча после его окончания."""
    print("\n--- Фиксация результата матча ---")
    rec_id = input("ID прогноза: ").strip()
    try:
        hg = int(input("Голы домашней команды: ").strip())
        ag = int(input("Голы гостевой команды: ").strip())
    except ValueError:
        print("Неверный формат.\n")
        return

    tracker.resolve_match(rec_id, hg, ag)
    rec = next((r for r in tracker.get_records() if r.id == rec_id), None)
    if rec and rec.profit_loss is not None:
        print(f"Результат: {rec.home_team} {hg}-{ag} {rec.away_team}")
        print(f"P&L: {rec.profit_loss:+.2f} units\n")
    else:
        print("Результат зафиксирован.\n")


def cmd_update_closing_odds(tracker):
    """Обновить closing line для расчёта CLV."""
    print("\n--- Обновление closing line ---")
    rec_id = input("ID прогноза: ").strip()
    try:
        home = _ask_float("Closing П1: ")
        draw = _ask_float("Closing X: ")
        away = _ask_float("Closing П2: ")
    except ValueError:
        print("Неверный формат.\n")
        return

    tracker.update_closing_odds(rec_id, home, draw, away)
    rec = next((r for r in tracker.get_records() if r.id == rec_id), None)
    if rec:
        clv = rec.clv_home if rec.actual_result == "H" else rec.clv_draw if rec.actual_result == "D" else rec.clv_away
        if clv is not None:
            print(f"CLV: {clv:+.2%} ({'value' if clv > 0 else 'no value'})\n")
        else:
            print("Closing line обновлён.\n")
    else:
        print("Запись не найдена.\n")


def cmd_show_stats(tracker):
    """Показать статистику всех прогнозов."""
    print("\n" + tracker.format_summary())

    all_records = tracker.get_records()
    if not all_records:
        return

    # Recent predictions (last 10, most recent first)
    # ID format 'Team1_Team2_YYYYMMDDHHMMSS' can be 40+ chars, so we
    # use wider columns and truncate to prevent misalignment.
    recent = list(reversed(all_records))[:10]
    print("\nПоследние 10 прогнозов:")
    print(f"{'ID':<42} {'Матч':<40} {'Счёт':>5} {'П1':>6} {'X':>6} {'П2':>6} {'Рез':>4} {'P&L':>7}")
    print("-" * 116)
    for r in recent:
        rec_id = r.id
        if len(rec_id) > 42:
            rec_id = rec_id[:39] + "..."
        match = f"{r.home_team} vs {r.away_team}"
        if len(match) > 40:
            match = match[:37] + "..."
        score = r.predicted_score or "-"
        result = r.actual_result or "-"
        pnl = f"{r.profit_loss:+.2f}" if r.profit_loss is not None else "-"
        print(f"{rec_id:<42} {match:<40} {score:>5} {r.prob_home:>5.1%} {r.prob_draw:>5.1%} {r.prob_away:>5.1%} {result:>4} {pnl:>7}")
    print()


# ---------------------------------------------------------------------------
# Hier-Bayes (Dixon-Coles MLE) commands
# ---------------------------------------------------------------------------


def cmd_train_hier_bayes():
    """Обучить Hier-Bayes модель (Dixon-Coles MLE)."""
    from config.settings import HIER_DECAY_RATE, HIER_SHRINKAGE, HIER_TARGET
    from src.model.xg_predictor import HierBayesPredictor

    print("\n--- Обучение Hier-Bayes (Dixon-Coles MLE) ---")
    matches = _load_matches()
    if matches is None:
        return

    matches = normalize_matches(matches)

    target = HIER_TARGET
    if "xg_home" in matches.columns:
        xg_choice = input("Использовать xG как target? (y/N): ").strip().lower()
        if xg_choice == "y":
            target = "xg"

    print(f"Обучение (target={target}, shrinkage={HIER_SHRINKAGE})...")
    pred = HierBayesPredictor(shrinkage=HIER_SHRINKAGE, decay_rate=HIER_DECAY_RATE, target=target)
    pred.fit(matches, target=target)

    m = pred.model
    print(f"\nμ (baseline) = {m.mu:.4f}  → exp(μ) = {np.exp(m.mu):.3f}")
    print(f"γ (home adv) = {m.gamma:.4f}  → ratio = {np.exp(m.gamma):.3f}")
    print(f"ρ (DC corr)  = {m.rho:.4f}")
    print(f"Команд: {len(m.team_index)}")

    pred.save()
    print("Модель сохранена.\n")


def cmd_compare_models(trainer: ModelTrainer):
    """Сравнить старую и новую модели на одном backtest."""
    print("\n--- Сравнение моделей ---")
    matches = _load_matches()
    if matches is None:
        return

    try:
        window = int(input("Начальное окно (Enter = 20): ").strip() or "20")
    except ValueError:
        window = 20

    target = "goals"
    if "xg_home" in matches.columns:
        xg_choice = input("Hier-Bayes на xG? (y/N): ").strip().lower()
        if xg_choice == "y":
            target = "xg"

    print(f"\nЗапуск сравнения (window={window}, target={target})...")
    result = trainer.compare_models(matches, window=window, target=target)

    old = result["heuristic"]
    new = result["hier_bayes"]

    print(f"\n{'Метрика':<22} {'Эвристика':>12} {'Hier-Bayes':>12} {'Δ':>10}")
    print("-" * 58)

    def row(label, old_val, new_val, fmt=".4f", higher_better=False):
        if old_val is None or new_val is None:
            print(f"  {label:<20} {'N/A':>12} {'N/A':>12} {'':>10}")
            return
        delta = new_val - old_val
        sign = "↑" if (delta > 0) == higher_better else "↓"
        if abs(delta) < 1e-6:
            sign = "="
        print(f"  {label:<20} {old_val:>12{fmt}} {new_val:>12{fmt}} {delta:>+9{fmt}} {sign}")

    row("Brier score", old.get("brier_score"), new.get("brier_score"), ".4f", higher_better=False)
    row("Log-loss", old.get("log_loss"), new.get("log_loss"), ".4f", higher_better=False)
    row("Result accuracy", old.get("result_accuracy"), new.get("result_accuracy"), ".2%", higher_better=True)
    row("Exact accuracy", old.get("exact_match_accuracy"), new.get("exact_match_accuracy"), ".2%", higher_better=True)

    print(f"\n  Победитель: {result['winner']}")
    if result.get("brier_delta") is not None:
        print(f"  Brier delta: {result['brier_delta']:+.4f} ({'MLE лучше' if result['brier_delta'] > 0 else 'эвристика лучше'})")
    print()


def cmd_predict_hier_bayes(database: Database, tracker=None):
    """Прогноз матча с использованием Hier-Bayes модели."""
    from config.settings import HIER_N_SAMPLES
    from src.model.xg_predictor import HierBayesPredictor
    from src.model.staking import bayesian_kelly, kelly_point

    print("\n--- Прогноз Hier-Bayes ---")
    pred = HierBayesPredictor()
    if not pred.load():
        print("Модель не обучена. Сначала запустите пункт 15.\n")
        return

    home_team = input("Домашняя команда: ").strip()
    away_team = input("Гостевая команда: ").strip()

    raw = database.load_dataframe("matches")
    if raw.empty:
        print("Нет данных в базе.\n")
        return

    all_matches = normalize_matches(raw)
    team_names = set(all_matches["home_team"]) | set(all_matches["away_team"])

    h_id = _find_team(home_team, team_names)
    a_id = _find_team(away_team, team_names)
    if h_id is None:
        print(f"Команда '{home_team}' не найдена.\n")
        return
    if a_id is None:
        print(f"Команда '{away_team}' не найдена.\n")
        return

    print("\nКотировки (Enter — пропустить):")
    home_odds = _ask_float(f"  П1 ({home_team}): ")
    draw_odds = _ask_float("  X: ")
    away_odds = _ask_float(f"  П2 ({away_team}): ")

    prediction = pred.predict(
        home_team_id=h_id,
        away_team_id=a_id,
        home_odds=home_odds,
        draw_odds=draw_odds,
        away_odds=away_odds,
        n_samples=HIER_N_SAMPLES,
        uncertainty=True,
    )

    print(f"\n{format_match_result(prediction, home_team, away_team)}")

    print(f"\n  λ_home = {prediction['home_lambda']:.3f}")
    print(f"  λ_away = {prediction['away_lambda']:.3f}")

    if "prob_home_win_p05" in prediction:
        print("\n  90% credible intervals:")
        print(f"    П1: [{prediction['prob_home_win_p05']:.1%} — {prediction['prob_home_win_p95']:.1%}]")
        print(f"    X:  [{prediction['prob_draw_p05']:.1%} — {prediction['prob_draw_p95']:.1%}]")
        print(f"    П2: [{prediction['prob_away_win_p05']:.1%} — {prediction['prob_away_win_p95']:.1%}]")
        print(f"  Confidence: {prediction.get('edge_confidence', 0):.1%}")

    if prediction.get("edge") is not None:
        print(f"\n  Edge (П1): {prediction['edge']:+.1%}")

    if home_odds and home_odds > 0 and prediction.get("lambda_home_samples") is not None:
        from src.model.xg_predictor import _compute_prob_samples_vectorized
        lh_s = prediction["lambda_home_samples"]
        la_s = prediction["lambda_away_samples"]
        prob_samples_all = _compute_prob_samples_vectorized(lh_s, la_s, 10, prediction.get("rho", 0))
        home_prob_samples = prob_samples_all[:, 0]
        bk = bayesian_kelly(home_odds, home_prob_samples)
        k_point = kelly_point(home_odds, prediction["prob_home_win"])
        print(f"\n  Kelly (point):   {k_point:.2%}")
        print(f"  Kelly (Bayesian): {bk:.2%}")

    probs = prediction["prob_matrix"]
    n = min(6, probs.shape[0])
    flat = [(i, j, float(probs[i][j]))
            for i in range(n) for j in range(min(6, probs.shape[1]))]
    flat.sort(key=lambda x: -x[2])
    print("\nТоп-5 счетов:")
    for row in flat[:5]:
        print(f"  {row[0]}:{row[1]} — {row[2]:.1%}")
    print()


# ---------------------------------------------------------------------------
# Pipeline (DuckDB) commands
# ---------------------------------------------------------------------------


def cmd_pipeline_migrate(database: Database):
    """Миграция данных из Parquet в DuckDB."""
    from config.settings import DATA_DIR
    from src.pipeline.ingest import migrate_parquet_to_duckdb

    print("\n--- Миграция в DuckDB ---")
    parquet_path = DATA_DIR / "matches.parquet"
    if not parquet_path.exists():
        print("matches.parquet не найден.\n")
        return

    result = migrate_parquet_to_duckdb(str(parquet_path))
    print(f"Мигрировано {result.rows_written} матчей в DuckDB.")
    if result.issues:
        for issue in result.issues:
            prefix = {"critical": "✗", "warning": "⚠", "info": "✓"}.get(issue.severity, "?")
            print(f"  {prefix} {issue.message}")
    print()


def cmd_pipeline_status():
    """Статус DuckDB базы."""
    from src.pipeline.scheduler import cmd_status

    print()
    cmd_status()
    print()


def cmd_pipeline_backfill():
    """Backfill данных из FBref."""
    from src.data.fbref import LEAGUE_CODES
    from src.pipeline.scheduler import cmd_backfill

    print("\n--- Backfill из FBref ---")
    print("Доступные лиги:", ", ".join(LEAGUE_CODES.keys()))
    league = input("Лига: ").strip()
    if league not in LEAGUE_CODES:
        print(f"Неизвестная лига: {league}\n")
        return

    try:
        start = int(input("Начальный сезон (год): ").strip())
        end = int(input("Конечный сезон (год): ").strip())
    except ValueError:
        print("Неверный формат.\n")
        return

    print(f"Backfill {league} {start}-{end} из FBref...")
    cmd_backfill(league, start, end)
    print("Backfill завершён.\n")


# ---------------------------------------------------------------------------
# Phase 3: Props, Market Selector, Multi-League
# ---------------------------------------------------------------------------


def cmd_predict_props(database: Database):
    """Прогноз prop-рынков (карточки, угловые, удары)."""
    from src.model.props.cards import CardsModel
    from src.model.props.corners import CornersModel
    from src.model.props.player_shots import PlayerShotsModel

    print("\n--- Props прогноз ---")
    raw = database.load_dataframe("matches")
    if raw.empty:
        print("Нет данных.\n")
        return

    all_matches = normalize_matches(raw)
    team_names = sorted(set(all_matches["home_team"]) | set(all_matches["away_team"]))
    print(f"Доступно команд: {len(team_names)}")

    home_team = input("Домашняя команда: ").strip()
    away_team = input("Гостевая команда: ").strip()
    h_id = _find_team(home_team, team_names)
    a_id = _find_team(away_team, team_names)
    if h_id is None or a_id is None:
        print("Команда не найдена.\n")
        return

    print("\nРынок: 1=Карточки  2=Угловые  3=Удары игрока")
    market_choice = input("Выбор: ").strip()

    if market_choice == "1":
        line = _ask_float("Линия тотала карточек (Enter — пропустить): ")
        ref_name = input("Арбитр (Enter — пропустить): ").strip() or None
        model = CardsModel()
        model.fit(all_matches)
        pred = model.predict(h_id, a_id, line=line, referee=ref_name)
        print(f"\n  Карточки: ожидаемый тотал = {pred.expected_value:.1f}")
        if pred.prob_over is not None:
            print(f"  Over {pred.line}: {pred.prob_over:.1%}  |  Under: {pred.prob_under:.1%}")

    elif market_choice == "2":
        line = _ask_float("Линия тотала угловых (Enter — пропустить): ")
        model = CornersModel()
        model.fit(all_matches)
        pred = model.predict(h_id, a_id, line=line)
        print(f"\n  Угловые: ожидаемый тотал = {pred.expected_value:.1f}")
        if pred.prob_over is not None:
            print(f"  Over {pred.line}: {pred.prob_over:.1%}  |  Under: {pred.prob_under:.1%}")

    elif market_choice == "3":
        player = input("Игрок (Enter — на уровне команды): ").strip() or None
        line = _ask_float("Линия ударов в створ (Enter — пропустить): ")
        model = PlayerShotsModel()
        model.fit(all_matches)
        pred = model.predict(h_id, a_id, line=line, player=player)
        if player:
            print(f"\n  {player}: ожидаемые удары = {pred.expected_value:.1f}")
        else:
            print(f"\n  {home_team}: ожидаемые удары = {pred.expected_value:.1f}")
        if pred.prob_over is not None:
            print(f"  Over {pred.line}: {pred.prob_over:.1%}  |  Under: {pred.prob_under:.1%}")
    else:
        print("Неверный выбор.\n")
        return
    print()


def cmd_market_selector(database: Database, predictor=None):
    """Поиск value-ставок по всем рынкам.

    Uses HierBayesPredictor (MLE) if available, falls back to the passed
    ScorePredictor (heuristic) if not.
    """
    from config.settings import HIER_N_SAMPLES
    from src.model.market_selector import MarketSelector
    from src.model.parlay_optimizer import calculate_totals_probabilities

    print("\n--- Market Selector ---")

    # Prefer HierBayesPredictor if a saved model exists
    from src.model.xg_predictor import HierBayesPredictor
    hier_pred = HierBayesPredictor()
    use_hier = hier_pred.load()
    active_pred = hier_pred if use_hier else predictor
    if use_hier:
        print("  Используется Hier-Bayes (MLE) модель")
    else:
        print("  Hier-Bayes не обучена — используется эвристическая модель")

    raw = database.load_dataframe("matches")
    if raw.empty:
        print("Нет данных.\n")
        return

    all_matches = normalize_matches(raw)
    team_names = set(all_matches["home_team"]) | set(all_matches["away_team"])

    print("Введите матчи тура (по одной на строку, пустая — завершение):")
    print("Формат: Домашняя, Гостевая, П1, X, П2, ТБ2.5, ТМ2.5")
    print("Пример: Arsenal, Chelsea, 1.85, 3.50, 4.20, 1.95, 1.90\n")

    round_matches = []
    while True:
        line_input = input(f"Матч {len(round_matches) + 1}: ").strip()
        if not line_input:
            break
        parts = [p.strip() for p in line_input.split(",")]
        if len(parts) < 2:
            print("Нужно минимум 2 команды")
            continue

        home = parts[0]
        away = parts[1]
        h_id = _find_team(home, team_names)
        a_id = _find_team(away, team_names)
        if h_id is None or a_id is None:
            print("  Команда не найдена — пропуск")
            continue

        odds_h = float(parts[2]) if len(parts) > 2 and parts[2] else None
        odds_d = float(parts[3]) if len(parts) > 3 and parts[3] else None
        odds_a = float(parts[4]) if len(parts) > 4 and parts[4] else None
        odds_o25 = float(parts[5]) if len(parts) > 5 and parts[5] else None
        odds_u25 = float(parts[6]) if len(parts) > 6 and parts[6] else None

        round_matches.append({
            "home_team": home, "away_team": away,
            "h_id": h_id, "a_id": a_id,
            "odds_home": odds_h, "odds_draw": odds_d, "odds_away": odds_a,
            "odds_over_2_5": odds_o25, "odds_under_2_5": odds_u25,
            "league": "unknown",
        })

    if not round_matches:
        print("Не введено матчей.\n")
        return

    print(f"\nПрогноз для {len(round_matches)} матчей...")
    predictions = []
    odds_list = []
    for m in round_matches:
        try:
            if use_hier:
                pred = active_pred.predict(
                    home_team_id=m["h_id"],
                    away_team_id=m["a_id"],
                    home_odds=m["odds_home"],
                    draw_odds=m["odds_draw"],
                    away_odds=m["odds_away"],
                    n_samples=HIER_N_SAMPLES,
                    uncertainty=True,
                )
            else:
                pred = active_pred.predict(
                    historical_matches=all_matches,
                    home_team_id=m["h_id"],
                    away_team_id=m["a_id"],
                    home_odds=m["odds_home"],
                    draw_odds=m["odds_draw"],
                    away_odds=m["odds_away"],
                )
            totals = calculate_totals_probabilities(pred["prob_matrix"])
            pred.update(totals)
            predictions.append(pred)
            odds_list.append(m)
        except Exception as e:
            print(f"  ✗ {m['home_team']} vs {m['away_team']}: {e}")

    selector = MarketSelector(min_edge=0.01, max_kelly=0.25)
    signals_1x2 = selector.scan_1x2(predictions, odds_list)
    signals_totals = selector.scan_totals(predictions, odds_list)
    all_signals = signals_1x2 + signals_totals

    print("\n" + selector.format_signals(all_signals))


def cmd_multi_league(database: Database):
    """Multi-league модель: обучение и прогноз."""
    from src.model.hier_bayes import MultiLeagueDixonColes

    print("\n--- Multi-League Dixon-Coles ---")
    raw = database.load_dataframe("matches")
    if raw.empty:
        print("Нет данных.\n")
        return

    all_matches = normalize_matches(raw)
    if "league" not in all_matches.columns:
        print("Нет колонки 'league' в данных.\n")
        return

    leagues = all_matches["league"].unique()
    print(f"Лиг в данных: {len(leagues)}")
    for lg in leagues:
        n = (all_matches["league"] == lg).sum()
        print(f"  {lg}: {n} матчей")

    print("\n1. Обучить модель")
    print("2. Прогноз")
    choice = input("Выбор: ").strip()

    if choice == "1":
        print("Обучение MultiLeagueDixonColes...")
        model = MultiLeagueDixonColes(team_shrinkage=0.1, league_shrinkage=0.05)
        model.fit(all_matches)
        print(f"\nμ = {model.mu:.4f}  γ = {model.gamma:.4f}  ρ = {model.rho:.4f}")
        print(f"Лиг: {model.n_leagues}  Команд: {len(model.team_index)}")
        for lg, idx in model.league_index.items():
            print(f"  {lg}: α_league={model.league_alpha[idx]:.3f} β_league={model.league_beta[idx]:.3f}")
        model.save(DATA_DIR / "multi_league.npz")
        print("Модель сохранена.\n")

    elif choice == "2":
        model = MultiLeagueDixonColes()
        path = DATA_DIR / "multi_league.npz"
        if not model.load(path):
            print("Модель не обучена. Сначала пункт 1.\n")
            return

        home = input("Домашняя команда: ").strip()
        away = input("Гостевая команда: ").strip()
        team_names = set(all_matches["home_team"]) | set(all_matches["away_team"])
        h_id = _find_team(home, team_names)
        a_id = _find_team(away, team_names)
        if h_id is None or a_id is None:
            print("Команда не найдена.\n")
            return

        lh, la = model.predict_params(h_id, a_id)
        print(f"\n  {home}: λ = {lh:.3f}")
        print(f"  {away}: λ = {la:.3f}")
        print(f"  Ожидаемый счёт: {lh:.1f} - {la:.1f}\n")


# ---------------------------------------------------------------------------
# Phase 4: Portfolio, Dashboard, Drift
# ---------------------------------------------------------------------------


def _get_portfolio():
    """Get or create a singleton portfolio instance."""
    if not hasattr(_get_portfolio, "_instance"):
        _get_portfolio._instance = None
    if _get_portfolio._instance is None:
        from src.betting.portfolio import Portfolio, PortfolioConfig
        _get_portfolio._instance = Portfolio(
            initial_bankroll=1000.0,
            config=PortfolioConfig(),
        )
    return _get_portfolio._instance


def cmd_portfolio_status():
    """Показать статус портфеля."""
    print("\n--- Portfolio ---")
    portfolio = _get_portfolio()
    print(portfolio.format_summary())
    print()


def cmd_run_dashboard():
    """Запустить Flask dashboard."""
    from src.monitoring.dashboard import run_dashboard

    print("\n--- Dashboard ---")
    portfolio = _get_portfolio()
    try:
        run_dashboard(portfolio=portfolio, port=5555)
    except KeyboardInterrupt:
        print("\nDashboard остановлен.\n")


def cmd_drift_check(trainer: ModelTrainer):
    """Проверка качества модели (drift detection).

    Uses trainer.backtest (heuristic) or trainer.backtest_hier_bayes (MLE)
    to generate predictions, then runs drift detection on the results.
    """
    from src.monitoring.drift import detect_drift, detect_calibration_drift

    print("\n--- Drift Detection ---")
    matches = _load_matches()
    if matches is None:
        return

    from src.utils.helpers import normalize_matches
    matches = normalize_matches(matches)

    if len(matches) < 50:
        print(f"Недостаточно данных: {len(matches)} матчей (нужно ≥50).\n")
        return

    from src.model.xg_predictor import HierBayesPredictor
    hier_pred = HierBayesPredictor()
    use_hier = hier_pred.load()

    window = min(20, len(matches) // 3)

    if use_hier:
        print(f"Запуск Hier-Bayes backtest на {len(matches)} матчах (window={window})...")
        result = trainer.backtest_hier_bayes(matches, window=window)
        brier = result.get("brier_score")
        n = result.get("total_matches", 0)
        if n == 0:
            print("Недостаточно матчей для backtest.\n")
            return
        print(f"  Brier: {brier:.4f}  Матчей: {n}")

        # Re-run to collect per-match predictions for drift analysis
        from src.model.trainer import _outcome_label
        predictions = []
        actuals = []
        for i in range(window, len(matches)):
            historical = matches.iloc[:i]
            current = matches.iloc[i]
            try:
                hier_pred.fit(historical)
                pred = hier_pred.predict(
                    home_team_id=current["home_team"],
                    away_team_id=current["away_team"],
                    n_samples=0,
                    uncertainty=False,
                )
            except (ValueError, RuntimeError):
                continue
            hg, ag = int(current["home_goals"]), int(current["away_goals"])
            predictions.append(pred)
            actuals.append(_outcome_label(hg, ag))
    else:
        print(f"Запуск эвристического backtest на {len(matches)} матчах (window={window})...")
        result = trainer.backtest(matches, window=window)
        brier = result.get("brier_score")
        n = result.get("total_matches", 0)
        if n == 0:
            print("Недостаточно матчей для backtest.\n")
            return
        print(f"  Brier: {brier:.4f}  Матчей: {n}")

        from src.model.predictor import ScorePredictor, build_elo_ratings
        from src.model.trainer import _outcome_label

        elo = build_elo_ratings(matches)
        predictor = ScorePredictor()
        predictions = []
        actuals = []
        for i in range(window, len(matches)):
            historical = matches.iloc[:i]
            current = matches.iloc[i]
            pred = predictor.predict(
                historical_matches=historical,
                home_team_id=current["home_team"],
                away_team_id=current["away_team"],
                elo_ratings=elo,
                match_idx=i,
            )
            hg, ag = int(current["home_goals"]), int(current["away_goals"])
            predictions.append(pred)
            actuals.append(_outcome_label(hg, ag))

    print(f"Собрано {len(predictions)} прогнозов.")

    baseline = 0.45  # 3-class Brier baseline for calibrated model
    threshold = 0.05

    print(f"\nBrier drift (baseline={baseline:.2f}, threshold={threshold:.2f}):")
    alerts = detect_drift(predictions, actuals, baseline_brier=baseline, threshold=threshold, window=50)
    for a in alerts:
        icon = {"critical": "✗", "warning": "⚠", "info": "✓"}.get(a.severity, "?")
        print(f"  {icon} {a.message}")

    print("\nCalibration check:")
    cal_alerts = detect_calibration_drift(predictions, actuals, n_bins=5)
    if not cal_alerts:
        print("  ✓ Calibration OK (max bin error < 10%)")
    for a in cal_alerts:
        icon = {"critical": "✗", "warning": "⚠", "info": "✓"}.get(a.severity, "?")
        print(f"  {icon} {a.message}")
    print()
