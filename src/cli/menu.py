"""CLI menu and user interaction handlers."""

import logging
import sys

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

    df = tracker.to_dataframe()
    if df.empty:
        return

    # Recent predictions
    print("\nПоследние 10 прогнозов:")
