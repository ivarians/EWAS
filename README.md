# EWAS — Football Score Predictor

Система прогнозирования результатов футбольных матчей на основе статистических моделей.

## Возможности

- **Bayesian Poisson/Negative Binomial** модель с Dixon-Coles correction
- **Hierarchical/Dixon-Coles MLE** модель с регуляризацией и оценкой неопределённости
- **ELO-рейтинг** с адаптивным K-factor и раздельными home/away рейтингами
- **Анализ формы и моментума** команд
- **Учёт усталости** по расписанию матчей
- **Калибровка вероятностей** (Logistic Regression)
- **Ансамбль моделей** (XGBoost + LightGBM + MLP)
- **Оптимизация гиперпараметров** через Optuna
- **Ablation study** для оценки вклада каждого фактора
- **Оптимизация экспрессов** (parlay bets) с Kelly criterion
- **Prop-модели** — карточки, угловые, удары игроков
- **Betting-портфель** с управлением рисками, drawdown-circuit breaker и settlement
- **Мониторинг и дрифт** — отслеживание качества модели и алерты
- **DuckDB-хранилище** для матчей, коэффициентов и прогнозов
- **Загрузка данных** из API-football, TheSportsDB, Understat, FBref (xG), CSV

## Установка

```bash
pip install -r requirements.txt
```

### Зависимости для разработки

Для запуска тестов, линтера и разработки:

```bash
pip install -r requirements-dev.txt
```

Включает: pytest, pytest-cov, ruff, optuna, xgboost, lightgbm.

## Настройка

Создайте файл `.env` в корне проекта (пример — `.env.example`):

```env
FOOTBALL_API_KEY=your_api_key_here
NEWS_API_KEY=your_api_key_here
THESPORTSDB_API_KEY=your_thesportsdb_key_here
ODDS_API_KEY=your_odds_api_key_here
TELEGRAM_BOT_TOKEN=optional
TELEGRAM_CHAT_ID=optional
SMTP_HOST=optional
SMTP_PORT=587
SMTP_USER=optional
SMTP_PASSWORD=optional
ALERT_EMAIL_TO=optional
```

## Использование

```bash
python main.py
```

### Меню

| # | Действие | Описание |
|---|----------|----------|
| 1 | Прогноз матча | Ввод команд и котировок для получения прогноза |
| 2 | Собрать данные | Загрузка из API-football, CSV или TheSportsDB |
| 3 | Загрузить xG | Получение expected goals из Understat |
| 4 | Обучить модель | Backtest accuracy на исторических данных |
| 5 | Backtest | Скользящее окно с оценкой точности |
| 6 | Holdout оценка | Train/test split без утечки данных |
| 7 | Оптимизация | Подбор гиперпараметров через Optuna |
| 8 | Калибровка | Обучение logistic regression |
| 9 | Ансамбль | Обучение XGBoost/LightGBM/MLP |
| 10 | Ablation study | Оценка вклада каждого фактора |
| 11 | Оптимизация экспрессов | Поиск value-ставок с Kelly criterion |
| 12 | Зафиксировать результат | Внести фактический счёт после матча |
| 13 | Обновить closing line | Внести финальные котировки для CLV-анализа |
| 14 | Статистика прогнозов | P&L, accuracy, Brier score, CLV |

## Формат данных

### CSV

Файл `data/E0.csv` или `data/matches.csv` в формате football-data.co.uk:

```csv
Date,HomeTeam,AwayTeam,FTHG,FTAG,HST,AST
01/08/2023,Arsenal,Chelsea,2,1,5,3
```

### Поддерживаемые лиги Understat

EPL, La Liga, Bundesliga, Serie A, Ligue 1, RFPL

## Архитектура

```
EWAS/
├── main.py                      # Точка входа, CLI меню
├── config/
│   └── settings.py              # Константы и конфигурация
├── src/
│   ├── data/
│   │   ├── collector.py         # API-football клиент
│   │   ├── database.py          # Хранение данных (Parquet)
│   │   ├── duckdb_store.py      # DuckDB-хранилище (новое)
│   │   ├── fbref.py             # Парсинг xG из FBref (новое)
│   │   ├── league_registry.py   # Реестр лиг и тиров (новое)
│   │   ├── odds_collector.py    # Сбор live-коэффициентов (новое)
│   │   ├── thesportsdb.py       # TheSportsDB клиент
│   │   └── understat.py         # Парсинг xG из Understat
│   ├── model/
│   │   ├── predictor.py         # Основная модель (Bayesian + DC)
│   │   ├── hier_bayes.py        # Dixon-Coles MLE-модель (новое)
│   │   ├── xg_predictor.py      # Иерархический байесовский предиктор (новое)
│   │   ├── trainer.py           # Обучение и оценка
│   │   ├── calibrator.py        # Logistic Regression
│   │   ├── ensemble.py          # XGB/LGBM/MLP ансамбль
│   │   ├── optimizer.py         # Optuna гиперпараметры
│   │   ├── ablation.py          # Ablation study
│   │   ├── parlay_optimizer.py  # Оптимизация экспрессов
│   │   ├── market_selector.py   # Выбор лучших рынков (новое)
│   │   ├── staking.py           # Kelly-стейкинг с учётом неопределённости (новое)
│   │   └── props/               # Prop-модели (карточки, угловые, удары) (новое)
│   │       ├── base.py
│   │       ├── cards.py
│   │       ├── corners.py
│   │       └── player_shots.py
│   ├── analysis/
│   │   ├── statistics.py        # Форма, моментум
│   │   ├── fatigue.py           # Анализ усталости
│   │   ├── referee.py           # Влияние арбитра
│   │   ├── injuries.py          # Травмы игроков
│   │   └── news.py              # Новостной сентимент
│   ├── cli/
│   │   └── menu.py              # CLI меню и команды
│   ├── tracking/
│   │   └── tracker.py           # Трекинг прогнозов и CLV-анализ
│   ├── betting/                 # Портфель и settlement (новое)
│   │   ├── portfolio.py
│   │   └── settlement.py
│   ├── pipeline/                # ETL-пайплайн и feature store (новое)
│   │   ├── ingest.py
│   │   ├── quality.py
│   │   ├── features.py
│   │   └── scheduler.py
│   ├── monitoring/                # Алерты, дрифт, дашборд (новое)
│   │   ├── alerts.py
│   │   ├── drift.py
│   │   └── dashboard.py
│   ├── storage/                 # DuckDB-репозиторий (новое)
│   │   └── duckdb_store.py
│   └── utils/
│       └── helpers.py           # Нормализация данных
├── data/                        # Хранилище данных (Parquet, pickle, DuckDB)
└── tests/                       # Pytest тесты
```

## Разработка

```bash
make dev-install   # установить prod + dev зависимости
make test            # pytest с подробным выводом
make lint            # ruff check
make fix             # автоисправления ruff
make clean           # очистить кеши
```

## CI

GitHub Actions запускает линтер и тесты на Python 3.10, 3.11 и 3.12
при каждом пуше в `main`/`master` и при pull request.

## Тесты

```bash
python -m pytest tests/ -v
```

## Трекинг прогнозов и CLV-анализ

### Paper trading workflow

1. **Сделайте прогноз** (пункт 1) — он автоматически сохраняется с уникальным ID
2. **После матча** зафиксируйте результат (пункт 12) — введите счёт
3. **Обновите closing line** (пункт 13) — введите финальные котировки букмекеров
4. **Посмотрите статистику** (пункт 14) — точность, P&L, Brier score, CLV

### Что такое CLV (Closing Line Value)

CLV показывает, насколько ваши прогнозы точнее рынка:

- **CLV > 0** — модель нашла value (ваша вероятность выше implied по closing line)
- **CLV < 0** — рынок точнее модели

Стабильный положительный CLV — главный индикатор прибыльной модели.

### Формат хранения

Все прогнозы сохраняются в `data/predictions.jsonl` — один JSON-объект на строку.
Данные сохраняются между сессиями и не теряются при перезапуске.

## Модель

### Bayesian подход

λ_home = BayesianRate(goals_scored, n_matches, league_avg) × factors

Факторы: ELO, форма, моментум, H2H, травмы, новости, усталость, важность матча, арбитр.

### Dixon-Coles correction

Корректирует вероятность низких счетов (0:0, 1:0, 0:1, 1:1) через параметр ρ.

### Zero-Inflated Poisson/Negative Binomial

Учитывает избыток нулевых голов в данных.

## Лицензия

MIT
