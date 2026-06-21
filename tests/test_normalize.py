import pandas as pd

from src.utils.helpers import normalize_matches


def test_csv_columns_renamed(normalized):
    for col in ("home_team", "away_team", "home_goals", "away_goals",
                "home_shots", "away_shots", "date"):
        assert col in normalized.columns


def test_dates_parsed_and_sorted(normalized):
    assert pd.api.types.is_datetime64_any_dtype(normalized["date"])
    assert normalized["date"].is_monotonic_increasing


def test_dayfirst_parsing():
    # 02/01/2023 must be 2 Jan, not 1 Feb
    df = pd.DataFrame({
        "HomeTeam": ["A", "B"], "AwayTeam": ["B", "A"],
        "FTHG": [1, 0], "FTAG": [0, 1], "Date": ["02/01/2023", "15/01/2023"],
    })
    out = normalize_matches(df)
    assert out["date"].iloc[0] == pd.Timestamp("2023-01-02")


def test_index_reset_after_sort(normalized):
    assert list(normalized.index) == list(range(len(normalized)))


def test_empty_passthrough():
    assert normalize_matches(pd.DataFrame()).empty


def test_api_schema_renamed():
    df = pd.DataFrame({
        "home_team_id": [10], "away_team_id": [20],
        "home_goals": [2], "away_goals": [1],
    })
    out = normalize_matches(df)
    assert "home_team" in out.columns and "away_team" in out.columns
    assert out["home_shots"].iloc[0] == 0


def test_unparseable_dates_keep_order():
    df = pd.DataFrame({
        "HomeTeam": ["A", "B"], "AwayTeam": ["B", "A"],
        "FTHG": [1, 0], "FTAG": [0, 1], "Date": ["not", "adate"],
    })
    out = normalize_matches(df)
    # falls back gracefully: rows preserved, no crash
    assert len(out) == 2
