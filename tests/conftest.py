import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def synthetic_csv():
    """Football-data style frame: HomeTeam/AwayTeam/FTHG/FTAG/Date (day-first),
    deliberately shuffled out of chronological order."""
    rng = pd.date_range("2023-08-01", periods=60, freq="3D")
    teams = list("ABCDEF")
    rows = []
    for i, d in enumerate(rng):
        rows.append({
            "HomeTeam": teams[i % 6],
            "AwayTeam": teams[(i + 3) % 6],
            "FTHG": (i * 7) % 4,
            "FTAG": (i * 3) % 3,
            "Date": d.strftime("%d/%m/%Y"),
        })
    return pd.DataFrame(rows).sample(frac=1, random_state=1).reset_index(drop=True)


@pytest.fixture
def normalized(synthetic_csv):
    from src.utils.helpers import normalize_matches
    return normalize_matches(synthetic_csv)


@pytest.fixture
def poisson_matches():
    """Larger realistic frame with team-strength signal, for model-quality tests."""
    np.random.seed(7)
    rng = pd.date_range("2022-08-01", periods=160, freq="3D")
    teams = list("ABCDEFGH")
    strength = {t: np.random.rand() for t in teams}
    rows = []
    for i, d in enumerate(rng):
        h, a = teams[i % 8], teams[(i + 3) % 8]
        rows.append({
            "HomeTeam": h,
            "AwayTeam": a,
            "FTHG": int(np.random.poisson(1.4 + strength[h])),
            "FTAG": int(np.random.poisson(1.0 + strength[a])),
            "Date": d.strftime("%d/%m/%Y"),
        })
    return pd.DataFrame(rows)
