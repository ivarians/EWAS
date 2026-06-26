import logging
from typing import Dict, List

import numpy as np

from config.settings import CALIBRATOR_PATH
from src.utils.helpers import safe_joblib_dump, safe_joblib_load

logger = logging.getLogger(__name__)


def _outcome_label(a: str) -> int:
    return {"H": 0, "D": 1, "A": 2}[a]


class ProbabilityCalibrator:
    """Multinomial logistic calibration for win/draw/loss probabilities.

    Uses a multinomial logistic regression (softmax) over the raw
    probability vector. This correctly handles correlation between
    the three outcomes (they sum to 1) unlike three independent
    logistic regressions.

    Requires scikit-learn.
    """

    def __init__(self):
        self._fitted = False
        self._model = None

    def fit(self, predictions: List[Dict], actuals: List[str]) -> None:
        """
        predictions : list of dicts with prob_home_win/prob_draw/prob_away_win
        actuals     : list of 'H', 'D', 'A' outcome strings
        """
        try:
            from sklearn.linear_model import LogisticRegression
        except ImportError:
            logger.error("scikit-learn not installed")
            return

        n = len(predictions)
        if n < 30:
            logger.warning("Only %d samples — calibration skipped (need ≥30)", n)
            return

        X = np.array(
            [
                [p["prob_home_win"], p["prob_draw"], p["prob_away_win"]]
                for p in predictions
            ]
        )
        y = np.array([_outcome_label(a) for a in actuals])

        self._model = LogisticRegression(
            solver="lbfgs",
            max_iter=1000,
            C=1e10,  # weak regularisation — we want smooth calibration, not heavy shrinkage
        )
        self._model.fit(X, y)
        self._fitted = True
        logger.info("Calibrator fitted on %d samples", n)

    def transform(self, probs: Dict) -> Dict:
        if not self._fitted or self._model is None:
            return probs

        X = np.array(
            [[probs["prob_home_win"], probs["prob_draw"], probs["prob_away_win"]]]
        )
        calibrated = self._model.predict_proba(X)[0]
        return {
            "prob_home_win": float(calibrated[0]),
            "prob_draw": float(calibrated[1]),
            "prob_away_win": float(calibrated[2]),
        }

    def save(self) -> None:
        safe_joblib_dump(
            {"model": self._model, "fitted": self._fitted},
            CALIBRATOR_PATH,
        )
        logger.info("Calibrator saved to %s", CALIBRATOR_PATH)

    def load(self) -> bool:
        if not CALIBRATOR_PATH.exists():
            return False
        data = safe_joblib_load(CALIBRATOR_PATH)
        self._model = data.get("model")
        self._fitted = data.get("fitted", False)
        logger.info("Calibrator loaded from %s", CALIBRATOR_PATH)
        return self._fitted
