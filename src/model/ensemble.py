import logging
from typing import Dict, Optional

import numpy as np

from config.settings import ENSEMBLE_PATH
from src.utils.helpers import safe_joblib_dump, safe_joblib_load

logger = logging.getLogger(__name__)


def build_features(
    home_lambda: float,
    away_lambda: float,
    elo_home: float,
    elo_away: float,
    form_h: float,
    form_a: float,
    h2h: float,
    probs: Dict,
) -> np.ndarray:
    """15-feature vector from Bayesian model output for XGB/LGBM ensemble."""
    # Use smooth ratio that avoids division-by-zero explosion when away_lambda ≈ 0
    ratio = home_lambda / (away_lambda + 1.0)
    return np.array([
        home_lambda,
        away_lambda,
        home_lambda - away_lambda,
        ratio,
        elo_home,
        elo_away,
        elo_home - elo_away,
        form_h,
        form_a,
        form_h - form_a,
        h2h,
        probs["prob_home_win"],
        probs["prob_draw"],
        probs["prob_away_win"],
        probs["prob_home_win"] - probs["prob_away_win"],
    ], dtype=np.float32)


class XGBEnsemble:
    """Blend Bayesian probabilities with XGBoost + LightGBM classifiers.

    Labels: 0 = away win, 1 = draw, 2 = home win.
    Final blend = (1 - blend_weight) * bayesian + blend_weight * mean(xgb, lgbm).
    """

    def __init__(self, blend_weight: float = 0.30):
        self.blend_weight = blend_weight
        self._xgb: Optional[object] = None
        self._lgbm: Optional[object] = None
        self._mlp: Optional[object] = None
        self._mlp_scaler: Optional[object] = None
        self._fitted = False

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        n_fitted = 0

        try:
            from xgboost import XGBClassifier
            self._xgb = XGBClassifier(
                n_estimators=200, max_depth=4, learning_rate=0.05,
                subsample=0.8, colsample_bytree=0.8,
                eval_metric="mlogloss", verbosity=0,
            )
            self._xgb.fit(X, y)
            n_fitted += 1
            logger.info("XGBoost fitted (%d samples)", len(X))
        except ImportError:
            logger.warning("xgboost not installed (pip install xgboost)")

        try:
            import lightgbm as lgb
            self._lgbm = lgb.LGBMClassifier(
                n_estimators=200, max_depth=4, learning_rate=0.05,
                subsample=0.8, colsample_bytree=0.8,
                verbose=-1,
            )
            self._lgbm.fit(X, y)
            n_fitted += 1
            logger.info("LightGBM fitted (%d samples)", len(X))
        except ImportError:
            logger.warning("lightgbm not installed (pip install lightgbm)")

        try:
            from sklearn.neural_network import MLPClassifier
            from sklearn.preprocessing import StandardScaler
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X)
            self._mlp = MLPClassifier(
                hidden_layer_sizes=(64, 32),
                activation="relu",
                max_iter=500,
                random_state=42,
                early_stopping=True,
                validation_fraction=0.1,
            )
            self._mlp.fit(X_scaled, y)
            self._mlp_scaler = scaler
            n_fitted += 1
            logger.info("MLP fitted (%d samples)", len(X))
        except (ValueError, TypeError, RuntimeError) as e:
            logger.warning("MLP fitting skipped: %s", e)

        if n_fitted > 0:
            self._fitted = True
        else:
            logger.error("No ensemble model fitted — install xgboost and/or lightgbm")

    def _model_proba(self, features: np.ndarray) -> Optional[np.ndarray]:
        """Average probability from available models. Returns [home, draw, away]."""
        probas = []
        for model in (self._xgb, self._lgbm):
            if model is None:
                continue
            try:
                raw = model.predict_proba(features.reshape(1, -1))[0]
                # XGBoost/LGBM sorts labels: 0=away,1=draw,2=home → reorder to [home,draw,away]
                probas.append(np.array([raw[2], raw[1], raw[0]]))
            except (ValueError, RuntimeError) as e:
                logger.warning("Model prediction failed: %s", e)

        if self._mlp is not None and self._mlp_scaler is not None:
            try:
                X_scaled = self._mlp_scaler.transform(features.reshape(1, -1))
                raw = self._mlp.predict_proba(X_scaled)[0]
                probas.append(np.array([raw[2], raw[1], raw[0]]))
            except (ValueError, RuntimeError) as e:
                logger.warning("MLP prediction failed: %s", e)

        if not probas:
            return None
        return np.mean(probas, axis=0)

    def predict_proba(self, features: np.ndarray, bayesian_probs: Dict) -> Dict:
        if not self._fitted:
            return bayesian_probs

        ensemble_p = self._model_proba(features)
        if ensemble_p is None:
            return bayesian_probs

        bayes = np.array([
            bayesian_probs["prob_home_win"],
            bayesian_probs["prob_draw"],
            bayesian_probs["prob_away_win"],
        ])
        blended = (1.0 - self.blend_weight) * bayes + self.blend_weight * ensemble_p
        total = blended.sum()
        if total <= 0:
            return bayesian_probs

        return {
            "prob_home_win": float(blended[0] / total),
            "prob_draw": float(blended[1] / total),
            "prob_away_win": float(blended[2] / total),
        }

    @staticmethod
    def build_features(home_lambda, away_lambda, elo_home, elo_away,
                       form_h, form_a, h2h, probs) -> np.ndarray:
        return build_features(home_lambda, away_lambda, elo_home, elo_away,
                               form_h, form_a, h2h, probs)

    def save(self) -> None:
        safe_joblib_dump({
            "xgb": self._xgb,
            "lgbm": self._lgbm,
            "mlp": self._mlp,
            "mlp_scaler": self._mlp_scaler,
            "fitted": self._fitted,
            "blend_weight": self.blend_weight,
        }, ENSEMBLE_PATH)
        logger.info("Ensemble saved to %s", ENSEMBLE_PATH)

    def load(self) -> bool:
        if not ENSEMBLE_PATH.exists():
            return False
        data = safe_joblib_load(ENSEMBLE_PATH)
        self._xgb = data.get("xgb")
        self._lgbm = data.get("lgbm")
        self._mlp = data.get("mlp")
        self._mlp_scaler = data.get("mlp_scaler")
        self._fitted = data.get("fitted", False)
        self.blend_weight = data.get("blend_weight", self.blend_weight)
        logger.info("Ensemble loaded from %s", ENSEMBLE_PATH)
        return self._fitted
