import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from config.settings import (
    DC_RHO, DECAY_RATE, ELO_BASE_RATING, HIER_DECAY_RATE, HIER_SHRINKAGE,
    ODDS_WEIGHT, PRIOR_STRENGTH,
)
from src.analysis.injuries import InjuryAnalyzer
from src.analysis.news import NewsAnalyzer
from src.data.collector import FootballDataCollector
from src.data.database import Database
from src.model.calibrator import ProbabilityCalibrator
from src.model.ensemble import XGBEnsemble, build_features
from src.model.predictor import ScorePredictor, build_elo_ratings, get_elo_rating
from src.utils.helpers import normalize_matches

logger = logging.getLogger(__name__)

_EPS = 1e-10   # for log-loss clipping


def _outcome_vector(hg: int, ag: int) -> np.ndarray:
    if hg > ag:
        return np.array([1.0, 0.0, 0.0])
    if hg == ag:
        return np.array([0.0, 1.0, 0.0])
    return np.array([0.0, 0.0, 1.0])


def _outcome_label(hg: int, ag: int) -> str:
    if hg > ag:
        return "H"
    if hg == ag:
        return "D"
    return "A"


def brier_score(p_vec: np.ndarray, y_vec: np.ndarray) -> float:
    return float(np.sum((p_vec - y_vec) ** 2))


def log_loss_one(p_correct: float) -> float:
    return float(-np.log(max(p_correct, _EPS)))


class ModelTrainer:
    def __init__(self):
        self.predictor = ScorePredictor(
            prior_strength=PRIOR_STRENGTH,
            odds_weight=ODDS_WEIGHT,
            dc_rho=DC_RHO,
            decay_rate=DECAY_RATE,
        )
        self.collector = FootballDataCollector()
        self.database = Database()
        self.injury_analyzer = InjuryAnalyzer()
        self.news_analyzer = NewsAnalyzer()
        self._elo_cache: Optional[Dict] = None

    def _get_elo(self, matches: pd.DataFrame) -> Optional[Dict]:
        if len(matches) == 0:
            return None
        if self._elo_cache is None or getattr(self, "_elo_cache_source_len", 0) != len(matches):
            self._elo_cache = build_elo_ratings(matches)
            self._elo_cache_source_len = len(matches)
        return self._elo_cache

    def _predict_one(
        self,
        current: pd.Series,
        historical: pd.DataFrame,
        idx: int,
        matches_full: Optional[pd.DataFrame] = None,
    ) -> Dict:
        return self.predictor.predict(
            historical_matches=historical,
            home_team_id=current["home_team"],
            away_team_id=current["away_team"],
            elo_ratings=self._get_elo(matches_full if matches_full is not None else historical),
            match_idx=idx,
        )

    # -----------------------------------------------------------------------
    # Training
    # -----------------------------------------------------------------------

    def train_on_historical_data(
        self,
        league_id: Optional[int] = None,
        season: Optional[int] = None,
    ) -> Dict:
        matches = normalize_matches(self.database.load_dataframe("matches"))
        if matches.empty:
            logger.warning("No match data in database")
            return {"status": "no_data", "accuracy": 0, "total_predictions": 0,
                    "correct_predictions": 0, "brier_score": None, "log_loss": None}

        if league_id is not None and "league_id" in matches.columns:
            matches = matches[matches["league_id"] == league_id]
        if season is not None and "season" in matches.columns:
            matches = matches[matches["season"] == season]
        if matches.empty:
            return {"status": "no_data", "accuracy": 0, "total_predictions": 0,
                    "correct_predictions": 0, "brier_score": None, "log_loss": None}

        self._elo_cache = build_elo_ratings(matches)
        correct = 0
        total = 0
        brier_sum = 0.0
        ll_sum = 0.0

        for idx in range(len(matches)):
            historical = matches.iloc[:idx]
            if len(historical) < 2:
                continue
            m = matches.iloc[idx]
            pred = self._predict_one(m, historical, idx, matches_full=matches)

            if pred["home_goals"] == m["home_goals"] and pred["away_goals"] == m["away_goals"]:
                correct += 1

            y = _outcome_vector(int(m["home_goals"]), int(m["away_goals"]))
            p = np.array([pred["prob_home_win"], pred["prob_draw"], pred["prob_away_win"]])
            label = _outcome_label(int(m["home_goals"]), int(m["away_goals"]))
            p_correct = pred[{"H": "prob_home_win", "D": "prob_draw", "A": "prob_away_win"}[label]]

            brier_sum += brier_score(p, y)
            ll_sum += log_loss_one(p_correct)
            total += 1

        accuracy = correct / total if total > 0 else 0.0
        avg_brier = brier_sum / total if total > 0 else None
        avg_ll = ll_sum / total if total > 0 else None

        logger.info("Training: accuracy=%.2f%% brier=%.4f log_loss=%.4f (%d/%d)",
                    accuracy * 100, avg_brier or 0, avg_ll or 0, correct, total)
        return {
            "status": "trained",
            "accuracy": accuracy,
            "total_predictions": total,
            "correct_predictions": correct,
            "brier_score": avg_brier,
            "log_loss": avg_ll,
        }

    # -----------------------------------------------------------------------
    # Backtest
    # -----------------------------------------------------------------------

    def backtest(self, matches: pd.DataFrame, window: int = 10) -> Dict:
        matches = normalize_matches(matches)
        self._elo_cache = build_elo_ratings(matches)

        rows = []
        for i in range(window, len(matches)):
            historical = matches.iloc[:i]
            current = matches.iloc[i]
            pred = self._predict_one(current, historical, i, matches_full=matches)

            hg, ag = int(current["home_goals"]), int(current["away_goals"])
            label = _outcome_label(hg, ag)
            y = _outcome_vector(hg, ag)
            p = np.array([pred["prob_home_win"], pred["prob_draw"], pred["prob_away_win"]])
            p_correct = pred[{"H": "prob_home_win", "D": "prob_draw", "A": "prob_away_win"}[label]]

            rows.append({
                "predicted_home": pred["home_goals"],
                "predicted_away": pred["away_goals"],
                "actual_home": hg,
                "actual_away": ag,
                "brier": brier_score(p, y),
                "log_loss": log_loss_one(p_correct),
                "predicted_label": _outcome_label(pred["home_goals"], pred["away_goals"]),
                "actual_label": label,
            })

        if not rows:
            return {"exact_match_accuracy": 0.0, "result_accuracy": 0.0, "total_matches": 0,
                    "brier_score": None, "log_loss": None}

        df = pd.DataFrame(rows)
        exact = float(
            ((df["predicted_home"] == df["actual_home"]) &
             (df["predicted_away"] == df["actual_away"])).mean()
        )
        result = float((df["predicted_label"] == df["actual_label"]).mean())
        avg_brier = float(df["brier"].mean())
        avg_ll = float(df["log_loss"].mean())

        logger.info("Backtest: exact=%.2f%% result=%.2f%% brier=%.4f log_loss=%.4f (%d matches)",
                    exact * 100, result * 100, avg_brier, avg_ll, len(df))
        return {
            "exact_match_accuracy": exact,
            "result_accuracy": result,
            "total_matches": len(df),
            "brier_score": avg_brier,
            "log_loss": avg_ll,
        }

    # -----------------------------------------------------------------------
    # Holdout evaluation (time-based, no data leakage)
    # -----------------------------------------------------------------------

    def evaluate_holdout(self, matches: pd.DataFrame, train_ratio: float = 0.8) -> Dict:
        """Evaluate on the last (1-train_ratio) of matches, training on the first part only.

        Each test prediction uses only matches strictly before it as context.
        """
        matches = normalize_matches(matches)
        n = len(matches)
        split = int(n * train_ratio)

        if split < 5 or (n - split) < 2:
            return {"error": f"Not enough data: n={n} split={split}"}

        self._elo_cache = build_elo_ratings(matches)
        label_order = ["H", "D", "A"]
        rows = []

        for i in range(split, n):
            historical = matches.iloc[:i]
            current = matches.iloc[i]
            pred = self._predict_one(current, historical, i, matches_full=matches)

            hg, ag = int(current["home_goals"]), int(current["away_goals"])
            label = _outcome_label(hg, ag)
            y = _outcome_vector(hg, ag)
            p = np.array([pred["prob_home_win"], pred["prob_draw"], pred["prob_away_win"]])
            p_correct = p[label_order.index(label)]

            pred_label = _outcome_label(pred["home_goals"], pred["away_goals"])
            rows.append({
                "brier": brier_score(p, y),
                "log_loss": log_loss_one(p_correct),
                "correct": int(pred_label == label),
            })

        if not rows:
            return {"error": "No test results generated"}

        df = pd.DataFrame(rows)
        result = {
            "n_train": split,
            "n_test": len(df),
            "result_accuracy": float(df["correct"].mean()),
            "brier_score": float(df["brier"].mean()),
            "log_loss": float(df["log_loss"].mean()),
        }
        logger.info(
            "Holdout (%d train / %d test): accuracy=%.2f%% brier=%.4f log_loss=%.4f",
            split, len(df), result["result_accuracy"] * 100,
            result["brier_score"], result["log_loss"],
        )
        return result

    # -----------------------------------------------------------------------
    # Calibration & Ensemble training
    # -----------------------------------------------------------------------

    def collect_prediction_data(
        self,
        matches: pd.DataFrame,
        window: int = 10,
    ) -> Tuple[List[Dict], List[str], List[np.ndarray]]:
        matches = normalize_matches(matches)
        self._elo_cache = build_elo_ratings(matches)
        predictions, actuals, features = [], [], []

        for i in range(window, len(matches)):
            historical = matches.iloc[:i]
            current = matches.iloc[i]
            pred = self._predict_one(current, historical, i, matches_full=matches)

            hg, ag = int(current["home_goals"]), int(current["away_goals"])
            label = _outcome_label(hg, ag)

            elo = self._elo_cache
            elo_h = get_elo_rating(elo, current["home_team"], i) if elo else ELO_BASE_RATING
            elo_a = get_elo_rating(elo, current["away_team"], i) if elo else ELO_BASE_RATING

            feat = build_features(
                pred["home_lambda"], pred["away_lambda"],
                elo_h, elo_a,
                0.90 + 0.20 * self.predictor.stats_analyzer.calculate_form(
                    historical[
                        (historical["home_team"] == current["home_team"]) |
                        (historical["away_team"] == current["home_team"])
                    ], current["home_team"]
                ),
                0.90 + 0.20 * self.predictor.stats_analyzer.calculate_form(
                    historical[
                        (historical["home_team"] == current["away_team"]) |
                        (historical["away_team"] == current["away_team"])
                    ], current["away_team"]
                ),
                self.predictor._h2h_factor(historical, current["home_team"], current["away_team"]),
                pred,
            )
            predictions.append(pred)
            actuals.append(label)
            features.append(feat)

        logger.info("Collected %d prediction samples", len(predictions))
        return predictions, actuals, features

    def train_calibrator(
        self,
        matches: pd.DataFrame,
        window: int = 10,
        val_ratio: float = 0.25,
    ) -> ProbabilityCalibrator:
        """Fit logistic calibration on an earlier time slice, validate on a later one.

        Fitting and evaluating on the same rows makes logistic regression look better
        than it is. We split the walk-forward samples chronologically: the calibrator
        is fit on the first (1-val_ratio) and its honest effect is measured on the held-out
        tail (logged as Brier before vs after calibration).
        """
        preds, actuals, _ = self.collect_prediction_data(matches, window)
        if len(preds) < 40:
            logger.warning("Only %d samples — fitting calibrator on all (no held-out eval)",
                           len(preds))
            cal = ProbabilityCalibrator()
            cal.fit(preds, actuals)
            if cal._fitted:
                cal.save()
                self.predictor.set_calibrator(cal)
            return cal

        split = int(len(preds) * (1.0 - val_ratio))
        train_preds, train_actuals = preds[:split], actuals[:split]
        val_preds, val_actuals = preds[split:], actuals[split:]

        cal = ProbabilityCalibrator()
        cal.fit(train_preds, train_actuals)
        if cal._fitted:
            before = self._mean_brier(val_preds, val_actuals, None)
            after = self._mean_brier(val_preds, val_actuals, cal)
            logger.info("Calibration held-out Brier: %.4f → %.4f (%d train / %d val)",
                        before, after, len(train_preds), len(val_preds))
            cal.save()
            self.predictor.set_calibrator(cal)
        return cal

    @staticmethod
    def _mean_brier(preds: List[Dict], actuals: List[str],
                    calibrator: Optional[ProbabilityCalibrator]) -> float:
        total = 0.0
        for p, label in zip(preds, actuals):
            probs = calibrator.transform(p) if calibrator is not None else p
            vec = np.array([probs["prob_home_win"], probs["prob_draw"], probs["prob_away_win"]])
            y = _outcome_vector(*{"H": (1, 0), "D": (0, 0), "A": (0, 1)}[label])
            total += brier_score(vec, y)
        return total / len(preds) if preds else 1.0

    def train_ensemble(
        self,
        matches: pd.DataFrame,
        window: int = 10,
        val_ratio: float = 0.25,
    ) -> XGBEnsemble:
        """Fit XGB/LGBM/MLP on an earlier time slice, validate on a later one.

        Gradient-boosted trees overfit their training rows, so fitting and scoring on
        the same data inflates the reported Brier. The ensemble is fit on the first
        (1-val_ratio) of walk-forward samples; its held-out effect is logged.
        """
        preds, actuals, features = self.collect_prediction_data(matches, window)
        if not features:
            logger.warning("No data for ensemble training")
            return XGBEnsemble()

        label_map = {"H": 2, "D": 1, "A": 0}

        if len(features) < 40:
            logger.warning("Only %d samples — fitting ensemble on all (no held-out eval)",
                           len(features))
            X = np.stack(features)
            y = np.array([label_map[a] for a in actuals])
            ens = XGBEnsemble()
            ens.fit(X, y)
            if ens._fitted:
                ens.save()
                self.predictor.set_ensemble(ens)
            return ens

        split = int(len(features) * (1.0 - val_ratio))
        X_train = np.stack(features[:split])
        y_train = np.array([label_map[a] for a in actuals[:split]])

        ens = XGBEnsemble()
        ens.fit(X_train, y_train)
        if ens._fitted:
            before = self._mean_brier(preds[split:], actuals[split:], None)
            after = self._ensemble_val_brier(
                features[split:], preds[split:], actuals[split:], ens)
            logger.info("Ensemble held-out Brier: %.4f → %.4f (%d train / %d val)",
                        before, after, split, len(features) - split)
            ens.save()
            self.predictor.set_ensemble(ens)
        return ens

    @staticmethod
    def _ensemble_val_brier(features: List[np.ndarray], preds: List[Dict],
                            actuals: List[str], ens: XGBEnsemble) -> float:
        total = 0.0
        for feat, p, label in zip(features, preds, actuals):
            probs = ens.predict_proba(feat, p)
            vec = np.array([probs["prob_home_win"], probs["prob_draw"], probs["prob_away_win"]])
            y = _outcome_vector(*{"H": (1, 0), "D": (0, 0), "A": (0, 1)}[label])
            total += brier_score(vec, y)
        return total / len(features) if features else 1.0

    # -----------------------------------------------------------------------
    # Hier-Bayes (Dixon-Coles MLE) backtest and comparison
    # -----------------------------------------------------------------------

    def backtest_hier_bayes(
        self,
        matches: pd.DataFrame,
        window: int = 20,
        target: str = "goals",
        shrinkage: float = HIER_SHRINKAGE,
        decay_rate: float = HIER_DECAY_RATE,
    ) -> Dict:
        """Walk-forward backtest for HierBayesPredictor (Dixon-Coles MLE).

        Refits the model at each step on the expanding window, then predicts
        the next match.  No uncertainty sampling (n_samples=0) for speed.
        """
        from src.model.xg_predictor import HierBayesPredictor

        matches = normalize_matches(matches)
        rows = []

        for i in range(window, len(matches)):
            historical = matches.iloc[:i]
            current = matches.iloc[i]

            pred_obj = HierBayesPredictor(
                shrinkage=shrinkage, decay_rate=decay_rate, target=target,
            )
            pred_obj.fit(historical, target=target)
            pred = pred_obj.predict(
                home_team_id=current["home_team"],
                away_team_id=current["away_team"],
                n_samples=0,
                uncertainty=False,
            )

            hg, ag = int(current["home_goals"]), int(current["away_goals"])
            label = _outcome_label(hg, ag)
            y = _outcome_vector(hg, ag)
            p = np.array([pred["prob_home_win"], pred["prob_draw"], pred["prob_away_win"]])
            p_correct = pred[{"H": "prob_home_win", "D": "prob_draw", "A": "prob_away_win"}[label]]

            rows.append({
                "predicted_home": pred["home_goals"],
                "predicted_away": pred["away_goals"],
                "actual_home": hg,
                "actual_away": ag,
                "brier": brier_score(p, y),
                "log_loss": log_loss_one(p_correct),
                "predicted_label": _outcome_label(pred["home_goals"], pred["away_goals"]),
                "actual_label": label,
            })

        if not rows:
            return {
                "exact_match_accuracy": 0.0,
                "result_accuracy": 0.0,
                "total_matches": 0,
                "brier_score": None,
                "log_loss": None,
                "model": "hier_bayes",
            }

        df = pd.DataFrame(rows)
        exact = float(
            ((df["predicted_home"] == df["actual_home"]) &
             (df["predicted_away"] == df["actual_away"])).mean()
        )
        result = float((df["predicted_label"] == df["actual_label"]).mean())
        avg_brier = float(df["brier"].mean())
        avg_ll = float(df["log_loss"].mean())

        logger.info(
            "HierBayes backtest: exact=%.2f%% result=%.2f%% brier=%.4f ll=%.4f (%d matches)",
            exact * 100, result * 100, avg_brier, avg_ll, len(df),
        )
        return {
            "exact_match_accuracy": exact,
            "result_accuracy": result,
            "total_matches": len(df),
            "brier_score": avg_brier,
            "log_loss": avg_ll,
            "model": "hier_bayes",
        }

    def compare_models(
        self,
        matches: pd.DataFrame,
        window: int = 20,
        target: str = "goals",
    ) -> Dict:
        """Run both ScorePredictor (heuristic) and HierBayes (MLE) on the same data.

        Returns a side-by-side comparison of Brier score, accuracy, and log-loss.
        """
        matches = normalize_matches(matches)

        old_result = self.backtest(matches, window=window)
        new_result = self.backtest_hier_bayes(
            matches, window=window, target=target,
        )

        brier_delta = None
        if old_result.get("brier_score") is not None and new_result.get("brier_score") is not None:
            brier_delta = old_result["brier_score"] - new_result["brier_score"]

        logger.info(
            "Model comparison: old_brier=%.4f new_brier=%.4f delta=%.4f (%s)",
            old_result.get("brier_score", 0),
            new_result.get("brier_score", 0),
            brier_delta or 0,
            "MLE wins" if brier_delta and brier_delta > 0 else "heuristic wins",
        )
        return {
            "heuristic": old_result,
            "hier_bayes": new_result,
            "brier_delta": brier_delta,
            "winner": "hier_bayes" if brier_delta and brier_delta > 0 else "heuristic",
        }
