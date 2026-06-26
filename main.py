"""EWAS — Football Score Predictor entry point.

This module bootstraps the application: it instantiates the data collector,
database, predictor, trainer, and referee analyzer, then auto-loads any
persisted model artifacts (calibrator, ensemble, Hier-Bayes model) so that
the user does not have to retrain on every startup.

If a persisted artifact is corrupt or cannot be deserialized, the loader
falls back to a fresh model instance and logs a warning instead of crashing.
"""

import logging
import sys
import traceback

from src.analysis.referee import RefereeAnalyzer
from src.cli.menu import run_menu
from src.data.collector import FootballDataCollector
from src.data.database import Database
from src.model.calibrator import ProbabilityCalibrator
from src.model.ensemble import XGBEnsemble
from src.model.predictor import ScorePredictor
from src.model.trainer import ModelTrainer
from src.model.xg_predictor import HierBayesPredictor

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def _safe_load(model, label: str) -> bool:
    """Attempt to load a persisted model, falling back gracefully on error.

    Args:
        model: Object exposing a ``load()`` method that returns True/False.
        label: Human-readable name used in log messages.

    Returns:
        True if the model loaded successfully, False otherwise.
    """
    try:
        return bool(model.load())
    except Exception:
        logger.warning("Не удалось загрузить %s — используется свежая модель.\n%s", label, traceback.format_exc())
        return False


def main() -> int:
    """Run the EWAS football predictor CLI.

    Instantiates core components, auto-loads any saved model artifacts with
    graceful fallback, and launches the interactive menu.

    Returns:
        0 on clean exit, 1 on unexpected error during bootstrap.
    """
    logger.info("=== Football Score Predictor ===")

    try:
        collector = FootballDataCollector()
        database = Database()
        predictor = ScorePredictor()
        trainer = ModelTrainer()
        referee_analyzer = RefereeAnalyzer()

        # Auto-load calibrator and ensemble if saved
        cal = ProbabilityCalibrator()
        if _safe_load(cal, "калибровку"):
            predictor.set_calibrator(cal)
            logger.info("Калибровка загружена.")

        ens = XGBEnsemble()
        if _safe_load(ens, "XGBoost/LightGBM ансамбль"):
            predictor.set_ensemble(ens)
            logger.info("XGBoost/LightGBM ансамбль загружен.")

        # Auto-load Hier-Bayes model if saved
        hier = HierBayesPredictor()
        if _safe_load(hier, "Hier-Bayes (Dixon-Coles MLE) модель"):
            logger.info("Hier-Bayes (Dixon-Coles MLE) модель загружена.")

        run_menu(database, predictor, trainer, collector, referee_analyzer)
    except Exception:
        logger.error("Критическая ошибка при запуске:\n%s", traceback.format_exc())
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
