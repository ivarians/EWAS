import logging

from src.analysis.referee import RefereeAnalyzer
from src.cli.menu import run_menu
from src.data.collector import FootballDataCollector
from src.data.database import Database
from src.model.calibrator import ProbabilityCalibrator
from src.model.ensemble import XGBEnsemble
from src.model.predictor import ScorePredictor
from src.model.trainer import ModelTrainer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def main():
    print("=== Football Score Predictor ===\n")

    collector = FootballDataCollector()
    database = Database()
    predictor = ScorePredictor()
    trainer = ModelTrainer()
    referee_analyzer = RefereeAnalyzer()

    # Auto-load calibrator and ensemble if saved
    cal = ProbabilityCalibrator()
    if cal.load():
        predictor.set_calibrator(cal)
        print("Калибровка загружена.")
    ens = XGBEnsemble()
    if ens.load():
        predictor.set_ensemble(ens)
        print("XGBoost/LightGBM ансамбль загружен.")

    run_menu(database, predictor, trainer, collector, referee_analyzer)


if __name__ == "__main__":
    main()
