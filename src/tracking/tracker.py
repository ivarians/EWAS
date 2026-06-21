"""Prediction tracking and CLV (Closing Line Value) analysis.

Records every prediction with odds, actual result, and later the closing
line to measure whether the model beats the market.
"""

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

_TRACKER_PATH = Path("data/predictions.jsonl")


class PredictionRecord:
    """Single prediction with metadata."""

    def __init__(
        self,
        home_team: str,
        away_team: str,
        prob_home: float,
        prob_draw: float,
        prob_away: float,
        predicted_score: str,
        opening_odds_home: Optional[float] = None,
        opening_odds_draw: Optional[float] = None,
        opening_odds_away: Optional[float] = None,
        match_date: Optional[str] = None,
        league: Optional[str] = None,
        **extra,
    ):
        self.id = f"{home_team}_{away_team}_{datetime.now().strftime('%Y%m%d%H%M%S')}"
        self.home_team = home_team
        self.away_team = away_team
        self.prob_home = prob_home
        self.prob_draw = prob_draw
        self.prob_away = prob_away
        self.predicted_score = predicted_score
        self.opening_odds_home = opening_odds_home
        self.opening_odds_draw = opening_odds_draw
        self.opening_odds_away = opening_odds_away
        self.match_date = match_date
        self.league = league
        self.created_at = datetime.now().isoformat()

        # Filled after match
        self.actual_home_goals: Optional[int] = None
        self.actual_away_goals: Optional[int] = None
        self.actual_result: Optional[str] = None  # H/D/A
        self.closing_odds_home: Optional[float] = None
        self.closing_odds_draw: Optional[float] = None
        self.closing_odds_away: Optional[float] = None
        self.profit_loss: Optional[float] = None
        self.clv_home: Optional[float] = None
        self.clv_draw: Optional[float] = None
        self.clv_away: Optional[float] = None
        self.extra = extra

    def resolve(self, home_goals: int, away_goals: int):
        """Set actual result after the match is played."""
        self.actual_home_goals = home_goals
        self.actual_away_goals = away_goals
        if home_goals > away_goals:
            self.actual_result = "H"
        elif home_goals < away_goals:
            self.actual_result = "A"
        else:
            self.actual_result = "D"

    def set_closing_odds(
        self,
        home: Optional[float] = None,
        draw: Optional[float] = None,
        away: Optional[float] = None,
    ):
        self.closing_odds_home = home
        self.closing_odds_draw = draw
        self.closing_odds_away = away
        self._compute_clv()

    def _compute_clv(self):
        """CLV = (model_prob - implied_closing_prob) / implied_closing_prob.

        Positive CLV means the model found value vs the closing market.
        """
        for side, model_p, cl_odds, clv_attr in [
            ("home", self.prob_home, self.closing_odds_home, "clv_home"),
            ("draw", self.prob_draw, self.closing_odds_draw, "clv_draw"),
            ("away", self.prob_away, self.closing_odds_away, "clv_away"),
        ]:
            if cl_odds and cl_odds > 0 and model_p > 0:
                implied = 1.0 / cl_odds
                clv = (model_p - implied) / implied
                setattr(self, clv_attr, clv)

    def compute_profit_loss(self, stake: float = 1.0):
        """Calculate P&L for a flat-stake bet on the model's pick."""
        if self.actual_result is None:
            return None

        # Pick model's most likely outcome
        probs = {"H": self.prob_home, "D": self.prob_draw, "A": self.prob_away}
        pick = max(probs, key=probs.get)
        odds_map = {"H": self.opening_odds_home, "D": self.opening_odds_draw, "A": self.opening_odds_away}
        odds = odds_map.get(pick)

        if odds is None or odds <= 0:
            return None

        if self.actual_result == pick:
            self.profit_loss = stake * (odds - 1)
        else:
            self.profit_loss = -stake

        return self.profit_loss

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "home_team": self.home_team,
            "away_team": self.away_team,
            "prob_home": self.prob_home,
            "prob_draw": self.prob_draw,
            "prob_away": self.prob_away,
            "predicted_score": self.predicted_score,
            "opening_odds_home": self.opening_odds_home,
            "opening_odds_draw": self.opening_odds_draw,
            "opening_odds_away": self.opening_odds_away,
            "match_date": self.match_date,
            "league": self.league,
            "actual_home_goals": self.actual_home_goals,
            "actual_away_goals": self.actual_away_goals,
            "actual_result": self.actual_result,
            "closing_odds_home": self.closing_odds_home,
            "closing_odds_draw": self.closing_odds_draw,
            "closing_odds_away": self.closing_odds_away,
            "profit_loss": self.profit_loss,
            "clv_home": self.clv_home,
            "clv_draw": self.clv_draw,
            "clv_away": self.clv_away,
            "created_at": self.created_at,
            **self.extra,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "PredictionRecord":
        rec = cls(
            home_team=d["home_team"],
            away_team=d["away_team"],
            prob_home=d["prob_home"],
            prob_draw=d["prob_draw"],
            prob_away=d["prob_away"],
            predicted_score=d.get("predicted_score", ""),
            opening_odds_home=d.get("opening_odds_home"),
            opening_odds_draw=d.get("opening_odds_draw"),
            opening_odds_away=d.get("opening_odds_away"),
            match_date=d.get("match_date"),
            league=d.get("league"),
        )
        rec.id = d["id"]
        rec.created_at = d.get("created_at", "")
        rec.actual_home_goals = d.get("actual_home_goals")
        rec.actual_away_goals = d.get("actual_away_goals")
        rec.actual_result = d.get("actual_result")
        rec.closing_odds_home = d.get("closing_odds_home")
        rec.closing_odds_draw = d.get("closing_odds_draw")
        rec.closing_odds_away = d.get("closing_odds_away")
        rec.profit_loss = d.get("profit_loss")
        rec.clv_home = d.get("clv_home")
        rec.clv_draw = d.get("clv_draw")
        rec.clv_away = d.get("clv_away")
        return rec


class PredictionTracker:
    """Persist and analyse prediction records."""

    def __init__(self, path: Optional[Path] = None):
        self.path = Path(path) if path else _TRACKER_PATH
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._records: List[PredictionRecord] = []
        self._load()

    def _load(self):
        if self.path.exists():
            with open(self.path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        try:
                            self._records.append(PredictionRecord.from_dict(json.loads(line)))
                        except (json.JSONDecodeError, KeyError):
                            logger.warning("Skipping malformed line in %s", self.path)
        logger.info("Loaded %d prediction records", len(self._records))

    def _save(self):
        with open(self.path, "w", encoding="utf-8") as f:
            for rec in self._records:
                f.write(json.dumps(rec.to_dict(), ensure_ascii=False) + "\n")

    def add(self, record: PredictionRecord):
        self._records.append(record)
        self._save()
        logger.info("Prediction saved: %s vs %s", record.home_team, record.away_team)

    def resolve_match(self, record_id: str, home_goals: int, away_goals: int):
        for rec in self._records:
            if rec.id == record_id:
                rec.resolve(home_goals, away_goals)
                rec.compute_profit_loss()
                self._save()
                logger.info("Match resolved: %s %d-%d %s", rec.home_team, home_goals, away_goals, rec.away_team)
                return
        logger.warning("Record %s not found", record_id)

    def update_closing_odds(self, record_id: str, home: float, draw: float, away: float):
        for rec in self._records:
            if rec.id == record_id:
                rec.set_closing_odds(home, draw, away)
                self._save()
                return
        logger.warning("Record %s not found", record_id)

    def get_records(self, resolved_only: bool = False) -> List[PredictionRecord]:
        if resolved_only:
            return [r for r in self._records if r.actual_result is not None]
        return list(self._records)

    # ------------------------------------------------------------------
    # Statistics
    # ------------------------------------------------------------------

    def summary(self) -> Dict:
        resolved = self.get_records(resolved_only=True)
        if not resolved:
            return {"total": 0}

        total = len(resolved)
        correct = sum(1 for r in resolved if r.actual_result == self._pick(r))
        pnl = sum(r.profit_loss for r in resolved if r.profit_loss is not None)

        # Brier score
        brier_scores = []
        for r in resolved:
            pred_vec = np.array([r.prob_home, r.prob_draw, r.prob_away])
            actual_vec = self._outcome_vector(r.actual_result)
            brier_scores.append(float(np.sum((pred_vec - actual_vec) ** 2)))

        avg_brier = float(np.mean(brier_scores)) if brier_scores else None

        # CLV stats
        clvs = [r.clv_home if r.actual_result == "H" else r.clv_draw if r.actual_result == "D" else r.clv_away
                for r in resolved]
        clvs = [c for c in clvs if c is not None]
        avg_clv = float(np.mean(clvs)) if clvs else None
        positive_clv_pct = sum(1 for c in clvs if c > 0) / len(clvs) * 100 if clvs else 0

        return {
            "total_predictions": total,
            "correct_predictions": correct,
            "accuracy": correct / total if total > 0 else 0,
            "total_pnl": round(pnl, 2),
            "avg_brier_score": round(avg_brier, 4) if avg_brier else None,
            "avg_clv": round(avg_clv, 4) if avg_clv else None,
            "positive_clv_pct": round(positive_clv_pct, 1),
        }

    def to_dataframe(self) -> pd.DataFrame:
        records = self.get_records(resolved_only=True)
        if not records:
            return pd.DataFrame()
        return pd.DataFrame([r.to_dict() for r in records])

    def format_summary(self) -> str:
        s = self.summary()
        if s.get("total_predictions", 0) == 0:
            return "Нет resolved матчей. Делайте прогнозы и фиксируйте результаты."

        lines = [
            "=" * 60,
            "СТАТИСТИКА ПРОГНОЗОВ",
            "=" * 60,
            f"Всего resolved матчей:  {s['total_predictions']}",
            f"Верных исходов:         {s['correct_predictions']} ({s['accuracy']:.1%})",
            f"P&L (flat stake):       {s['total_pnl']:+.2f} units",
            f"Brier score:            {s['avg_brier_score']}",
            f"Средний CLV:            {s['avg_clv']}",
            f"Positive CLV:           {s['positive_clv_pct']:.1f}%",
            "=" * 60,
        ]
        return "\n".join(lines)

    @staticmethod
    def _pick(record: PredictionRecord) -> str:
        probs = {"H": record.prob_home, "D": record.prob_draw, "A": record.prob_away}
        return max(probs, key=probs.get)

    @staticmethod
    def _outcome_vector(result: str) -> np.ndarray:
        if result == "H":
            return np.array([1.0, 0.0, 0.0])
        if result == "D":
            return np.array([0.0, 1.0, 0.0])
        return np.array([0.0, 0.0, 1.0])
