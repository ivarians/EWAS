"""Base class for prop models (cards, corners, player shots).

All prop models share a common interface:
    fit(matches)     — estimate parameters from historical data
    predict(home, away, **context) — return probability distribution
    edge(odds, prob) — calculate value vs bookmaker line
"""

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional

logger = logging.getLogger(__name__)


@dataclass
class PropPrediction:
    """Standardised output from any prop model."""
    market: str
    selection: str
    probability: float
    expected_value: float
    line: Optional[float] = None
    prob_over: Optional[float] = None
    prob_under: Optional[float] = None
    edge: Optional[float] = None
    confidence: Optional[float] = None


class BasePropModel(ABC):
    """Abstract base for prop models."""

    market_name: str = "base"

    @abstractmethod
    def fit(self, matches) -> "BasePropModel":
        """Estimate model parameters from historical data."""

    @abstractmethod
    def predict(
        self,
        home_team: str,
        away_team: str,
        line: Optional[float] = None,
        **context,
    ) -> PropPrediction:
        """Predict probability for this prop market."""

    @staticmethod
    def calculate_edge(odds: float, prob: float) -> float:
        """Edge = model_prob - implied_prob."""
        if odds <= 0:
            return 0.0
        implied = 1.0 / odds
        return prob - implied

    @staticmethod
    def bookmaker_margin(over_odds: float, under_odds: float) -> float:
        """Calculate the bookmaker's margin for a two-way market."""
        if over_odds <= 0 or under_odds <= 0:
            return 0.0
        return (1.0 / over_odds + 1.0 / under_odds) - 1.0
