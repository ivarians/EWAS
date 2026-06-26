"""Model drift detection — monitors prediction quality over time.

Compares rolling Brier score / log-loss against a baseline.  If the
model degrades beyond a threshold, raises an alert.

Drift can be caused by:
    - Tactical shifts (e.g. rule changes, new season dynamics)
    - Data quality issues (scraper broken, wrong xG source)
    - Market adaptation (bookmakers improved their models)
    - Roster turnover (transfers, new manager)
"""

import logging
from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class DriftAlert:
    severity: str  # "critical" | "warning" | "info"
    metric: str
    current: float
    baseline: float
    threshold: float
    window: int
    message: str


def compute_rolling_brier(
    predictions: List[Dict],
    actuals: List[str],
    window: int = 50,
) -> pd.Series:
    """Compute rolling Brier score over a window of predictions.

    Args:
        predictions: List of dicts with prob_home_win, prob_draw, prob_away_win.
        actuals: List of outcome labels ("H", "D", "A").
        window: Rolling window size.

    Returns:
        Series of rolling Brier scores.
    """
    if len(predictions) != len(actuals):
        raise ValueError(f"Length mismatch: {len(predictions)} vs {len(actuals)}")

    brier_scores = []
    label_map = {"H": 0, "D": 1, "A": 2}
    for pred, actual in zip(predictions, actuals):
        if actual not in label_map:
            raise ValueError(f"Invalid outcome label '{actual}' (expected H/D/A)")
        p = np.array([pred["prob_home_win"], pred["prob_draw"], pred["prob_away_win"]])
        y = np.zeros(3)
        y[label_map[actual]] = 1.0
        brier_scores.append(float(np.sum((p - y) ** 2)))

    series = pd.Series(brier_scores)
    return series.rolling(window=window, min_periods=max(window // 2, 10)).mean()


def detect_drift(
    predictions: List[Dict],
    actuals: List[str],
    baseline_brier: float = 0.20,
    threshold: float = 0.02,
    window: int = 50,
) -> List[DriftAlert]:
    """Detect model drift by comparing rolling Brier to baseline.

    Args:
        predictions: Recent model predictions.
        actuals: Actual outcomes.
        baseline_brier: Baseline Brier score (e.g. from initial backtest).
        threshold: Alert if current Brier > baseline + threshold.
        window: Rolling window for smoothing.

    Returns:
        List of DriftAlert objects.
    """
    alerts: List[DriftAlert] = []
    if len(predictions) < window // 2:
        alerts.append(DriftAlert(
            "info", "brier", 0.0, baseline_brier, threshold,
            window, f"Insufficient data: {len(predictions)} < {window // 2}",
        ))
        return alerts

    rolling = compute_rolling_brier(predictions, actuals, window)
    current = float(rolling.iloc[-1]) if not rolling.empty else 0.0

    if current > baseline_brier + threshold:
        severity = "critical" if current > baseline_brier + threshold * 2 else "warning"
        alerts.append(DriftAlert(
            severity, "brier", current, baseline_brier, threshold,
            window,
            f"Brier {current:.4f} exceeds baseline {baseline_brier:.4f} + {threshold:.4f}",
        ))
    elif current < baseline_brier - threshold:
        alerts.append(DriftAlert(
            "info", "brier", current, baseline_brier, threshold,
            window,
            f"Brier {current:.4f} improved vs baseline {baseline_brier:.4f}",
        ))
    else:
        alerts.append(DriftAlert(
            "info", "brier", current, baseline_brier, threshold,
            window,
            f"Brier {current:.4f} stable (baseline {baseline_brier:.4f})",
        ))

    return alerts


def detect_calibration_drift(
    predictions: List[Dict],
    actuals: List[str],
    n_bins: int = 5,
) -> List[DriftAlert]:
    """Check if predicted probabilities are still well-calibrated.

    Groups predictions into probability bins and compares the average
    predicted probability to the actual hit rate in each bin.
    """
    alerts: List[DriftAlert] = []
    if len(predictions) < 50:
        return alerts

    probs = []
    outcomes = []
    for pred, actual in zip(predictions, actuals):
        for sel, key, label in [
            ("home", "prob_home_win", "H"),
            ("draw", "prob_draw", "D"),
            ("away", "prob_away_win", "A"),
        ]:
            probs.append(pred[key])
            outcomes.append(1.0 if actual == label else 0.0)

    df = pd.DataFrame({"prob": probs, "outcome": outcomes})
    df["bin"] = pd.cut(df["prob"], bins=n_bins, labels=False, include_lowest=True)

    max_miscalibration = 0.0
    for bin_idx in range(n_bins):
        subset = df[df["bin"] == bin_idx]
        if len(subset) < 10:
            continue
        predicted = float(subset["prob"].mean())
        actual = float(subset["outcome"].mean())
        diff = abs(predicted - actual)
        max_miscalibration = max(max_miscalibration, diff)

    if max_miscalibration > 0.10:
        alerts.append(DriftAlert(
            "warning", "calibration", max_miscalibration, 0.0, 0.10,
            len(predictions),
            f"Calibration drift: max bin error {max_miscalibration:.1%} (threshold 10%)",
        ))

    return alerts
