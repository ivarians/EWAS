import bisect
import logging
import math
from typing import Dict, Optional, Union

import numpy as np
import pandas as pd

from config.settings import (
    DC_RHO,
    DECAY_RATE,
    ELO_BASE_RATING,
    ELO_FACTOR_DIVISOR,
    ELO_FACTOR_MAX,
    ELO_FACTOR_MIN,
    ELO_HOME_ADV,
    ELO_K,
    ELO_K_DECAY,
    EWMA_ASSUMED_DAYS,
    H2H_MIN_MATCHES,
    LA_ROLLING_WINDOW,
    MAX_GOALS,
    MIN_VENUE_MATCHES,
    NEGBINOM_PRIOR_R,
    ODDS_WEIGHT,
    PRIOR_STRENGTH,
    SHOTS_CONVERSION_RATE,
    WEIGHT_ELO,
    WEIGHT_FORM,
    WEIGHT_H2H,
    WEIGHT_MOMENTUM,
)
from src.analysis.fatigue import FatigueAnalyzer
from src.analysis.injuries import InjuryAnalyzer
from src.analysis.news import NewsAnalyzer
from src.analysis.statistics import StatisticsAnalyzer

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# ELO helpers
# ---------------------------------------------------------------------------

def _goal_margin_multiplier(gd: int) -> float:
    """Standard Elo-for-Soccer goal-margin multiplier."""
    if gd <= 1:
        return 1.0
    if gd == 2:
        return 1.5
    return (11 + gd) / 8.0


def build_elo_ratings(df: pd.DataFrame) -> Dict:
    """Walk-forward ELO with adaptive K and goal-margin weighting.

    Stores __sorted_keys__ for O(log N) lookup. Ratings keyed by match index.
    """
    teams = set(df["home_team"].unique()) | set(df["away_team"].unique())
    cur = {t: ELO_BASE_RATING for t in teams}
    sorted_keys: list = [-1]
    ratings: Dict = {-1: dict(cur)}

    for idx in range(len(df)):
        m = df.iloc[idx]
        h, a = m["home_team"], m["away_team"]
        hg, ag = int(m["home_goals"]), int(m["away_goals"])

        cur.setdefault(h, ELO_BASE_RATING)
        cur.setdefault(a, ELO_BASE_RATING)

        eh = 1.0 / (1.0 + 10 ** ((cur[a] - cur[h] - ELO_HOME_ADV) / 400.0))

        gd = abs(hg - ag)
        margin = _goal_margin_multiplier(gd)
        k = ELO_K * (1.0 + 1.0 / (1.0 + idx / ELO_K_DECAY)) * margin

        if hg > ag:
            cur[h] += k * (1.0 - eh)
            cur[a] += k * (0.0 - (1.0 - eh))
        elif hg < ag:
            cur[h] += k * (0.0 - eh)
            cur[a] += k * (1.0 - (1.0 - eh))
        else:
            cur[h] += k * (0.5 - eh)
            cur[a] += k * (0.5 - (1.0 - eh))

        ratings[idx] = dict(cur)
        sorted_keys.append(idx)

    ratings["__sorted_keys__"] = sorted_keys
    return ratings


def get_elo_rating(ratings: Dict, team, match_idx: int) -> float:
    sorted_keys = ratings.get("__sorted_keys__", [-1])
    pos = bisect.bisect_left(sorted_keys, match_idx) - 1
    if pos < 0 or pos >= len(sorted_keys):
        return ELO_BASE_RATING
    key = sorted_keys[pos]
    return ratings.get(key, {}).get(team, ELO_BASE_RATING)




# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------

def implied_probs(odds_h: float, odds_d: float, odds_a: float):
    if odds_h <= 0 or odds_d <= 0 or odds_a <= 0:
        raise ValueError(f"Odds must be positive, got {odds_h}/{odds_d}/{odds_a}")
    raw = [1.0 / odds_h, 1.0 / odds_d, 1.0 / odds_a]
    s = sum(raw)
    return [p / s for p in raw]


def gamma_mean(shape: float, rate: float) -> float:
    return shape / rate


# ---------------------------------------------------------------------------
# ScorePredictor
# ---------------------------------------------------------------------------

class ScorePredictor:
    def __init__(
        self,
        prior_strength: float = PRIOR_STRENGTH,
        odds_weight: float = ODDS_WEIGHT,
        dc_rho: float = DC_RHO,
        decay_rate: float = DECAY_RATE,
        use_zip: bool = True,
        use_negbinom: bool = True,
        # Factor weights (log-domain exponents; 1.0 = plain multiplicative)
        weight_elo: float = WEIGHT_ELO,
        weight_form: float = WEIGHT_FORM,
        weight_momentum: float = WEIGHT_MOMENTUM,
        weight_h2h: float = WEIGHT_H2H,
        # Per-factor on/off flags (for ablation study)
        use_elo: bool = True,
        use_form: bool = True,
        use_momentum: bool = True,
        use_h2h: bool = True,
        use_injuries: bool = True,
        use_news: bool = True,
        use_fatigue: bool = True,
        use_importance: bool = True,
    ):
        self.prior_strength = prior_strength
        self.odds_weight = odds_weight
        self.dc_rho = dc_rho
        self.decay_rate = decay_rate
        self.use_zip = use_zip
        self.use_negbinom = use_negbinom
        self.weight_elo = weight_elo
        self.weight_form = weight_form
        self.weight_momentum = weight_momentum
        self.weight_h2h = weight_h2h
        self.use_elo = use_elo
        self.use_form = use_form
        self.use_momentum = use_momentum
        self.use_h2h = use_h2h
        self.use_injuries = use_injuries
        self.use_news = use_news
        self.use_fatigue = use_fatigue
        self.use_importance = use_importance
        self.max_goals = MAX_GOALS

        self.injury_analyzer = InjuryAnalyzer()
        self.news_analyzer = NewsAnalyzer()
        self.stats_analyzer = StatisticsAnalyzer()
        self.fatigue_analyzer = FatigueAnalyzer()
        self._calibrator = None
        self._ensemble = None

    # -----------------------------------------------------------------------
    # Distributions
    # -----------------------------------------------------------------------

    def _poisson(self, k: int, lam: float) -> float:
        return (lam ** k) * math.exp(-lam) / math.factorial(k)

    def _negbinom(self, k: int, mu: float, r: float) -> float:
        if mu <= 0:
            return 1.0 if k == 0 else 0.0
        log_p = (
            math.lgamma(k + r) - math.lgamma(k + 1) - math.lgamma(r)
            + r * math.log(r / (r + mu))
            + k * math.log(mu / (r + mu))
        )
        return math.exp(log_p)

    def _estimate_dispersion(self, goals: np.ndarray) -> float:
        if len(goals) < 10:
            return NEGBINOM_PRIOR_R
        mu, var = float(goals.mean()), float(goals.var())
        if var <= mu or mu <= 0:
            return NEGBINOM_PRIOR_R
        return float(np.clip(mu ** 2 / (var - mu), 1.0, 100.0))

    def _zip_negbinom(self, k: int, mu: float, r: float, pi: float) -> float:
        if pi == 0:
            return self._negbinom(k, mu, r)
        if k == 0:
            return pi + (1.0 - pi) * self._negbinom(0, mu, r)
        return (1.0 - pi) * self._negbinom(k, mu, r)

    def _zip_poisson(self, k: int, lam: float, pi: float) -> float:
        if pi == 0:
            return self._poisson(k, lam)
        if k == 0:
            return pi + (1.0 - pi) * math.exp(-lam)
        return (1.0 - pi) * (lam ** k) * math.exp(-lam) / math.factorial(k)

    def _goal_pmf(self, k: int, lam: float, r: float, pi: float) -> float:
        if self.use_negbinom:
            return self._zip_negbinom(k, lam, r, pi)
        return self._zip_poisson(k, lam, pi)
    def _goal_pmf_vectorized(self, k_array: np.ndarray, lam: float, r: float, pi: float) -> np.ndarray:
        """Vectorized version of _goal_pmf for array of k values."""
        if self.use_zip:
            # ZIP model
            if self.use_negbinom:
                # ZIP-NegBinom
                if lam <= 0:
                    result = np.where(k_array == 0, 1.0, 0.0)
                    return result
                # Vectorized negative binomial
                log_p = (
                    np.array([math.lgamma(k + r) for k in k_array])
                    - np.array([math.lgamma(k + 1) for k in k_array])
                    - math.lgamma(r)
                    + r * math.log(r / (r + lam))
                    + k_array * math.log(lam / (r + lam))
                )
                nb_probs = np.exp(log_p)
                result = np.where(k_array == 0, pi + (1 - pi) * nb_probs, (1 - pi) * nb_probs)
                return result
            else:
                # ZIP-Poisson
                poisson_probs = np.exp(-lam) * (lam ** k_array) / np.array([math.factorial(int(k)) for k in k_array])
                result = np.where(k_array == 0, pi + (1 - pi) * poisson_probs, (1 - pi) * poisson_probs)
                return result
        elif self.use_negbinom and r > 0:
            # Negative Binomial (no ZIP)
            if lam <= 0:
                return np.where(k_array == 0, 1.0, 0.0)
            log_p = (
                np.array([math.lgamma(k + r) for k in k_array])
                - np.array([math.lgamma(k + 1) for k in k_array])
                - math.lgamma(r)
                + r * math.log(r / (r + lam))
                + k_array * math.log(lam / (r + lam))
            )
            return np.exp(log_p)
        else:
            # Poisson (no ZIP)
            result = np.exp(-lam) * (lam ** k_array) / np.array([math.factorial(int(k)) for k in k_array])
            return result


    def _estimate_zip_pi(self, goals: np.ndarray) -> float:
        if len(goals) < 10:
            return 0.0
        lam = float(goals.mean())
        if lam <= 0:
            return 0.0
        actual_zero = float((goals == 0).mean())
        expected_zero = math.exp(-lam)
        denom = 1.0 - expected_zero
        if denom < 1e-8:
            return 0.0
        return float(np.clip((actual_zero - expected_zero) / denom, 0.0, 0.5))

    def _dc_tau(self, i: int, j: int, hl: float, al_: float) -> float:
        if self.dc_rho == 0:
            return 1.0
        if i == 0 and j == 0:
            return max(0.3, 1.0 - self.dc_rho * hl * al_)
        if i == 0 and j == 1:
            return 1.0 + self.dc_rho * hl
        if i == 1 and j == 0:
            return 1.0 + self.dc_rho * al_
        if i == 1 and j == 1:
            return 1.0 + self.dc_rho
        return 1.0

    def _dc_tau_vectorized(self, i_grid: np.ndarray, j_grid: np.ndarray, lam_h: float, lam_a: float) -> np.ndarray:
        """Vectorized version of _dc_tau for grid of i,j values."""
        if self.dc_rho == 0:
            return np.ones_like(i_grid, dtype=float)

        tau = np.maximum(0.3, 1.0 - lam_h * lam_a * self.dc_rho)
        return np.where((i_grid == 0) & (j_grid == 0), tau,
               np.where((i_grid == 0) & (j_grid == 1), 1.0 + lam_h * self.dc_rho,
               np.where((i_grid == 1) & (j_grid == 0), 1.0 + lam_a * self.dc_rho,
               np.where((i_grid == 1) & (j_grid == 1), 1.0 + self.dc_rho, 1.0))))

    def _bayesian_rate(self, total_goals: float, n_matches: float, league_avg: float) -> float:
        shape = self.prior_strength + total_goals
        rate = self.prior_strength / league_avg + n_matches
        return gamma_mean(shape, rate)

    def _effective_goals(self, actual: float, shots: float, n: float,
                         xg: Optional[float] = None) -> float:
        if xg is not None and xg > 0:
            w = min(1.0, n / (n + self.prior_strength))
            return w * actual + (1.0 - w) * xg
        if shots == 0:
            return actual
        xg_est = shots * SHOTS_CONVERSION_RATE
        w = min(1.0, n / (n + self.prior_strength))
        return w * actual + (1.0 - w) * xg_est

    # -----------------------------------------------------------------------
    # Time-decay weights
    # -----------------------------------------------------------------------

    def _compute_weights(self, df: pd.DataFrame) -> Optional[np.ndarray]:
        if self.decay_rate == 0:
            return None
        for col in ("date", "Date", "match_date", "fixture_date"):
            if col in df.columns:
                try:
                    dates = pd.to_datetime(df[col])
                    days_ago = (dates.max() - dates).dt.days.fillna(0).values.astype(float)
                    return np.exp(-self.decay_rate * days_ago)
                except (ValueError, TypeError, KeyError):
                    pass
        # Fallback: index-based EWMA assuming EWMA_ASSUMED_DAYS between matches
        n = len(df)
        if n == 0:
            return None
        idx = np.arange(n, dtype=float)
        days_ago_approx = (n - 1 - idx) * EWMA_ASSUMED_DAYS
        return np.exp(-self.decay_rate * days_ago_approx)

    # -----------------------------------------------------------------------
    # League averages (rolling)
    # -----------------------------------------------------------------------

    def _league_avgs(self, df: pd.DataFrame) -> tuple:
        tail = df.tail(LA_ROLLING_WINDOW) if len(df) > LA_ROLLING_WINDOW else df
        return float(tail["home_goals"].mean()), float(tail["away_goals"].mean())

    # -----------------------------------------------------------------------
    # Data extraction (with optional weights and xG)
    # -----------------------------------------------------------------------

    def _team_goals_from_df(self, df: pd.DataFrame, team_id,
                            weights: Optional[np.ndarray] = None) -> tuple:
        hm = (df["home_team"] == team_id).values
        am = (df["away_team"] == team_id).values
        hg = df["home_goals"].values.astype(float)
        ag = df["away_goals"].values.astype(float)
        hs = df["home_shots"].values.astype(float)
        as_ = df["away_shots"].values.astype(float)
        has_xg = "xg_home" in df.columns
        xgh = df["xg_home"].values.astype(float) if has_xg else None
        xga = df["xg_away"].values.astype(float) if has_xg else None

        if weights is not None:
            hw, aw = weights[hm], weights[am]
            gs = float((hg[hm] * hw).sum() + (ag[am] * aw).sum())
            gc = float((ag[hm] * hw).sum() + (hg[am] * aw).sum())
            hst = float((hs[hm] * hw).sum() + (as_[am] * aw).sum())
            ast = float((as_[hm] * hw).sum() + (hs[am] * aw).sum())
            n = float(hw.sum() + aw.sum())
            xg = float((xgh[hm] * hw).sum() + (xga[am] * aw).sum()) if has_xg else None
        else:
            gs = float(hg[hm].sum() + ag[am].sum())
            gc = float(ag[hm].sum() + hg[am].sum())
            hst = float(hs[hm].sum() + as_[am].sum())
            ast = float(as_[hm].sum() + hs[am].sum())
            n = float((hm | am).sum())
            xg = float(xgh[hm].sum() + xga[am].sum()) if has_xg else None
        return gs, gc, hst, ast, n, xg

    def _team_venue_goals(self, df: pd.DataFrame, team_id, as_home: bool,
                          weights: Optional[np.ndarray] = None) -> tuple:
        hg = df["home_goals"].values.astype(float)
        ag = df["away_goals"].values.astype(float)
        hs = df["home_shots"].values.astype(float)
        as_ = df["away_shots"].values.astype(float)
        has_xg = "xg_home" in df.columns
        xgh = df["xg_home"].values.astype(float) if has_xg else None
        xga = df["xg_away"].values.astype(float) if has_xg else None

        if as_home:
            mask = (df["home_team"] == team_id).values
            g_s, g_c, shots = hg[mask], ag[mask], hs[mask]
            xg_vals = xgh[mask] if has_xg else None
        else:
            mask = (df["away_team"] == team_id).values
            g_s, g_c, shots = ag[mask], hg[mask], as_[mask]
            xg_vals = xga[mask] if has_xg else None

        n = int(mask.sum())
        if n < MIN_VENUE_MATCHES:
            return self._team_goals_from_df(df, team_id, weights)

        if weights is not None:
            w = weights[mask]
            gs, gc, sh = float((g_s * w).sum()), float((g_c * w).sum()), float((shots * w).sum())
            n_eff = float(w.sum())
            xg = float((xg_vals * w).sum()) if xg_vals is not None else None
        else:
            gs, gc, sh, n_eff = float(g_s.sum()), float(g_c.sum()), float(shots.sum()), float(n)
            xg = float(xg_vals.sum()) if xg_vals is not None else None
        return gs, gc, sh, 0.0, n_eff, xg

    # -----------------------------------------------------------------------
    # H2H, importance, table
    # -----------------------------------------------------------------------

    def _h2h_factor(self, df: pd.DataFrame, home_id, away_id) -> float:
        h2h = df[
            ((df["home_team"] == home_id) & (df["away_team"] == away_id)) |
            ((df["home_team"] == away_id) & (df["away_team"] == home_id))
        ]
        if len(h2h) < H2H_MIN_MATCHES:
            return 1.0
        hw = int((
            ((h2h["home_team"] == home_id) & (h2h["home_goals"] > h2h["away_goals"])) |
            ((h2h["away_team"] == home_id) & (h2h["away_goals"] > h2h["home_goals"]))
        ).sum())
        return 0.90 + 0.20 * (hw / len(h2h))

    def _table_position(self, df: pd.DataFrame, team_id) -> tuple:
        """Return (position, num_teams) for team_id in the league table.

        Uses an incremental cache keyed by len(df): the table is built once
        for a given slice size and reused for all teams in that slice.
        During backtest, df grows by one row per iteration, so the cache is
        invalidated naturally (different len).  Within a single predict()
        call, _importance_factor is called for both home and away teams on
        the same df — the cache avoids recomputing the table twice.
        """
        if len(df) < 5:
            return None, None

        cache_key = len(df)
        if cache_key == getattr(self, '_table_cache_key', None):
            sorted_t, n_teams = self._table_cache
        else:
            teams = list(set(df["home_team"].unique()) | set(df["away_team"].unique()))
            pts = {t: 0 for t in teams}
            for _, m in df[["home_team", "away_team", "home_goals", "away_goals"]].iterrows():
                h, a, hg, ag = m["home_team"], m["away_team"], m["home_goals"], m["away_goals"]
                if hg > ag:
                    pts[h] += 3
                elif hg < ag:
                    pts[a] += 3
                else:
                    pts[h] += 1
                    pts[a] += 1
            sorted_t = sorted(teams, key=lambda t: -pts.get(t, 0))
            n_teams = len(teams)
            self._table_cache = (sorted_t, n_teams)
            self._table_cache_key = cache_key

        pos = sorted_t.index(team_id) + 1 if team_id in sorted_t else None
        return pos, n_teams

    def _importance_factor(self, df: pd.DataFrame, team_id) -> float:
        pos, n = self._table_position(df, team_id)
        if pos is None or n is None or n < 4:
            return 1.0
        rel = pos / n
        if rel >= 0.85:
            return 1.08
        if rel <= 0.25:
            return 1.04
        return 1.0

    # -----------------------------------------------------------------------
    # Odds blending (entropy-weighted)
    # -----------------------------------------------------------------------

    def _blend_with_odds(self, model: np.ndarray, home_odds: float,
                         draw_odds: float, away_odds: float) -> np.ndarray:
        """Entropy-weighted blend: confident market → more weight on market."""
        ip = np.array(implied_probs(home_odds, draw_odds, away_odds))
        entropy = float(-np.sum(ip * np.log(ip + 1e-10)))
        max_entropy = math.log(3)
        market_confidence = 1.0 - entropy / max_entropy   # 0 (uncertain) → 1 (certain)
        # Dynamic weight: base odds_weight scaled by market confidence
        dyn_weight = self.odds_weight * (0.5 + 0.5 * market_confidence)
        blended = (1.0 - dyn_weight) * model + dyn_weight * ip
        total = blended.sum()
        return blended / total if total > 0 else model

    # -----------------------------------------------------------------------
    # Main predict
    # -----------------------------------------------------------------------

    def predict(
        self,
        historical_matches: pd.DataFrame,
        home_team_id,
        away_team_id,
        home_injuries: Optional[Dict] = None,
        away_injuries: Optional[Dict] = None,
        home_news_sentiment: Optional[Dict] = None,
        away_news_sentiment: Optional[Dict] = None,
        home_odds: Optional[float] = None,
        draw_odds: Optional[float] = None,
        away_odds: Optional[float] = None,
        elo_ratings: Optional[Dict] = None,
        match_idx: Optional[int] = None,
        home_importance: Optional[float] = None,
        away_importance: Optional[float] = None,
        referee_factor: float = 1.0,
        match_date: Optional[Union[str, pd.Timestamp]] = None,
    ) -> Dict:
        if home_injuries is None:
            home_injuries = {"impact_score": 0}
        if away_injuries is None:
            away_injuries = {"impact_score": 0}
        if home_news_sentiment is None:
            home_news_sentiment = {"sentiment": "neutral", "confidence": 0.5}
        if away_news_sentiment is None:
            away_news_sentiment = {"sentiment": "neutral", "confidence": 0.5}

        weights = self._compute_weights(historical_matches)

        h_gs, h_gc, h_hst, _, n_h, h_xg = self._team_venue_goals(
            historical_matches, home_team_id, as_home=True, weights=weights)
        a_gs, a_gc, a_hst, _, n_a, a_xg = self._team_venue_goals(
            historical_matches, away_team_id, as_home=False, weights=weights)

        if n_h == 0 or n_a == 0:
            logger.warning("No history for '%s' or '%s'", home_team_id, away_team_id)
            return {
                "home_goals": 0, "away_goals": 0,
                "probability": 0.0, "home_lambda": 0.0, "away_lambda": 0.0,
                "expected_home": 0.0, "expected_away": 0.0,
                "prob_home_win": 0.0, "prob_draw": 0.0, "prob_away_win": 0.0,
                "prob_matrix": np.zeros((1, 1)),
            }

        la_h, la_a = self._league_avgs(historical_matches)
        la_h, la_a = max(la_h, 0.01), max(la_a, 0.01)

        # Dispersion + ZIP
        hm_mask = (historical_matches["home_team"] == home_team_id).values
        am_mask = (historical_matches["away_team"] == away_team_id).values
        home_scored_hist = historical_matches["home_goals"].values[hm_mask].astype(float)
        away_scored_hist = historical_matches["away_goals"].values[am_mask].astype(float)
        r_h = self._estimate_dispersion(home_scored_hist)
        r_a = self._estimate_dispersion(away_scored_hist)
        pi_h = self._estimate_zip_pi(home_scored_hist) if self.use_zip else 0.0
        pi_a = self._estimate_zip_pi(away_scored_hist) if self.use_zip else 0.0

        eff_h_gs = self._effective_goals(h_gs, h_hst, n_h, h_xg)
        eff_a_gs = self._effective_goals(a_gs, a_hst, n_a, a_xg)

        ha = self._bayesian_rate(eff_h_gs, n_h, la_h) / la_h
        aa = self._bayesian_rate(eff_a_gs, n_a, la_a) / la_a
        ad = self._bayesian_rate(a_gc, n_a, la_h) / la_h
        hd = self._bayesian_rate(h_gc, n_h, la_a) / la_a

        # Injuries / news
        inj_h = self.injury_analyzer.calculate_injury_impact(home_injuries) if self.use_injuries else 1.0
        inj_a = self.injury_analyzer.calculate_injury_impact(away_injuries) if self.use_injuries else 1.0
        news_h = self.news_analyzer.get_morale_impact(home_news_sentiment) if self.use_news else 1.0
        news_a = self.news_analyzer.get_morale_impact(away_news_sentiment) if self.use_news else 1.0

        # Form + Momentum
        home_tm = historical_matches[
            (historical_matches["home_team"] == home_team_id) |
            (historical_matches["away_team"] == home_team_id)
        ]
        away_tm = historical_matches[
            (historical_matches["home_team"] == away_team_id) |
            (historical_matches["away_team"] == away_team_id)
        ]
        form_h = (0.90 + 0.20 * self.stats_analyzer.calculate_form(home_tm, home_team_id)
                  if self.use_form else 1.0)
        form_a = (0.90 + 0.20 * self.stats_analyzer.calculate_form(away_tm, away_team_id)
                  if self.use_form else 1.0)

        if self.use_momentum:
            mom_h = self.stats_analyzer.calculate_momentum(home_tm, home_team_id)
            mom_a = self.stats_analyzer.calculate_momentum(away_tm, away_team_id)
            # Normalised momentum ∈ [-1,1] → factor ∈ [0.95, 1.05]
            mom_factor_h = float(np.clip(1.0 + 0.05 * mom_h, 0.95, 1.05))
            mom_factor_a = float(np.clip(1.0 + 0.05 * mom_a, 0.95, 1.05))
        else:
            mom_factor_h = mom_factor_a = 1.0

        # H2H
        h2h = self._h2h_factor(historical_matches, home_team_id, away_team_id) if self.use_h2h else 1.0

        # Match importance
        if self.use_importance:
            if home_importance is None:
                home_importance = self._importance_factor(historical_matches, home_team_id)
            if away_importance is None:
                away_importance = self._importance_factor(historical_matches, away_team_id)
        else:
            home_importance = away_importance = 1.0

        # ELO
        if self.use_elo and elo_ratings is not None and match_idx is not None:
                he = get_elo_rating(elo_ratings, home_team_id, match_idx)
                ae = get_elo_rating(elo_ratings, away_team_id, match_idx)
                elo_factor = float(np.clip(1.0 + (he - ae) / ELO_FACTOR_DIVISOR,
                                           ELO_FACTOR_MIN, ELO_FACTOR_MAX))
        else:
            elo_factor = 1.0

        # Fatigue: tired team scores less AND defends worse
        if self.use_fatigue and match_date is not None:
            fatigue_h = self.fatigue_analyzer.compute_factor(
                historical_matches, home_team_id, match_date)
            fatigue_a = self.fatigue_analyzer.compute_factor(
                historical_matches, away_team_id, match_date)
        else:
            fatigue_h = fatigue_a = 1.0

        # Weighted factors (log-domain): factor ** weight. weight=1 → unchanged.
        # ELO and form/momentum overlap, so weights let Optuna shrink the redundant
        # signal instead of compounding it multiplicatively.
        w_elo_h = elo_factor ** self.weight_elo
        w_form_h = form_h ** self.weight_form
        w_form_a = form_a ** self.weight_form
        w_mom_h = mom_factor_h ** self.weight_momentum
        w_mom_a = mom_factor_a ** self.weight_momentum
        w_h2h = h2h ** self.weight_h2h

        home_lambda = (ha * ad * la_h
                       * inj_h * news_h * w_elo_h
                       * w_form_h * w_mom_h * w_h2h
                       * home_importance * referee_factor
                       * fatigue_h)   # tired home team scores less
        away_lambda = (aa * hd * la_a
                       * inj_a * news_a / w_elo_h
                       * w_form_a * w_mom_a / w_h2h
                       * away_importance * referee_factor
                       * fatigue_a)   # tired away team scores less

        logger.debug(
            "λ home=%.3f away=%.3f [elo=%.3f form=(%.2f,%.2f) mom=(%.2f,%.2f) "
            "h2h=%.3f fat=(%.3f,%.3f)]",
            home_lambda, away_lambda, elo_factor, form_h, form_a,
            mom_factor_h, mom_factor_a, h2h, fatigue_h, fatigue_a,
        )

        # Probability matrix (vectorized)
        goals = np.arange(self.max_goals + 1)
        home_probs = self._goal_pmf_vectorized(goals, home_lambda, r_h, pi_h)
        away_probs = self._goal_pmf_vectorized(goals, away_lambda, r_a, pi_a)
        prob_matrix = np.outer(home_probs, away_probs)

        # Vectorized DC correction
        i_grid, j_grid = np.meshgrid(range(min(2, self.max_goals + 1)),
                                      range(min(2, self.max_goals + 1)), indexing='ij')
        tau_matrix = self._dc_tau_vectorized(i_grid, j_grid, home_lambda, away_lambda)
        prob_matrix[:tau_matrix.shape[0], :tau_matrix.shape[1]] *= tau_matrix

        total_mass = prob_matrix.sum()
        if total_mass > 0:
            prob_matrix /= total_mass

        best_idx = np.unravel_index(prob_matrix.argmax(), prob_matrix.shape)
        best_home, best_away = int(best_idx[0]), int(best_idx[1])
        best_prob = float(prob_matrix[best_home, best_away])

        i_idx, j_idx = np.meshgrid(goals, goals, indexing="ij")
        prob_home_win = float(prob_matrix[i_idx > j_idx].sum())
        prob_draw = float(np.trace(prob_matrix))
        prob_away_win = float(prob_matrix[i_idx < j_idx].sum())
        expected_home = float((i_idx * prob_matrix).sum())
        expected_away = float((j_idx * prob_matrix).sum())
        total_prob = prob_home_win + prob_draw + prob_away_win

        if home_odds and draw_odds and away_odds and home_odds > 0 and draw_odds > 0 and away_odds > 0:
            try:
                model_p = np.array([prob_home_win, prob_draw, prob_away_win]) / total_prob
                blended = self._blend_with_odds(model_p, home_odds, draw_odds, away_odds)
                prob_home_win, prob_draw, prob_away_win = float(blended[0]), float(blended[1]), float(blended[2])
                total_prob = prob_home_win + prob_draw + prob_away_win
            except (ZeroDivisionError, ValueError) as e:
                logger.warning("Odds blending failed: %s", e)

        result_probs = {
            "prob_home_win": prob_home_win / total_prob if total_prob > 0 else 0.0,
            "prob_draw": prob_draw / total_prob if total_prob > 0 else 0.0,
            "prob_away_win": prob_away_win / total_prob if total_prob > 0 else 0.0,
        }

        if self._calibrator is not None:
            result_probs = self._calibrator.transform(result_probs)

        if self._ensemble is not None:
            elo_h = (get_elo_rating(elo_ratings, home_team_id, match_idx)
                     if elo_ratings and match_idx is not None else ELO_BASE_RATING)
            elo_a = (get_elo_rating(elo_ratings, away_team_id, match_idx)
                     if elo_ratings and match_idx is not None else ELO_BASE_RATING)
            features = self._ensemble.build_features(
                home_lambda, away_lambda, elo_h, elo_a,
                form_h, form_a, h2h, result_probs,
            )
            result_probs = self._ensemble.predict_proba(features, result_probs)

        # Guard against unnormalised output from any calibrator/ensemble/transform.
        total = sum(result_probs.values())
        if total > 0:
            result_probs = {k: v / total for k, v in result_probs.items()}

        return {
            "home_goals": best_home,
            "away_goals": best_away,
            "probability": best_prob,
            "home_lambda": home_lambda,
            "away_lambda": away_lambda,
            "expected_home": expected_home,
            "expected_away": expected_away,
            **result_probs,
            "prob_matrix": prob_matrix,
            # diagnostic fields
            "_fatigue_h": fatigue_h,
            "_fatigue_a": fatigue_a,
            "_momentum_h": mom_factor_h,
            "_momentum_a": mom_factor_a,
        }

    def set_calibrator(self, calibrator) -> None:
        self._calibrator = calibrator

    def set_ensemble(self, ensemble) -> None:
        self._ensemble = ensemble

