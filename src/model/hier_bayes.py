"""Dixon-Coles (1997) attack/defense model fit via MLE.

Replaces heuristic factor-multiplication with parameters estimated from data.
All five parameter groups — baseline rate, home advantage, per-team attack,
per-team defense, and low-score correction — are optimised jointly by
maximising the weighted Poisson log-likelihood.

Hierarchical shrinkage (ridge penalty) prevents overfitting for teams with
few matches.  Time decay weights recent matches more, following the
original Dixon-Coles paper.

Supports xG as target (quasi-Poisson likelihood) for reduced variance.

Uncertainty is quantified via the Fisher Information diagonal: parameter
variances are approximated as 1/I(θ), and samples are drawn independently
(conservative — ignores cross-team correlations).
"""

import logging
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import gammaln

logger = logging.getLogger(__name__)


class DixonColesModel:
    """Dixon-Coles attack/defense model with MLE estimation.

    Parameters (all estimated from data):
        mu    — baseline log-scoring rate
        gamma — home advantage
        alpha — attack strength per team (hierarchical shrinkage)
        beta  — defense strength per team (hierarchical shrinkage)
        rho   — low-score correction (estimated, not hardcoded)
    """

    def __init__(self, shrinkage: float = 0.1, decay_rate: float = 0.003):
        self.shrinkage = shrinkage
        self.decay_rate = decay_rate
        self._fitted = False
        self._team_index: Dict[str, int] = {}
        self._n_teams: int = 0
        self._params: Optional[np.ndarray] = None
        self._fi_diag: Optional[np.ndarray] = None
        self._mu: float = 0.0
        self._gamma: float = 0.0
        self._rho: float = 0.0
        self._alpha: Optional[np.ndarray] = None
        self._beta: Optional[np.ndarray] = None
        self._use_rho: bool = True

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------

    def _build_team_index(self, matches: pd.DataFrame) -> None:
        teams = sorted(set(matches["home_team"].unique()) | set(matches["away_team"].unique()))
        self._team_index = {t: i for i, t in enumerate(teams)}
        self._n_teams = len(teams)

    def _compute_weights(self, matches: pd.DataFrame) -> np.ndarray:
        if self.decay_rate == 0 or "date" not in matches.columns:
            return np.ones(len(matches))
        dates = pd.to_datetime(matches["date"])
        days_ago = (dates.max() - dates).dt.days.fillna(0).values.astype(float)
        return np.exp(-self.decay_rate * days_ago)

    # ------------------------------------------------------------------
    # Parameter packing
    # ------------------------------------------------------------------

    def _unpack(self, theta: np.ndarray):
        mu = theta[0]
        gamma = theta[1]
        rho = theta[2]
        alpha = theta[3 : 3 + self._n_teams]
        beta = theta[3 + self._n_teams : 3 + 2 * self._n_teams]
        return mu, gamma, rho, alpha, beta

    def _lambdas(self, theta, home_idx, away_idx):
        mu, gamma, _, alpha, beta = self._unpack(theta)
        log_lh = np.clip(mu + alpha[home_idx] + beta[away_idx] + gamma, -5, 5)
        log_la = np.clip(mu + alpha[away_idx] + beta[home_idx], -5, 5)
        return np.exp(log_lh), np.exp(log_la)

    # ------------------------------------------------------------------
    # Dixon-Coles tau correction
    # ------------------------------------------------------------------

    @staticmethod
    def _dc_tau(x, y, lh, la, rho):
        tau = np.ones(len(x))
        m00 = (x == 0) & (y == 0)
        m01 = (x == 0) & (y == 1)
        m10 = (x == 1) & (y == 0)
        m11 = (x == 1) & (y == 1)
        tau[m00] = 1.0 - lh[m00] * la[m00] * rho
        tau[m01] = 1.0 + lh[m01] * rho
        tau[m10] = 1.0 + la[m10] * rho
        tau[m11] = 1.0 - rho
        return np.maximum(tau, 1e-10)

    # ------------------------------------------------------------------
    # Objective
    # ------------------------------------------------------------------

    def _neg_log_likelihood(self, theta, home_idx, away_idx, gh, ga, weights, use_rho):
        lh, la = self._lambdas(theta, home_idx, away_idx)
        _, _, rho, alpha, beta = self._unpack(theta)

        log_p_h = gh * np.log(lh + 1e-10) - lh - gammaln(gh + 1)
        log_p_a = ga * np.log(la + 1e-10) - la - gammaln(ga + 1)

        if use_rho:
            tau = self._dc_tau(gh, ga, lh, la, rho)
            log_p = log_p_h + log_p_a + np.log(tau + 1e-10)
        else:
            log_p = log_p_h + log_p_a

        ll = np.sum(weights * log_p)
        ll -= self.shrinkage * (np.sum(alpha ** 2) + np.sum(beta ** 2))
        return -ll

    # ------------------------------------------------------------------
    # Fit
    # ------------------------------------------------------------------

    def fit(self, matches: pd.DataFrame, target: str = "goals") -> "DixonColesModel":
        if len(matches) < 5:
            raise ValueError(f"Need >= 5 matches, got {len(matches)}")

        self._build_team_index(matches)
        use_xg = target == "xg" and "xg_home" in matches.columns
        use_rho = not use_xg

        if use_xg:
            gh = matches["xg_home"].values.astype(float)
            ga = matches["xg_away"].values.astype(float)
        else:
            gh = matches["home_goals"].values.astype(float)
            ga = matches["away_goals"].values.astype(float)

        home_idx = matches["home_team"].map(self._team_index).values.astype(int)
        away_idx = matches["away_team"].map(self._team_index).values.astype(int)
        weights = self._compute_weights(matches)

        n_params = 3 + 2 * self._n_teams
        mean_g = max(float(np.mean(gh + ga)) / 2, 0.1)
        x0 = np.zeros(n_params)
        x0[0] = np.log(mean_g)
        x0[1] = 0.2
        x0[2] = -0.1 if use_rho else 0.0

        bounds = [(-5, 5), (-2, 2), (-1, 1)] + [(-3, 3)] * (2 * self._n_teams)

        result = minimize(
            self._neg_log_likelihood,
            x0,
            args=(home_idx, away_idx, gh, ga, weights, use_rho),
            method="L-BFGS-B",
            bounds=bounds,
        )

        self._params = result.x
        mu, gamma, rho, alpha, beta = self._unpack(self._params)
        if not result.success:
            logger.warning("DixonColes MLE optimization failed: %s", result.message)
            # Continue with best-effort parameters rather than crashing
        self._mu = float(mu)
        self._gamma = float(gamma)
        self._rho = float(rho) if use_rho else 0.0
        self._alpha = alpha.copy()
        self._beta = beta.copy()
        self._fitted = True
        self._use_rho = use_rho

        self._compute_fisher_info(home_idx, away_idx, weights)

        logger.info(
            "DixonColes MLE: mu=%.3f gamma=%.3f rho=%.3f teams=%d matches=%d target=%s",
            self._mu, self._gamma, self._rho, self._n_teams, len(matches), target,
        )
        return self

    # ------------------------------------------------------------------
    # Fisher Information (diagonal) for uncertainty
    # ------------------------------------------------------------------

    def _compute_fisher_info(self, home_idx, away_idx, weights):
        lh, la = self._lambdas(self._params, home_idx, away_idx)
        n = self._n_teams
        fi = np.zeros(3 + 2 * n)

        fi[0] = np.sum(weights * (lh + la))
        fi[1] = np.sum(weights * lh)
        fi[2] = max(len(home_idx) * 0.1, 1.0)

        fi[3 : 3 + n] = (
            np.bincount(home_idx, weights=weights * lh, minlength=n)
            + np.bincount(away_idx, weights=weights * la, minlength=n)
        )
        fi[3 + n : 3 + 2 * n] = (
            np.bincount(away_idx, weights=weights * lh, minlength=n)
            + np.bincount(home_idx, weights=weights * la, minlength=n)
        )
        self._fi_diag = np.maximum(fi, 1e-6)

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------

    def predict_params(self, home_team: str, away_team: str) -> Tuple[float, float]:
        if not self._fitted:
            raise RuntimeError("Model not fitted")
        h_idx = self._team_index.get(home_team)
        a_idx = self._team_index.get(away_team)
        if h_idx is None or a_idx is None:
            logger.warning("Unknown team: %s or %s — using baseline", home_team, away_team)
            return float(np.exp(self._mu + self._gamma)), float(np.exp(self._mu))
        lh, la = self._lambdas(self._params, np.array([h_idx]), np.array([a_idx]))
        return float(lh[0]), float(la[0])

    def sample_params(self, home_team: str, away_team: str, n_samples: int = 1000,
                      rng: Optional[np.random.Generator] = None) -> Dict:
        if not self._fitted:
            raise RuntimeError("Model not fitted")
        r = rng or np.random.default_rng()
        h_idx = self._team_index.get(home_team)
        a_idx = self._team_index.get(away_team)
        if h_idx is None or a_idx is None:
            lh, la = self.predict_params(home_team, away_team)
            return {
                "lambda_home": np.full(n_samples, lh),
                "lambda_away": np.full(n_samples, la),
            }

        var = 1.0 / self._fi_diag
        sd = np.sqrt(var)
        n = self._n_teams

        mu_s = self._mu + r.standard_normal(n_samples) * sd[0]
        gamma_s = self._gamma + r.standard_normal(n_samples) * sd[1]
        alpha_h = self._alpha[h_idx] + r.standard_normal(n_samples) * sd[3 + h_idx]
        alpha_a = self._alpha[a_idx] + r.standard_normal(n_samples) * sd[3 + a_idx]
        beta_h = self._beta[h_idx] + r.standard_normal(n_samples) * sd[3 + n + h_idx]
        beta_a = self._beta[a_idx] + r.standard_normal(n_samples) * sd[3 + n + a_idx]

        log_lh = np.clip(mu_s + alpha_h + beta_a + gamma_s, -5, 5)
        log_la = np.clip(mu_s + alpha_a + beta_h, -5, 5)
        return {"lambda_home": np.exp(log_lh), "lambda_away": np.exp(log_la)}

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path) -> None:
        path = Path(path)
        np.savez(
            path,
            params=self._params,
            fi_diag=self._fi_diag,
            team_keys=np.array(list(self._team_index.keys())),
            team_values=np.array(list(self._team_index.values())),
            mu=self._mu,
            gamma=self._gamma,
            rho=self._rho,
            alpha=self._alpha,
            beta=self._beta,
            shrinkage=self.shrinkage,
            decay_rate=self.decay_rate,
            use_rho=self._use_rho,
            fitted=self._fitted,
        )
        logger.info("DixonColes model saved to %s", path)

    def load(self, path) -> bool:
        path = Path(path)
        if not path.exists():
            return False
        data = np.load(path, allow_pickle=False)
        self._params = data["params"]
        self._fi_diag = data["fi_diag"]
        keys = [str(k) for k in data["team_keys"]]
        values = [int(v) for v in data["team_values"]]
        self._team_index = dict(zip(keys, values))
        self._n_teams = len(self._team_index)
        self._mu = float(data["mu"])
        self._gamma = float(data["gamma"])
        self._rho = float(data["rho"])
        self._alpha = data["alpha"]
        self._beta = data["beta"]
        self.shrinkage = float(data["shrinkage"])
        self.decay_rate = float(data["decay_rate"])
        self._use_rho = bool(data["use_rho"])
        self._fitted = bool(data["fitted"])
        logger.info("DixonColes model loaded from %s", path)
        return self._fitted

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def fitted(self) -> bool:
        return self._fitted

    @property
    def rho(self) -> float:
        return self._rho

    @property
    def mu(self) -> float:
        return self._mu

    @property
    def gamma(self) -> float:
        return self._gamma

    @property
    def alpha(self) -> Optional[np.ndarray]:
        return self._alpha

    @property
    def beta(self) -> Optional[np.ndarray]:
        return self._beta

    @property
    def team_index(self) -> Dict[str, int]:
        return self._team_index


# ---------------------------------------------------------------------------
# Multi-League Hierarchical Dixon-Coles
# ---------------------------------------------------------------------------


class MultiLeagueDixonColes(DixonColesModel):
    """Dixon-Coles with hierarchical pooling across leagues.

    Teams are nested within leagues:
        α_league[l] ~ Normal(0, σ_league)      — league-level attack/defense
        α_team[t]   ~ Normal(α_league[l_t], σ_team)  — team deviates from league

    Shrinkage is asymmetric: a team with 3 matches in a well-known league
    is pulled toward the league mean, not the global mean.  This allows
    cross-league predictions (cup matches, promotion/relegation) without
    losing league-specific calibration.

    The team_shrinkage and league_shrinkage parameters control how strongly
    teams/leagues are pulled toward their parents.
    """

    def __init__(
        self,
        team_shrinkage: float = 0.1,
        league_shrinkage: float = 0.05,
        decay_rate: float = 0.003,
    ):
        super().__init__(shrinkage=team_shrinkage, decay_rate=decay_rate)
        self.team_shrinkage = team_shrinkage
        self.league_shrinkage = league_shrinkage
        self._league_index: Dict[str, int] = {}
        self._n_leagues: int = 0
        self._team_league: Optional[np.ndarray] = None
        self._league_alpha: Optional[np.ndarray] = None
        self._league_beta: Optional[np.ndarray] = None

    def _build_team_index(self, matches: pd.DataFrame) -> None:
        super()._build_team_index(matches)

        if "league" not in matches.columns:
            self._league_index = {"default": 0}
            self._n_leagues = 1
            self._team_league = np.zeros(self._n_teams, dtype=int)
            return

        leagues = sorted(matches["league"].unique())
        self._league_index = {lg: i for i, lg in enumerate(leagues)}
        self._n_leagues = len(leagues)

        team_league = np.zeros(self._n_teams, dtype=int)
        for _, m in matches.iterrows():
            h_idx = self._team_index.get(m["home_team"])
            a_idx = self._team_index.get(m["away_team"])
            l_idx = self._league_index.get(m["league"], 0)
            if h_idx is not None:
                team_league[h_idx] = l_idx
            if a_idx is not None:
                team_league[a_idx] = l_idx
        self._team_league = team_league

    def _unpack(self, theta: np.ndarray):
        mu = theta[0]
        gamma = theta[1]
        rho = theta[2]
        n = self._n_teams
        n_l = self._n_leagues

        league_alpha = theta[3 : 3 + n_l]
        league_beta = theta[3 + n_l : 3 + 2 * n_l]
        alpha = theta[3 + 2 * n_l : 3 + 2 * n_l + n]
        beta = theta[3 + 2 * n_l + n : 3 + 2 * n_l + 2 * n]

        return mu, gamma, rho, alpha, beta, league_alpha, league_beta

    def _lambdas(self, theta, home_idx, away_idx):
        mu, gamma, _, alpha, beta, _, _ = self._unpack(theta)
        log_lh = np.clip(mu + alpha[home_idx] + beta[away_idx] + gamma, -5, 5)
        log_la = np.clip(mu + alpha[away_idx] + beta[home_idx], -5, 5)
        return np.exp(log_lh), np.exp(log_la)

    def _neg_log_likelihood(self, theta, home_idx, away_idx, gh, ga, weights, use_rho):
        lh, la = self._lambdas(theta, home_idx, away_idx)
        _, _, rho, alpha, beta, league_alpha, league_beta = self._unpack(theta)

        log_p_h = gh * np.log(lh + 1e-10) - lh - gammaln(gh + 1)
        log_p_a = ga * np.log(la + 1e-10) - la - gammaln(ga + 1)

        if use_rho:
            tau = self._dc_tau(gh, ga, lh, la, rho)
            log_p = log_p_h + log_p_a + np.log(tau + 1e-10)
        else:
            log_p = log_p_h + log_p_a

        ll = np.sum(weights * log_p)

        # Hierarchical penalties:
        # Teams → league mean, leagues → 0 (global)
        team_alpha_dev = alpha - league_alpha[self._team_league]
        team_beta_dev = beta - league_beta[self._team_league]
        ll -= self.team_shrinkage * (np.sum(team_alpha_dev ** 2) + np.sum(team_beta_dev ** 2))
        ll -= self.league_shrinkage * (np.sum(league_alpha ** 2) + np.sum(league_beta ** 2))

        return -ll

    def fit(self, matches: pd.DataFrame, target: str = "goals") -> "MultiLeagueDixonColes":
        if len(matches) < 5:
            raise ValueError(f"Need >= 5 matches, got {len(matches)}")

        self._build_team_index(matches)
        use_xg = target == "xg" and "xg_home" in matches.columns
        use_rho = not use_xg

        if use_xg:
            gh = matches["xg_home"].values.astype(float)
            ga = matches["xg_away"].values.astype(float)
        else:
            gh = matches["home_goals"].values.astype(float)
            ga = matches["away_goals"].values.astype(float)

        home_idx = matches["home_team"].map(self._team_index).values.astype(int)
        away_idx = matches["away_team"].map(self._team_index).values.astype(int)
        weights = self._compute_weights(matches)

        n = self._n_teams
        n_l = self._n_leagues
        n_params = 3 + 2 * n_l + 2 * n
        mean_g = max(float(np.mean(gh + ga)) / 2, 0.1)
        x0 = np.zeros(n_params)
        x0[0] = np.log(mean_g)
        x0[1] = 0.2
        x0[2] = -0.1 if use_rho else 0.0

        bounds = (
            [(-5, 5), (-2, 2), (-1, 1)]
            + [(-2, 2)] * (2 * n_l)
            + [(-3, 3)] * (2 * n)
        )

        result = minimize(
            self._neg_log_likelihood,
            x0,
            args=(home_idx, away_idx, gh, ga, weights, use_rho),
            method="L-BFGS-B",
            bounds=bounds,
        )
        if not result.success:
            logger.warning("MultiLeague DixonColes MLE optimization failed: %s", result.message)
            # Continue with best-effort parameters rather than crashing

        self._params = result.x
        mu, gamma, rho, alpha, beta, league_alpha, league_beta = self._unpack(self._params)
        self._mu = float(mu)
        self._gamma = float(gamma)
        self._rho = float(rho) if use_rho else 0.0
        self._alpha = alpha.copy()
        self._beta = beta.copy()
        self._league_alpha = league_alpha.copy()
        self._league_beta = league_beta.copy()
        self._fitted = True
        self._use_rho = use_rho

        self._compute_fisher_info(home_idx, away_idx, weights)

        logger.info(
            "MultiLeague DixonColes MLE: mu=%.3f gamma=%.3f rho=%.3f "
            "leagues=%d teams=%d matches=%d target=%s",
            self._mu, self._gamma, self._rho,
            self._n_leagues, self._n_teams, len(matches), target,
        )
        return self

    def predict_params(self, home_team: str, away_team: str) -> Tuple[float, float]:
        if not self._fitted:
            raise RuntimeError("Model not fitted")
        h_idx = self._team_index.get(home_team)
        a_idx = self._team_index.get(away_team)
        if h_idx is None or a_idx is None:
            logger.warning("Unknown team: %s or %s — using baseline", home_team, away_team)
            return float(np.exp(self._mu + self._gamma)), float(np.exp(self._mu))
        lh, la = self._lambdas(self._params, np.array([h_idx]), np.array([a_idx]))
        return float(lh[0]), float(la[0])

    def sample_params(self, home_team: str, away_team: str, n_samples: int = 1000,
                      rng: Optional[np.random.Generator] = None) -> Dict:
        """Override: use the multi-league FI layout for sampling.

        Layout: [mu, gamma, rho, league_alpha(l), league_beta(l), alpha(n), beta(n)]
        Team alpha is at offset 3 + 2*n_l + h_idx, not 3 + h_idx.
        """
        if not self._fitted:
            raise RuntimeError("Model not fitted")
        r = rng or np.random.default_rng()
        h_idx = self._team_index.get(home_team)
        a_idx = self._team_index.get(away_team)
        if h_idx is None or a_idx is None:
            lh, la = self.predict_params(home_team, away_team)
            return {
                "lambda_home": np.full(n_samples, lh),
                "lambda_away": np.full(n_samples, la),
            }

        var = 1.0 / self._fi_diag
        sd = np.sqrt(var)
        n = self._n_teams
        n_l = self._n_leagues
        offset = 3 + 2 * n_l  # team params start here

        mu_s = self._mu + r.standard_normal(n_samples) * sd[0]
        gamma_s = self._gamma + r.standard_normal(n_samples) * sd[1]
        alpha_h = self._alpha[h_idx] + r.standard_normal(n_samples) * sd[offset + h_idx]
        alpha_a = self._alpha[a_idx] + r.standard_normal(n_samples) * sd[offset + a_idx]
        beta_h = self._beta[h_idx] + r.standard_normal(n_samples) * sd[offset + n + h_idx]
        beta_a = self._beta[a_idx] + r.standard_normal(n_samples) * sd[offset + n + a_idx]

        log_lh = np.clip(mu_s + alpha_h + beta_a + gamma_s, -5, 5)
        log_la = np.clip(mu_s + alpha_a + beta_h, -5, 5)
        return {"lambda_home": np.exp(log_lh), "lambda_away": np.exp(log_la)}

    def _compute_fisher_info(self, home_idx, away_idx, weights):
        """Override: FI diagonal must match the multi-league parameter layout.

        Layout: [mu, gamma, rho, league_alpha(l), league_beta(l), alpha(n), beta(n)]
        """
        lh, la = self._lambdas(self._params, home_idx, away_idx)
        n = self._n_teams
        n_l = self._n_leagues
        fi = np.zeros(3 + 2 * n_l + 2 * n)

        fi[0] = np.sum(weights * (lh + la))
        fi[1] = np.sum(weights * lh)
        fi[2] = max(len(home_idx) * 0.1, 1.0)

        # League-level FI (rough: count matches per league)
        home_leagues = self._team_league[home_idx]
        for lg_idx in range(n_l):
            lg_mask = home_leagues == lg_idx
            fi[3 + lg_idx] = max(float(weights[lg_mask].sum()), 1.0)
            fi[3 + n_l + lg_idx] = max(float(weights[lg_mask].sum()), 1.0)

        # Team-level FI (same as parent but offset by league params)
        offset = 3 + 2 * n_l
        fi[offset : offset + n] = (
            np.bincount(home_idx, weights=weights * lh, minlength=n)
            + np.bincount(away_idx, weights=weights * la, minlength=n)
        )
        fi[offset + n : offset + 2 * n] = (
            np.bincount(away_idx, weights=weights * lh, minlength=n)
            + np.bincount(home_idx, weights=weights * la, minlength=n)
        )
        self._fi_diag = np.maximum(fi, 1e-6)

    def save(self, path) -> None:
        path = Path(path)
        np.savez(
            path,
            params=self._params,
            fi_diag=self._fi_diag,
            team_keys=np.array(list(self._team_index.keys())),
            team_values=np.array(list(self._team_index.values())),
            league_keys=np.array(list(self._league_index.keys())),
            league_values=np.array(list(self._league_index.values())),
            team_league=self._team_league,
            mu=self._mu,
            gamma=self._gamma,
            rho=self._rho,
            alpha=self._alpha,
            beta=self._beta,
            league_alpha=self._league_alpha,
            league_beta=self._league_beta,
            shrinkage=self.shrinkage,
            decay_rate=self.decay_rate,
            team_shrinkage=self.team_shrinkage,
            league_shrinkage=self.league_shrinkage,
            use_rho=self._use_rho,
            fitted=self._fitted,
        )
        logger.info("MultiLeague DixonColes model saved to %s", path)

    def load(self, path) -> bool:
        path = Path(path)
        if not path.exists():
            return False
        data = np.load(path, allow_pickle=False)
        self._params = data["params"]
        self._fi_diag = data["fi_diag"]
        keys = [str(k) for k in data["team_keys"]]
        values = [int(v) for v in data["team_values"]]
        self._team_index = dict(zip(keys, values))
        self._n_teams = len(self._team_index)

        lg_keys = [str(k) for k in data["league_keys"]]
        lg_values = [int(v) for v in data["league_values"]]
        self._league_index = dict(zip(lg_keys, lg_values))
        self._n_leagues = len(self._league_index)
        self._team_league = data["team_league"]

        self._mu = float(data["mu"])
        self._gamma = float(data["gamma"])
        self._rho = float(data["rho"])
        self._alpha = data["alpha"]
        self._beta = data["beta"]
        self._league_alpha = data["league_alpha"]
        self._league_beta = data["league_beta"]
        self.shrinkage = float(data["shrinkage"])
        self.decay_rate = float(data["decay_rate"])
        self.team_shrinkage = float(data["team_shrinkage"])
        self.league_shrinkage = float(data["league_shrinkage"])
        self._use_rho = bool(data["use_rho"])
        self._fitted = bool(data["fitted"])
        logger.info("MultiLeague DixonColes model loaded from %s", path)
        return self._fitted

    @property
    def league_alpha(self) -> Optional[np.ndarray]:
        return self._league_alpha

    @property
    def league_beta(self) -> Optional[np.ndarray]:
        return self._league_beta

    @property
    def league_index(self) -> Dict[str, int]:
        return self._league_index

    @property
    def n_leagues(self) -> int:
        return self._n_leagues
