"""
AegisRisk — Enterprise Portfolio Risk Analytics Engine (v3.0)
=============================================================
Vectorized multi-asset quantitative risk engine implementing:
  - Parametric Variance-Covariance VaR & Expected Shortfall (CVaR)
  - Historical Simulation VaR, CVaR, Max Drawdown & Sortino Ratio
  - Cholesky-Correlated Monte Carlo VaR & CVaR Simulation
  - Euler Marginal & Component VaR Decomposition (strict 100% additivity)
  - Historical & Custom Factor Stress Testing (Equity, Rate Duration, Credit Spread)
  - Model Validation Backtesting: Bias Statistic + 95% CI, Rolling MRAD,
    Model-Predicted Beta (w^T Q m / m^T Q m), Forecast Variability (FC) & Induced Turnover (6*FC)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional
import numpy as np
import pandas as pd
from scipy.stats import norm


RISK_FREE_RATE = 0.0425
TRADING_DAYS_PER_YEAR = 252

CLASS_CORR_PRIORS: Dict[str, Dict[str, float]] = {
    "Equity":       {"Equity": 0.78, "Fixed Income": -0.22, "Credit": 0.62, "Commodities": 0.10, "Real Estate": 0.68, "Cash": 0.00},
    "Fixed Income": {"Equity": -0.22, "Fixed Income": 0.82, "Credit": 0.25, "Commodities": 0.18, "Real Estate": -0.05, "Cash": 0.10},
    "Credit":       {"Equity": 0.62, "Fixed Income": 0.25, "Credit": 0.76, "Commodities": 0.12, "Real Estate": 0.55, "Cash": 0.02},
    "Commodities":  {"Equity": 0.10, "Fixed Income": 0.18, "Credit": 0.12, "Commodities": 0.75, "Real Estate": 0.15, "Cash": 0.05},
    "Real Estate":  {"Equity": 0.68, "Fixed Income": -0.05, "Credit": 0.55, "Commodities": 0.15, "Real Estate": 0.80, "Cash": 0.00},
    "Cash":         {"Equity": 0.00, "Fixed Income": 0.10, "Credit": 0.02, "Commodities": 0.05, "Real Estate": 0.00, "Cash": 0.95},
}

HISTORICAL_SCENARIOS: Dict[str, Dict[str, float]] = {
    "2008_GFC":        {"Equity": -0.42, "Fixed Income": 0.14,  "Credit": -0.22, "Commodities": 0.12, "Real Estate": -0.48, "Cash": 0.005},
    "2020_COVID":      {"Equity": -0.34, "Fixed Income": 0.10,  "Credit": -0.16, "Commodities": 0.04, "Real Estate": -0.30, "Cash": 0.002},
    "2022_RATE_HIKE":  {"Equity": -0.22, "Fixed Income": -0.15, "Credit": -0.14, "Commodities": 0.03, "Real Estate": -0.26, "Cash": 0.020},
    "EM_FX_CONTAGION": {"Equity": -0.20, "Fixed Income": 0.05,  "Credit": -0.12, "Commodities": 0.08, "Real Estate": -0.15, "Cash": 0.010},
    "STAGFLATION":     {"Equity": -0.25, "Fixed Income": -0.11, "Credit": -0.15, "Commodities": 0.22, "Real Estate": -0.18, "Cash": 0.015},
}


@dataclass
class Position:
    ticker: str
    name: str
    asset_class: str
    weight: float          # Percentage (e.g., 26.0 for 26%)
    volatility: float      # Annualized % (e.g., 16.5 for 16.5%)
    expected_return: float # Annualized % (e.g., 9.5 for 9.5%)
    beta: float = 1.0
    duration: float = 0.0


@dataclass
class RiskPolicyLimits:
    max_var_pct: float = 8.0
    max_single_risk_share_pct: float = 35.0
    max_portfolio_beta: float = 0.85
    max_gfc_drawdown_pct: float = 25.0


@dataclass
class PortfolioRiskEngine:
    positions: List[Position]
    nav_millions: float = 100.0
    risk_free_rate: float = RISK_FREE_RATE
    correlation_matrix: Optional[np.ndarray] = None
    historical_returns: Optional[pd.DataFrame] = None
    vra_multiplier: float = 1.0
    era_enabled: bool = False
    horizon_mode: str = "short"

    def __post_init__(self) -> None:
        if len(self.positions) < 2:
            raise ValueError("Portfolio must contain at least 2 positions.")
        if self.nav_millions <= 0:
            raise ValueError("Portfolio NAV must be strictly positive.")

    @classmethod
    def from_csv(cls, csv_path: str, nav_millions: float = 100.0) -> "PortfolioRiskEngine":
        df = pd.read_csv(csv_path)
        positions = [
            Position(
                ticker=str(row["ticker"]).strip(),
                name=str(row["name"]).strip(),
                asset_class=str(row["asset_class"]).strip(),
                weight=float(row["weight"]),
                volatility=float(row["volatility"]),
                expected_return=float(row["expected_return"]),
                beta=float(row.get("beta", 1.0)),
                duration=float(row.get("duration", 0.0)),
            )
            for _, row in df.iterrows()
        ]
        return cls(positions=positions, nav_millions=nav_millions)

    def _normalized_weights(self) -> np.ndarray:
        raw = np.array([max(0.0, p.weight) for p in self.positions], dtype=float)
        total = raw.sum()
        if total <= 0:
            raise ValueError("Sum of portfolio weights must be positive.")
        return raw / total

    def build_correlation_matrix(self) -> np.ndarray:
        if self.correlation_matrix is not None:
            return np.asarray(self.correlation_matrix, dtype=float)
        n = len(self.positions)
        corr = np.eye(n, dtype=float)
        for i in range(n):
            for j in range(i + 1, n):
                ci, cj = self.positions[i].asset_class, self.positions[j].asset_class
                base = CLASS_CORR_PRIORS.get(ci, {}).get(cj, 0.25)
                jitter = (((i + 1) * 31 + (j + 1) * 17) % 11 - 5) * 0.012
                val = float(np.clip(base + jitter, -0.85, 0.95))
                corr[i, j] = corr[j, i] = val
        return corr

    def covariance_matrix(self) -> np.ndarray:
        vols = np.array([p.volatility / 100.0 for p in self.positions], dtype=float)
        corr = self.build_correlation_matrix()
        cov = np.outer(vols, vols) * corr
        eigvals = np.linalg.eigvalsh(cov)
        if eigvals.min() <= 1e-10:
            cov += np.eye(len(self.positions)) * (abs(eigvals.min()) + 1e-6)
        return cov

    def compute_predicted_beta(self, benchmark_ticker: str = "SPY") -> float:
        """
        Model-predicted portfolio beta via covariance matrix Q (Qontigo Whitepaper p.4,
        Axioma V4 §11): beta^P = (w^T Q m) / (m^T Q m).
        """
        w = self._normalized_weights()
        Q = self.covariance_matrix()
        tickers = [p.ticker for p in self.positions]
        if benchmark_ticker in tickers:
            m = np.zeros(len(self.positions), dtype=float)
            m[tickers.index(benchmark_ticker)] = 1.0
        else:
            # Equity sleeve proxy if benchmark ticker not in portfolio
            eq_mask = np.array([1.0 if p.asset_class == "Equity" else 0.0 for p in self.positions])
            m = eq_mask / eq_mask.sum() if eq_mask.sum() > 0 else w
        denom = float(m @ Q @ m)
        return float((w @ Q @ m) / denom) if denom > 1e-12 else 0.0

    def evaluate_model_validation(
        self,
        vol_half_life: int = 63,
        vra_half_life: Optional[int] = 42,
    ) -> Optional[Dict]:
        """
        Out-of-sample risk model evaluation (Qontigo Whitepaper & MSCI USE4 Appendix A/C):
          - Standardized returns Z_t = r_t / sigma_{t-1}
          - Single-window Bias Statistic B = std(Z_t) with 95% CI [1 - sqrt(2/T), 1 + sqrt(2/T)]
          - Rolling 63-day Bias Statistic & MRAD = mean(|B_tau - 1|)
          - Forecast Variability FC = mean(|sigma_t - sigma_{t-1}| / sigma_{t-1})
          - Induced Active Turnover proxy ~ 6 * FC (Qontigo Whitepaper p.4)
        """
        if self.historical_returns is None or self.historical_returns.empty:
            return None
        tickers = [p.ticker for p in self.positions]
        if not all(t in self.historical_returns.columns for t in tickers):
            return None

        w = self._normalized_weights()
        port_rets = (self.historical_returns[tickers].values @ w)
        n = len(port_rets)
        if n < 80:
            return None

        lam_vol = 1.0 - 0.5 ** (1.0 / max(5.0, float(vol_half_life)))
        lam_vra = (1.0 - 0.5 ** (1.0 / max(5.0, float(vra_half_life)))) if vra_half_life else None

        # Warm up variance on first 30 days, then forecast out-of-sample
        warmup = 30
        var_est = float(np.var(port_rets[:warmup], ddof=1)) or 1e-6
        vra_sq = 1.0

        z_scores = []
        pred_vols_ann = []
        realized_vols_ann = []
        dates = []

        for t in range(warmup, n):
            sigma_base = np.sqrt(max(1e-10, var_est))
            sigma_pred = sigma_base * (np.sqrt(vra_sq) if lam_vra is not None else 1.0)
            r_t = float(port_rets[t])
            z_t = r_t / sigma_pred
            z_scores.append(z_t)
            pred_vols_ann.append(float(sigma_pred * np.sqrt(252.0) * 100.0))
            real_21 = float(np.std(port_rets[max(0, t - 20):t + 1], ddof=1) * np.sqrt(252.0) * 100.0)
            realized_vols_ann.append(real_21)
            dates.append(str(self.historical_returns.index[t].date()))

            # Update EWMA variance and VRA state strictly after observing r_t
            var_est = (1.0 - lam_vol) * var_est + lam_vol * (r_t ** 2)
            if lam_vra is not None:
                b_sq_t = (r_t / sigma_base) ** 2
                vra_sq = float(np.clip((1.0 - lam_vra) * vra_sq + lam_vra * b_sq_t, 0.45, 2.5))

        z_arr = np.asarray(z_scores, dtype=float)
        T = len(z_arr)
        bias_stat = float(np.std(z_arr, ddof=1))
        ci_half = float(np.sqrt(2.0 / T))
        ci_low = max(0.0, 1.0 - ci_half)
        ci_high = 1.0 + ci_half

        # Rolling 63-day (quarterly) bias statistics & MRAD
        win = min(63, max(20, T // 3))
        rolling_bias = [
            float(np.std(z_arr[i - win:i], ddof=1))
            for i in range(win, T + 1)
        ]
        mrad = float(np.mean(np.abs(np.asarray(rolling_bias) - 1.0))) if rolling_bias else abs(bias_stat - 1.0)

        # Forecast variability FC & Induced Turnover (~ 6 * FC)
        pv = np.asarray(pred_vols_ann, dtype=float)
        fc = float(np.mean(np.abs(np.diff(pv)) / np.maximum(pv[:-1], 1e-6)))
        induced_turnover_pct = 6.0 * fc * 100.0

        # Empirical kurtosis of standardized returns & MSCI USE4 Fig. C2 MRAD floor
        z_centered = z_arr - np.mean(z_arr)
        z_var = float(np.mean(z_centered ** 2))
        kurtosis = float(np.mean(z_centered ** 4) / (z_var ** 2)) if z_var > 1e-12 else 3.0
        mrad_floor = float(np.interp(kurtosis, [3.0, 4.0, 5.0, 6.0, 7.0, 10.0], [0.170, 0.194, 0.209, 0.218, 0.225, 0.236]))

        # Align rolling bias series to full dates array (pad leading warmup with first rolling value)
        rb_full = ([rolling_bias[0]] * (win - 1) + rolling_bias) if rolling_bias else [bias_stat] * T

        # Downsample series to ~40 points for lightweight dashboard charting
        step = max(1, len(dates) // 40)
        return {
            "bias_statistic": round(bias_stat, 3),
            "ci_95_low": round(ci_low, 3),
            "ci_95_high": round(ci_high, 3),
            "is_unbiased": bool(ci_low <= bias_stat <= ci_high),
            "mrad": round(mrad, 3),
            "kurtosis": round(kurtosis, 2),
            "mrad_floor": round(mrad_floor, 3),
            "forecast_change_pct": round(fc * 100.0, 2),
            "induced_turnover_pct": round(induced_turnover_pct, 2),
            "predicted_beta": round(self.compute_predicted_beta(), 3),
            "vra_multiplier": round(self.vra_multiplier, 3),
            "observations": int(T),
            "series": {
                "dates": dates[::step],
                "predicted_vol_pct": [round(x, 2) for x in pred_vols_ann[::step]],
                "realized_vol_pct": [round(x, 2) for x in realized_vols_ann[::step]],
                "rolling_bias": [round(x, 3) for x in rb_full[::step]],
            },
        }

    def _compute_historical_metrics(
        self,
        w: np.ndarray,
        confidence: float,
        horizon_days: int,
    ) -> Optional[Dict[str, float]]:
        """Compute non-parametric Historical VaR/CVaR, Max Drawdown & Sortino from real returns."""
        if self.historical_returns is None or self.historical_returns.empty:
            return None

        tickers = [p.ticker for p in self.positions]
        if not all(t in self.historical_returns.columns for t in tickers):
            return None

        ret_mat = self.historical_returns[tickers].values
        daily_port_ret = ret_mat @ w

        if horizon_days > 1 and len(daily_port_ret) > horizon_days:
            kernel = np.ones(horizon_days, dtype=float)
            horizon_rets = np.convolve(daily_port_ret, kernel, mode="valid")
        else:
            horizon_rets = daily_port_ret

        sorted_rets = np.sort(horizon_rets)
        cutoff = max(1, int((1.0 - confidence) * len(sorted_rets)))
        hist_var_pct = float(max(0.0, -sorted_rets[cutoff]))
        hist_cvar_pct = float(max(0.0, -np.mean(sorted_rets[:cutoff])))

        cum_curve = np.exp(np.cumsum(daily_port_ret))
        running_peak = np.maximum.accumulate(cum_curve)
        drawdowns = (cum_curve / running_peak) - 1.0
        max_drawdown_pct = float(abs(np.min(drawdowns)) * 100.0)

        daily_rf = self.risk_free_rate / TRADING_DAYS_PER_YEAR
        downside = np.minimum(0.0, daily_port_ret - daily_rf)
        downside_dev_ann = float(np.sqrt(np.mean(downside ** 2)) * np.sqrt(TRADING_DAYS_PER_YEAR))
        ann_ret = float(np.mean(daily_port_ret) * TRADING_DAYS_PER_YEAR)
        sortino = (ann_ret - self.risk_free_rate) / downside_dev_ann if downside_dev_ann > 1e-9 else 0.0

        return {
            "historical_var_m": round(hist_var_pct * self.nav_millions, 4),
            "historical_cvar_m": round(hist_cvar_pct * self.nav_millions, 4),
            "max_drawdown_pct": round(max_drawdown_pct, 2),
            "sortino_ratio": round(sortino, 4),
            "observations": int(len(daily_port_ret)),
        }

    def compute_active_risk(self, benchmark_weights: Optional[List[float]] = None) -> Dict[str, float]:
        """Compute Ex-Ante Tracking Error, Active Share, Active Beta, and Information Ratio (Qontigo / MSCI USE4)."""
        w = self._normalized_weights()
        n = len(self.positions)
        if benchmark_weights is not None and len(benchmark_weights) == n:
            wb = np.asarray(benchmark_weights, dtype=float)
            wb = wb / np.sum(wb) if np.sum(wb) > 0 else np.ones(n) / n
        else:
            # Default 60/40 Strategic Benchmark (60% Equity, 40% Fixed Income & Credit)
            eq_idx = [i for i, p in enumerate(self.positions) if p.asset_class == "Equity"]
            fi_idx = [i for i, p in enumerate(self.positions) if p.asset_class in ("Fixed Income", "Credit")]
            wb = np.zeros(n, dtype=float)
            if eq_idx and fi_idx:
                for i in eq_idx:
                    wb[i] = 0.60 / len(eq_idx)
                for i in fi_idx:
                    wb[i] = 0.40 / len(fi_idx)
            else:
                wb = np.ones(n, dtype=float) / n

        cov = self.covariance_matrix()
        rets = np.array([p.expected_return / 100.0 for p in self.positions], dtype=float)
        wa = w - wb
        te_var = float(max(0.0, wa @ cov @ wa))
        te_ann = float(np.sqrt(te_var))
        b_var = float(max(1e-12, wb @ cov @ wb))
        b_vol = float(np.sqrt(b_var))
        active_share = float(0.5 * np.sum(np.abs(wa)))
        active_beta = float((wa @ cov @ wb) / b_var)
        active_ret = float(wa @ rets)
        info_ratio = active_ret / te_ann if te_ann > 1e-6 else 0.0

        return {
            "tracking_error_pct": round(te_ann * 100.0, 3),
            "active_share_pct": round(active_share * 100.0, 2),
            "active_beta": round(active_beta, 3),
            "active_return_pct": round(active_ret * 100.0, 3),
            "information_ratio": round(info_ratio, 3),
            "benchmark_vol_pct": round(b_vol * 100.0, 3),
        }

    def compute_pca_decomposition(self, top_k: int = 3) -> Dict:
        """Statistical PCA eigenfactor decomposition & Axioma V4 Herfindahl Effective N."""
        w = self._normalized_weights()
        cov = self.covariance_matrix()
        evals, evecs = np.linalg.eigh(cov)
        order = np.argsort(evals)[::-1]
        evals = np.maximum(evals[order], 1e-12)
        evecs = evecs[:, order]

        total_eig = float(np.sum(evals))
        var_exp = (evals / total_eig) * 100.0
        cum_var = np.cumsum(var_exp)

        # Portfolio variance attributed to each principal component
        port_var = float(max(1e-12, w @ cov @ w))
        proj = evecs.T @ w
        pc_port_var = evals * (proj ** 2)
        pc_shares = pc_port_var / port_var

        k = min(top_k, len(evals))
        sys_share = float(np.sum(pc_shares[:k]) * 100.0)
        spec_share = float(max(0.0, 100.0 - sys_share))

        # Axioma V4 §5.6 Herfindahl Effective N & Meucci Effective Number of Bets (ENB)
        herfindahl_n = float(1.0 / np.sum(w ** 2))
        pos_shares = pc_shares[pc_shares > 1e-12]
        enb = float(np.exp(-np.sum(pos_shares * np.log(pos_shares))))

        return {
            "eigenvalues": [round(float(x), 6) for x in evals],
            "variance_explained_pct": [round(float(x), 2) for x in var_exp],
            "cumulative_variance_pct": [round(float(x), 2) for x in cum_var],
            "systematic_risk_share_pct": round(sys_share, 2),
            "specific_risk_share_pct": round(spec_share, 2),
            "herfindahl_effective_n": round(herfindahl_n, 2),
            "effective_bets_enb": round(enb, 2),
        }

    @staticmethod
    def _project_simplex(v: np.ndarray) -> np.ndarray:
        """Euclidean projection onto the probability simplex {w >= 0, sum(w) = 1}."""
        n = len(v)
        u = np.sort(v)[::-1]
        cssv = np.cumsum(u) - 1.0
        ind = np.arange(1, n + 1)
        cond = u - cssv / ind > 0
        rho = ind[cond][-1]
        theta = cssv[cond][-1] / float(rho)
        return np.maximum(v - theta, 0.0)

    def optimize_portfolio(self, objective: str = "min_variance") -> Dict:
        """Long-only constrained institutional portfolio optimizer (Min-Var, Max-Sharpe, Risk Parity)."""
        w0 = self._normalized_weights()
        cov = self.covariance_matrix()
        rets = np.array([p.expected_return / 100.0 for p in self.positions], dtype=float)
        n = len(self.positions)

        cur_vol = float(np.sqrt(max(1e-12, w0 @ cov @ w0)))
        cur_ret = float(w0 @ rets)
        cur_sharpe = (cur_ret - self.risk_free_rate) / cur_vol if cur_vol > 1e-9 else 0.0

        w = np.ones(n, dtype=float) / n
        if objective == "min_variance":
            L = float(np.max(np.linalg.eigvalsh(cov))) * 2.0 + 1e-8
            step = 1.0 / L
            for _ in range(1500):
                grad = 2.0 * (cov @ w)
                w = self._project_simplex(w - step * grad)
        elif objective == "max_sharpe":
            excess = rets - self.risk_free_rate
            best_w, best_sr = w.copy(), -1e9
            for _ in range(1500):
                vol = float(np.sqrt(max(1e-12, w @ cov @ w)))
                ex_ret = float(w @ excess)
                sr = ex_ret / vol
                if sr > best_sr:
                    best_sr, best_w = sr, w.copy()
                grad = (excess * vol - ex_ret * (cov @ w) / vol) / (vol ** 2)
                w = self._project_simplex(w + 0.02 * grad)
            w = best_w
        elif objective == "risk_parity":
            # Spinu / Cyclical multiplicative risk-budgeting update
            for _ in range(800):
                cw = cov @ w
                port_var = float(w @ cw)
                rc = w * cw
                target = port_var / n
                ratio = np.sqrt(np.clip(target / np.maximum(rc, 1e-12), 0.25, 4.0))
                w = w * (0.5 + 0.5 * ratio)
                w = np.maximum(w, 1e-6)
                w = w / np.sum(w)
        else:
            raise ValueError(f"Unsupported optimization objective: {objective}")

        opt_vol = float(np.sqrt(max(1e-12, w @ cov @ w)))
        opt_ret = float(w @ rets)
        opt_sharpe = (opt_ret - self.risk_free_rate) / opt_vol if opt_vol > 1e-9 else 0.0

        # Shepard (2009) / MSCI USE4 §4.2 analytical optimization bias ratio 1 / (1 - K/T)
        t_obs = len(self.historical_returns) if (self.historical_returns is not None and not self.historical_returns.empty) else 252
        shepard_ratio = float(1.0 / max(0.5, 1.0 - (n / max(n + 10, t_obs))))

        return {
            "objective": objective,
            "weights": {p.ticker: round(float(w[i] * 100.0), 2) for i, p in enumerate(self.positions)},
            "current_vol_pct": round(cur_vol * 100.0, 3),
            "optimized_vol_pct": round(opt_vol * 100.0, 3),
            "vol_change_pct": round((opt_vol - cur_vol) * 100.0, 3),
            "current_sharpe": round(cur_sharpe, 3),
            "optimized_sharpe": round(opt_sharpe, 3),
            "shepard_bias_ratio": round(shepard_ratio, 3),
        }

    def analyze(
        self,
        confidence: float = 0.99,
        horizon_days: int = 10,
        mc_paths: int = 10_000,
        seed: Optional[int] = 42,
        limits: Optional[RiskPolicyLimits] = None,
    ) -> Dict:
        w = self._normalized_weights()
        vols = np.array([p.volatility / 100.0 for p in self.positions], dtype=float)
        rets = np.array([p.expected_return / 100.0 for p in self.positions], dtype=float)
        betas = np.array([p.beta for p in self.positions], dtype=float)
        durations = np.array([p.duration for p in self.positions], dtype=float)

        cov = self.covariance_matrix()
        cov_w = cov @ w
        port_var_ann = float(w @ cov_w)
        port_vol_ann = float(np.sqrt(max(1e-12, port_var_ann)))
        port_ret_ann = float(w @ rets)
        port_beta = float(w @ betas)
        predicted_beta = self.compute_predicted_beta()
        port_duration = float(w @ durations)
        sharpe = (port_ret_ann - self.risk_free_rate) / port_vol_ann if port_vol_ann > 1e-9 else 0.0

        scale = float(np.sqrt(horizon_days / TRADING_DAYS_PER_YEAR))
        z = float(norm.ppf(confidence))
        es_mult = float(norm.pdf(z) / (1.0 - confidence))

        var_pct = z * port_vol_ann * scale
        var_usd = var_pct * self.nav_millions
        cvar_pct = es_mult * port_vol_ann * scale
        cvar_usd = cvar_pct * self.nav_millions

        undiv_var_usd = float(np.sum(w * self.nav_millions * z * vols * scale))
        div_benefit_pct = ((undiv_var_usd - var_usd) / undiv_var_usd * 100.0) if undiv_var_usd > 0 else 0.0

        # Euler Marginal & Component VaR Decomposition
        mvar_pct = z * scale * (cov_w / port_vol_ann)
        cvar_component_usd = w * mvar_pct * self.nav_millions
        risk_share_pct = (cvar_component_usd / var_usd * 100.0) if var_usd > 1e-12 else np.zeros_like(w)

        # Cholesky-Correlated Monte Carlo Simulation
        rng = np.random.default_rng(seed)
        chol = np.linalg.cholesky(cov)
        z_draws = rng.standard_normal(size=(mc_paths, len(self.positions)))
        drift = rets * (horizon_days / TRADING_DAYS_PER_YEAR)
        sim_asset_rets = drift + (z_draws @ chol.T) * scale
        sim_port_pnls = (sim_asset_rets @ w) * self.nav_millions
        sorted_pnls = np.sort(sim_port_pnls)

        cutoff_idx = max(1, int((1.0 - confidence) * mc_paths))
        mc_var_usd = float(max(0.0, -sorted_pnls[cutoff_idx]))
        mc_cvar_usd = float(max(0.0, -np.mean(sorted_pnls[:cutoff_idx])))

        hist_metrics = self._compute_historical_metrics(w, confidence, horizon_days)
        validation = self.evaluate_model_validation()
        stress_results = self.run_historical_stress()
        gfc_dd_pct = abs(min(0.0, stress_results["2008_GFC"]["total_return_pct"]))

        position_breakdown = [
            {
                "ticker": p.ticker,
                "name": p.name,
                "asset_class": p.asset_class,
                "weight_pct": round(float(w[i] * 100.0), 3),
                "notional_m": round(float(w[i] * self.nav_millions), 4),
                "marginal_var_pct": round(float(mvar_pct[i] * 100.0), 4),
                "component_var_m": round(float(cvar_component_usd[i]), 4),
                "risk_share_pct": round(float(risk_share_pct[i]), 3),
            }
            for i, p in enumerate(self.positions)
        ]

        top_risk = max(position_breakdown, key=lambda x: x["risk_share_pct"])
        policy = limits or RiskPolicyLimits()
        compliance = {
            "var_limit": {"limit_pct": policy.max_var_pct, "actual_pct": round(var_pct * 100.0, 3), "pass": (var_pct * 100.0) <= policy.max_var_pct},
            "single_name_risk_share": {"limit_pct": policy.max_single_risk_share_pct, "actual_pct": top_risk["risk_share_pct"], "ticker": top_risk["ticker"], "pass": top_risk["risk_share_pct"] <= policy.max_single_risk_share_pct},
            "portfolio_beta": {"limit": policy.max_portfolio_beta, "actual": round(port_beta, 3), "pass": port_beta <= policy.max_portfolio_beta},
            "gfc_stress_drawdown": {"limit_pct": policy.max_gfc_drawdown_pct, "actual_pct": round(gfc_dd_pct, 2), "pass": gfc_dd_pct <= policy.max_gfc_drawdown_pct},
        }

        summary = {
            "parametric_var_m": round(var_usd, 4),
            "parametric_var_pct": round(var_pct * 100.0, 4),
            "parametric_cvar_m": round(cvar_usd, 4),
            "parametric_cvar_pct": round(cvar_pct * 100.0, 4),
            "monte_carlo_var_m": round(mc_var_usd, 4),
            "monte_carlo_cvar_m": round(mc_cvar_usd, 4),
            "annualized_volatility_pct": round(port_vol_ann * 100.0, 4),
            "expected_return_pct": round(port_ret_ann * 100.0, 4),
            "sharpe_ratio": round(sharpe, 4),
            "portfolio_beta": round(port_beta, 4),
            "predicted_beta": round(predicted_beta, 4),
            "effective_duration_yrs": round(port_duration, 4),
            "dv01_thousands": round(-(port_duration * self.nav_millions * 1000.0 * 0.0001), 2),
            "diversification_benefit_pct": round(div_benefit_pct, 2),
            "vra_multiplier": round(self.vra_multiplier, 3),
        }
        if hist_metrics:
            summary.update(hist_metrics)

        return {
            "parameters": {
                "nav_millions": self.nav_millions,
                "confidence": confidence,
                "horizon_days": horizon_days,
                "mc_paths": mc_paths,
                "horizon_mode": self.horizon_mode,
                "era_enabled": self.era_enabled,
            },
            "summary": summary,
            "positions": position_breakdown,
            "stress_scenarios": stress_results,
            "compliance": compliance,
            "validation": validation,
            "active_risk": self.compute_active_risk(),
            "pca": self.compute_pca_decomposition(),
        }

    def run_historical_stress(self) -> Dict[str, Dict]:
        w = self._normalized_weights()
        results: Dict[str, Dict] = {}
        for name, shocks in HISTORICAL_SCENARIOS.items():
            total_pnl = 0.0
            for i, p in enumerate(self.positions):
                base = shocks.get(p.asset_class, -0.15)
                applied = base * max(0.5, p.beta) if p.asset_class == "Equity" else base
                total_pnl += (w[i] * self.nav_millions) * applied
            results[name] = {
                "pnl_m": round(total_pnl, 4),
                "total_return_pct": round((total_pnl / self.nav_millions) * 100.0, 3),
                "post_shock_nav_m": round(self.nav_millions + total_pnl, 4),
            }
        return results

    def run_custom_shock(
        self,
        equity_shock_pct: float = -20.0,
        rate_shift_bps: float = 150.0,
        credit_spread_bps: float = 200.0,
        commodity_shock_pct: float = 10.0,
    ) -> Dict[str, float]:
        w = self._normalized_weights()
        total_pnl = 0.0
        for i, p in enumerate(self.positions):
            notional = w[i] * self.nav_millions
            if p.asset_class == "Equity":
                shock = (equity_shock_pct / 100.0) * max(0.5, p.beta)
            elif p.asset_class == "Fixed Income":
                shock = -(p.duration * (rate_shift_bps / 10_000.0))
            elif p.asset_class == "Credit":
                shock = -(p.duration * (rate_shift_bps / 10_000.0)) - (p.duration * 0.85 * (credit_spread_bps / 10_000.0))
            elif p.asset_class == "Commodities":
                shock = commodity_shock_pct / 100.0
            elif p.asset_class == "Real Estate":
                shock = (equity_shock_pct / 100.0) * 0.7 - (p.duration * (rate_shift_bps / 10_000.0))
            else:
                shock = 0.002
            total_pnl += notional * shock
        return {
            "pnl_m": round(total_pnl, 4),
            "return_pct": round((total_pnl / self.nav_millions) * 100.0, 3),
            "stressed_nav_m": round(self.nav_millions + total_pnl, 4),
        }


if __name__ == "__main__":
    import json
    from pathlib import Path

    sample_csv = Path(__file__).resolve().parent.parent / "data" / "sample_portfolio.csv"
    engine = PortfolioRiskEngine.from_csv(str(sample_csv), nav_millions=100.0)
    report = engine.analyze(confidence=0.99, horizon_days=10, mc_paths=10_000, seed=42)
    print(json.dumps(report["summary"], indent=2))
