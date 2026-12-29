"""
AegisRisk — Live Market Data Ingestion & Institutional Covariance Calibration
=============================================================================
Implements institutional risk-model calibration techniques from Axioma V4 and
MSCI Barra USE4 on live Yahoo Finance (`yfinance`) daily price histories:
  1. MAD-Based Outlier Winsorization (4.5 MADs; Axioma V4 §6.2)
  2. Dual-Horizon EWMA Covariance (separate Vol & Corr half-lives; Axioma §8.2, USE4 Table 4.1)
  3. Newey-West Autocorrelation Adjustment (Bartlett kernel; Axioma §8.3, USE4 §4.1)
  4. Eigenfactor Risk Adjustment (ERA) via Monte Carlo (MSCI USE4 §4.2 & Appendix B)
  5. Volatility Regime Adjustment (VRA) cross-sectional multiplier (MSCI USE4 §4.3)
  6. Out-of-Sample Rolling Backtest Validation (Bias Statistic, 95% CI, MRAD, FC & Turnover)

Usage:
    python -m src.market_data --lookback 2y --horizon-mode short --export data/live_snapshot.json
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd

from src.risk_engine import PortfolioRiskEngine, Position


DEFAULT_LIVE_MANDATE: List[Dict] = [
    {"ticker": "SPY",  "name": "US Large Cap Equity (S&P 500)", "asset_class": "Equity",       "weight": 26.0, "duration": 0.0},
    {"ticker": "INDA", "name": "MSCI India Equity ETF",         "asset_class": "Equity",       "weight": 14.0, "duration": 0.0},
    {"ticker": "EFA",  "name": "Developed ex-US Equity",        "asset_class": "Equity",       "weight": 10.0, "duration": 0.0},
    {"ticker": "IEF",  "name": "US 7-10Y Treasury Bonds",       "asset_class": "Fixed Income", "weight": 16.0, "duration": 7.5},
    {"ticker": "LQD",  "name": "Investment Grade Corp Bonds",   "asset_class": "Credit",       "weight": 10.0, "duration": 8.2},
    {"ticker": "HYG",  "name": "High Yield Corporate Debt",     "asset_class": "Credit",       "weight": 7.0,  "duration": 3.8},
    {"ticker": "GLD",  "name": "Physical Gold Trust",           "asset_class": "Commodities",  "weight": 7.0,  "duration": 0.0},
    {"ticker": "VNQ",  "name": "US & Global REITs",             "asset_class": "Real Estate",  "weight": 5.0,  "duration": 2.0},
    {"ticker": "SHV",  "name": "Short Treasury Bills (Cash)",   "asset_class": "Cash",         "weight": 5.0,  "duration": 0.3},
]

# Dual-horizon half-life presets inspired by MSCI USE4 (Table 4.1) & Axioma V4 (§8.2)
HORIZON_PRESETS: Dict[str, Dict[str, int]] = {
    "short": {"vol_hl": 63,  "corr_hl": 252, "vra_hl": 42,  "nw_lags": 3},
    "long":  {"vol_hl": 180, "corr_hl": 504, "vra_hl": 126, "nw_lags": 3},
}


def fetch_historical_prices(tickers: List[str], lookback: str = "2y") -> pd.DataFrame:
    """Download adjusted close prices from Yahoo Finance via yfinance."""
    try:
        import yfinance as yf
    except ImportError as exc:
        raise ImportError(
            "yfinance is required for live market data. Install it with: pip install yfinance"
        ) from exc

    raw = yf.download(
        tickers=tickers,
        period=lookback,
        interval="1d",
        auto_adjust=True,
        progress=False,
    )
    if raw.empty:
        raise RuntimeError(f"No market data returned for tickers: {tickers}")

    if isinstance(raw.columns, pd.MultiIndex):
        prices = raw["Close"].copy()
    else:
        prices = raw[["Close"]].copy()
        prices.columns = [tickers[0]]

    available = [t for t in tickers if t in prices.columns]
    prices = prices[available].dropna(how="any")
    now = pd.Timestamp.now(tz="America/New_York")
    if now.hour < 17 and len(prices) and prices.index[-1].date() == now.date():
        prices = prices.iloc[:-1]  # the US session is still open, so today's bar is not a close
    if len(prices) < 60:
        raise RuntimeError(
            f"Insufficient overlapping trading days ({len(prices)}). Need >= 60 days."
        )
    return prices


def compute_log_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Compute daily log returns from a price DataFrame."""
    return np.log(prices / prices.shift(1)).dropna(how="any")


def winsorize_returns_mad(returns: pd.DataFrame, mad_threshold: float = 4.5) -> pd.DataFrame:
    """
    Axioma V4 (§6.2) robust outlier treatment: winsorize each asset's daily
    returns at +/- `mad_threshold` Median Absolute Deviations (4.5 MADs ~ 3 std
    under normality, but immune to outlier masking).
    """
    cleaned = returns.copy()
    for col in cleaned.columns:
        vals = cleaned[col].values
        med = float(np.median(vals))
        mad = float(np.median(np.abs(vals - med)))
        if mad > 1e-12:
            lo = med - mad_threshold * mad
            hi = med + mad_threshold * mad
            cleaned[col] = np.clip(vals, lo, hi)
    return cleaned


def _exp_weights(n_obs: int, half_life: int) -> np.ndarray:
    """Exponential decay weights w_t proportional to 2^(-(T-1-t)/half_life), summing to 1."""
    idx = np.arange(n_obs, dtype=float)
    raw = np.power(2.0, -(n_obs - 1 - idx) / max(1.0, float(half_life)))
    return raw / raw.sum()


def ewma_covariance_newey_west(
    returns: pd.DataFrame,
    vol_half_life: int = 63,
    corr_half_life: int = 252,
    nw_lags: int = 3,
) -> np.ndarray:
    """
    Dual-horizon EWMA covariance matrix with Newey-West Bartlett-kernel
    autocorrelation adjustment (Axioma V4 §8.2–8.3, MSCI USE4 §4.1).
    Uses a shorter half-life for asset volatilities and a longer half-life
    for cross-asset correlations, then recombines via Cov = D * Corr * D.
    """
    X = returns.values - returns.values.mean(axis=0, keepdims=True)
    T, N = X.shape

    def _weighted_nw_cov(hl: int) -> np.ndarray:
        w = _exp_weights(T, hl)
        # Lag-0 weighted covariance
        cov0 = (X * w[:, None]).T @ X
        cov_nw = cov0.copy()
        for lag in range(1, min(nw_lags, T - 1) + 1):
            bartlett = 1.0 - lag / (nw_lags + 1.0)
            w_lag = w[lag:]
            w_lag = w_lag / w_lag.sum()
            gamma = (X[lag:] * w_lag[:, None]).T @ X[:-lag]
            cov_nw += bartlett * (gamma + gamma.T)
        # Enforce PSD via eigenvalue floor
        eigvals, eigvecs = np.linalg.eigh(cov_nw)
        eigvals = np.maximum(eigvals, 1e-10)
        return (eigvecs * eigvals) @ eigvecs.T

    cov_vol = _weighted_nw_cov(vol_half_life) * 252.0
    cov_corr = _weighted_nw_cov(corr_half_life) * 252.0

    vols_short = np.sqrt(np.clip(np.diag(cov_vol), 1e-12, None))
    vols_long = np.sqrt(np.clip(np.diag(cov_corr), 1e-12, None))
    corr_mat = cov_corr / np.outer(vols_long, vols_long)
    corr_mat = np.clip(corr_mat, -0.999, 0.999)
    np.fill_diagonal(corr_mat, 1.0)

    combined = np.outer(vols_short, vols_short) * corr_mat
    eigvals, eigvecs = np.linalg.eigh(combined)
    eigvals = np.maximum(eigvals, 1e-10)
    return (eigvecs * eigvals) @ eigvecs.T


def shrink_covariance(sample_cov: np.ndarray, shrinkage: float = 0.15) -> np.ndarray:
    """Constant-correlation shrinkage (Ledoit-Wolf style target) to stabilize covariance."""
    n = sample_cov.shape[0]
    std = np.sqrt(np.clip(np.diag(sample_cov), 1e-12, None))
    corr = sample_cov / np.outer(std, std)
    avg_corr = float(np.mean(corr[~np.eye(n, dtype=bool)])) if n > 1 else 1.0
    target_corr = np.full((n, n), avg_corr, dtype=float)
    np.fill_diagonal(target_corr, 1.0)
    target_cov = np.outer(std, std) * target_corr
    return (1.0 - shrinkage) * sample_cov + shrinkage * target_cov


def eigenfactor_risk_adjustment(
    cov_matrix: np.ndarray,
    n_obs: int,
    n_sims: int = 200,
    scale_factor: float = 1.2,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    MSCI Barra USE4 (§4.2 & Appendix B) Eigenfactor Risk Adjustment (ERA).
    Simulates synthetic return histories from the sample covariance matrix to
    estimate systematic downward bias on small eigenfactors (which causes
    under-prediction of risk in optimized portfolios), scales eigenvariances,
    and rotates back to the original asset basis.
    """
    K = cov_matrix.shape[0]
    T = max(K + 10, int(n_obs))
    eigvals, U0 = np.linalg.eigh(cov_matrix)
    eigvals = np.maximum(eigvals, 1e-10)
    rng = np.random.default_rng(seed)

    ratios = np.zeros((n_sims, K), dtype=float)
    std_eigs = np.sqrt(eigvals)
    for m in range(n_sims):
        # Simulated eigenfactor returns -> asset returns
        b_m = rng.normal(0.0, 1.0, size=(K, T)) * std_eigs[:, None]
        f_m = U0 @ b_m
        F_m = (f_m @ f_m.T) / float(T)
        D_m, U_m = np.linalg.eigh(F_m)
        D_m = np.maximum(D_m, 1e-12)
        # True variance of simulated eigenfactors under cov_matrix
        true_vars = np.sum((U_m.T @ cov_matrix) * U_m.T, axis=1)
        ratios[m] = true_vars / D_m

    v_raw = np.sqrt(np.mean(ratios, axis=0))
    # Mildly scale deviation from 1.0 (Eq. B8 style) and cap for stability
    v_adj = np.clip(scale_factor * (v_raw - 1.0) + 1.0, 0.85, 1.45)
    D_adj = (v_adj ** 2) * eigvals
    cov_adj = (U0 * D_adj) @ U0.T
    return cov_adj, v_adj


def compute_vra_multiplier(
    returns: pd.DataFrame,
    base_vols_ann: np.ndarray,
    vra_half_life: int = 42,
) -> float:
    """
    MSCI Barra USE4 (§4.3) Volatility Regime Adjustment (VRA).
    Computes daily cross-sectional bias B_t = sqrt(mean((r_{k,t}/sigma_k)^2))
    and smooths via EWMA to obtain scalar multiplier lambda_VRA. Multiplying
    covariance by lambda^2 adapts volatility levels without altering correlations.
    """
    daily_sigma = np.maximum(base_vols_ann / np.sqrt(252.0), 1e-6)
    std_rets = returns.values / daily_sigma[None, :]
    b_t_sq = np.mean(std_rets ** 2, axis=1)
    w = _exp_weights(len(b_t_sq), vra_half_life)
    lam = float(np.sqrt(np.sum(w * b_t_sq)))
    return float(np.clip(lam, 0.65, 1.65))


def calibrate_engine_from_prices(
    prices: pd.DataFrame,
    mandate: List[Dict],
    nav_millions: float = 100.0,
    benchmark_ticker: str = "SPY",
    horizon_mode: str = "short",
    shrinkage: float = 0.15,
    use_mad_winsor: bool = True,
    use_era: bool = True,
    use_vra: bool = True,
) -> Tuple[PortfolioRiskEngine, pd.DataFrame, Dict]:
    """Build an institutionally calibrated PortfolioRiskEngine + dashboard snapshot."""
    preset = HORIZON_PRESETS.get(horizon_mode, HORIZON_PRESETS["short"])
    raw_returns = compute_log_returns(prices)
    returns = winsorize_returns_mad(raw_returns, mad_threshold=4.5) if use_mad_winsor else raw_returns

    # Step 1: Dual-horizon EWMA + Newey-West covariance
    cov_ann = ewma_covariance_newey_west(
        returns,
        vol_half_life=preset["vol_hl"],
        corr_half_life=preset["corr_hl"],
        nw_lags=preset["nw_lags"],
    )

    # Step 2: Optional constant-correlation shrinkage
    if shrinkage > 0:
        cov_ann = shrink_covariance(cov_ann, shrinkage=shrinkage)

    # Step 3: Optional Eigenfactor Risk Adjustment (MSCI USE4 §4.2)
    era_multipliers = np.ones(cov_ann.shape[0], dtype=float)
    if use_era:
        cov_ann, era_multipliers = eigenfactor_risk_adjustment(cov_ann, n_obs=len(returns))

    # Step 4: Optional Volatility Regime Adjustment (MSCI USE4 §4.3)
    base_vols = np.sqrt(np.clip(np.diag(cov_ann), 1e-12, None))
    vra_lambda = compute_vra_multiplier(returns, base_vols, vra_half_life=preset["vra_hl"]) if use_vra else 1.0
    cov_ann = cov_ann * (vra_lambda ** 2)

    ann_vols = np.sqrt(np.clip(np.diag(cov_ann), 1e-12, None))
    corr_matrix = np.clip(cov_ann / np.outer(ann_vols, ann_vols), -0.999, 0.999)
    np.fill_diagonal(corr_matrix, 1.0)

    # Benchmark series for empirical beta
    bench_ret = returns[benchmark_ticker].values if benchmark_ticker in returns.columns else returns.mean(axis=1).values
    bench_var = float(np.var(bench_ret, ddof=1)) or 1e-12

    meta_by_ticker = {m["ticker"]: m for m in mandate}
    positions: List[Position] = []
    for idx, ticker in enumerate(returns.columns):
        meta = meta_by_ticker.get(ticker, {"name": ticker, "asset_class": "Equity", "weight": 10.0, "duration": 0.0})
        asset_ret = returns[ticker].values
        beta = float(np.cov(asset_ret, bench_ret, ddof=1)[0, 1] / bench_var)
        ann_mean_ret = float(np.mean(asset_ret) * 252.0)

        positions.append(
            Position(
                ticker=ticker,
                name=meta["name"],
                asset_class=meta["asset_class"],
                weight=float(meta["weight"]),
                volatility=round(float(ann_vols[idx] * 100.0), 3),
                expected_return=round(float(ann_mean_ret * 100.0), 3),
                beta=round(beta, 3),
                duration=float(meta.get("duration", 0.0)),
            )
        )

    engine = PortfolioRiskEngine(
        positions=positions,
        nav_millions=nav_millions,
        correlation_matrix=corr_matrix,
        historical_returns=raw_returns,
        vra_multiplier=vra_lambda,
        era_enabled=use_era,
        horizon_mode=horizon_mode,
    )

    validation = engine.evaluate_model_validation(
        vol_half_life=preset["vol_hl"],
        vra_half_life=preset["vra_hl"] if use_vra else None,
    )

    snapshot = {
        "source": f"Yahoo Finance (Live · {horizon_mode.upper()} Horizon)",
        "as_of_date": str(prices.index[-1].date()),
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "observations": int(len(returns)),
        "horizon_mode": horizon_mode,
        "shrinkage_alpha": shrinkage,
        "mad_winsorized": use_mad_winsor,
        "era_enabled": use_era,
        "era_min_max": [round(float(era_multipliers.min()), 3), round(float(era_multipliers.max()), 3)],
        "vra_multiplier": round(vra_lambda, 3),
        "nav_millions": nav_millions,
        "positions": [
            {
                "id": f"live_{i}",
                "ticker": p.ticker,
                "name": p.name,
                "assetClass": p.asset_class,
                "weight": p.weight,
                "vol": p.volatility,
                "ret": p.expected_return,
                "beta": p.beta,
                "duration": p.duration,
            }
            for i, p in enumerate(positions)
        ],
        "correlation_matrix": [[round(float(v), 4) for v in row] for row in corr_matrix],
        "validation": validation,
    }
    return engine, raw_returns, snapshot


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch live market data and run AegisRisk v3.0 analytics.")
    parser.add_argument("--lookback", default="2y", help="yfinance lookback window (e.g., 1y, 2y, 5y)")
    parser.add_argument("--nav", type=float, default=100.0, help="Portfolio NAV in $ millions")
    parser.add_argument("--horizon-mode", choices=["short", "long"], default="short", help="Dual-horizon EWMA preset")
    parser.add_argument("--shrinkage", type=float, default=0.15, help="Covariance shrinkage factor (0.0 to 0.5)")
    parser.add_argument("--no-era", action="store_true", help="Disable Eigenfactor Risk Adjustment")
    parser.add_argument("--no-vra", action="store_true", help="Disable Volatility Regime Adjustment")
    parser.add_argument("--export", default="data/live_snapshot.json", help="Output path for dashboard JSON snapshot")
    args = parser.parse_args()

    tickers = [m["ticker"] for m in DEFAULT_LIVE_MANDATE]
    print(f"Fetching {args.lookback} daily prices for {len(tickers)} instruments from Yahoo Finance...")
    prices = fetch_historical_prices(tickers=tickers, lookback=args.lookback)
    engine, _, snapshot = calibrate_engine_from_prices(
        prices=prices,
        mandate=DEFAULT_LIVE_MANDATE,
        nav_millions=args.nav,
        horizon_mode=args.horizon_mode,
        shrinkage=args.shrinkage,
        use_era=not args.no_era,
        use_vra=not args.no_vra,
    )
    report = engine.analyze(confidence=0.99, horizon_days=10, mc_paths=10_000, seed=42)

    out_path = Path(args.export)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(snapshot, indent=2))

    print(f"\nSaved live dashboard snapshot to: {out_path.resolve()}")
    print(json.dumps({"summary": report["summary"], "validation": snapshot["validation"]}, indent=2))


if __name__ == "__main__":
    main()
