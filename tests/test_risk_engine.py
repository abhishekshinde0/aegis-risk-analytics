"""Unit tests for AegisRisk v3.0 quantitative risk engine & institutional calibration."""

from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from src.market_data import (
    DEFAULT_LIVE_MANDATE,
    calibrate_engine_from_prices,
    compute_vra_multiplier,
    eigenfactor_risk_adjustment,
    ewma_covariance_newey_west,
    shrink_covariance,
    winsorize_returns_mad,
)
from src.risk_engine import PortfolioRiskEngine, Position


SAMPLE_CSV = Path(__file__).resolve().parent.parent / "data" / "sample_portfolio.csv"


def _synthetic_price_frame(days: int = 320) -> pd.DataFrame:
    """Deterministic multi-asset price panel for offline CI testing."""
    rng = np.random.default_rng(2026)
    tickers = [m["ticker"] for m in DEFAULT_LIVE_MANDATE]
    dates = pd.bdate_range("2025-01-02", periods=days)
    market = rng.normal(0.0004, 0.010, size=days)
    data = {}
    for i, t in enumerate(tickers):
        loading = 1.0 if i < 3 else (-0.2 if i == 3 else 0.35)
        idio = rng.normal(0.0001, 0.006, size=days)
        data[t] = 100.0 * np.exp(np.cumsum(loading * market + idio))
    return pd.DataFrame(data, index=dates)


def test_euler_component_var_additivity():
    engine = PortfolioRiskEngine.from_csv(str(SAMPLE_CSV), nav_millions=100.0)
    res = engine.analyze(confidence=0.99, horizon_days=10, mc_paths=5000, seed=42)
    assert np.isclose(sum(p["component_var_m"] for p in res["positions"]), res["summary"]["parametric_var_m"], atol=1e-2)
    assert np.isclose(sum(p["risk_share_pct"] for p in res["positions"]), 100.0, atol=0.1)


def test_cvar_exceeds_var_coherence():
    engine = PortfolioRiskEngine.from_csv(str(SAMPLE_CSV), nav_millions=100.0)
    res = engine.analyze(confidence=0.99, horizon_days=10, mc_paths=10_000, seed=123)
    assert res["summary"]["parametric_cvar_m"] > res["summary"]["parametric_var_m"]
    assert res["summary"]["monte_carlo_cvar_m"] >= res["summary"]["monte_carlo_var_m"]


def test_mad_winsorization_clips_extreme_outlier():
    df = pd.DataFrame({"A": [0.001, -0.002, 0.003, -0.001, 0.002, 0.0, 0.001, 0.25]})
    cleaned = winsorize_returns_mad(df, mad_threshold=4.5)
    assert cleaned["A"].max() < 0.05


def test_ewma_newey_west_and_era_psd():
    prices = _synthetic_price_frame(days=260)
    rets = np.log(prices / prices.shift(1)).dropna()
    cov = ewma_covariance_newey_west(rets, vol_half_life=63, corr_half_life=252, nw_lags=3)
    assert np.linalg.eigvalsh(cov).min() > 0
    cov_era, mults = eigenfactor_risk_adjustment(cov, n_obs=len(rets), n_sims=60, seed=42)
    assert np.linalg.eigvalsh(cov_era).min() > 0
    assert len(mults) == cov.shape[0]


def test_vra_multiplier_responds_to_vol_regime():
    rng = np.random.default_rng(7)
    calm = pd.DataFrame(rng.normal(0.0, 0.005, size=(120, 4)))
    stress = pd.DataFrame(rng.normal(0.0, 0.025, size=(120, 4)))
    base_vols = np.full(4, 0.16)
    lam_calm = compute_vra_multiplier(calm, base_vols, vra_half_life=42)
    lam_stress = compute_vra_multiplier(stress, base_vols, vra_half_life=42)
    assert lam_stress > lam_calm


def test_empirical_calibration_and_model_validation_backtest():
    prices = _synthetic_price_frame(days=320)
    engine, _, snapshot = calibrate_engine_from_prices(
        prices=prices,
        mandate=DEFAULT_LIVE_MANDATE,
        nav_millions=100.0,
        horizon_mode="short",
        use_mad_winsor=True,
        use_era=True,
        use_vra=True,
    )
    res = engine.analyze(confidence=0.99, horizon_days=10, mc_paths=5000, seed=42)
    val = res["validation"]
    assert res["summary"]["historical_cvar_m"] >= res["summary"]["historical_var_m"] > 0
    assert val is not None
    assert 0.5 < val["bias_statistic"] < 1.6
    assert val["ci_95_low"] < 1.0 < val["ci_95_high"]
    assert val["mrad"] >= 0
    assert np.isclose(val["induced_turnover_pct"], 6.0 * val["forecast_change_pct"], atol=0.1)
    assert len(snapshot["correlation_matrix"]) == len(DEFAULT_LIVE_MANDATE)


def test_covariance_shrinkage_preserves_diagonal():
    cov = np.array([[0.04, 0.015, -0.005], [0.015, 0.09, 0.01], [-0.005, 0.01, 0.02]])
    shrunk = shrink_covariance(cov, shrinkage=0.2)
    assert np.allclose(np.diag(shrunk), np.diag(cov))


def test_minimum_positions_validation():
    with pytest.raises(ValueError):
        PortfolioRiskEngine(
            positions=[Position("SPY", "US Equity", "Equity", 100.0, 16.0, 9.0)],
            nav_millions=100.0,
        )


def test_active_risk_tracking_error_and_active_share():
    engine = PortfolioRiskEngine.from_csv(str(SAMPLE_CSV), nav_millions=100.0)
    active = engine.compute_active_risk()
    assert active["tracking_error_pct"] >= 0.0
    assert 0.0 <= active["active_share_pct"] <= 100.0
    assert active["benchmark_vol_pct"] > 0.0
    # Zero tracking error when benchmark weights equal portfolio weights
    w_exact = [p.weight for p in engine.positions]
    zero_active = engine.compute_active_risk(benchmark_weights=w_exact)
    assert zero_active["tracking_error_pct"] == pytest.approx(0.0, abs=1e-6)
    assert zero_active["active_share_pct"] == pytest.approx(0.0, abs=1e-6)


def test_portfolio_optimizer_constraints_and_vol_reduction():
    engine = PortfolioRiskEngine.from_csv(str(SAMPLE_CSV), nav_millions=100.0)
    for obj in ("min_variance", "max_sharpe", "risk_parity"):
        res = engine.optimize_portfolio(objective=obj)
        weights = list(res["weights"].values())
        assert sum(weights) == pytest.approx(100.0, abs=0.15)
        assert all(w >= 0.0 for w in weights)
        assert res["shepard_bias_ratio"] >= 1.0
    min_var = engine.optimize_portfolio(objective="min_variance")
    assert min_var["optimized_vol_pct"] <= min_var["current_vol_pct"] + 1e-3


def test_pca_decomposition_and_herfindahl_effective_n():
    engine = PortfolioRiskEngine.from_csv(str(SAMPLE_CSV), nav_millions=100.0)
    pca = engine.compute_pca_decomposition(top_k=3)
    assert sum(pca["variance_explained_pct"]) == pytest.approx(100.0, abs=0.2)
    assert pca["systematic_risk_share_pct"] + pca["specific_risk_share_pct"] == pytest.approx(100.0, abs=0.05)
    assert 1.0 <= pca["herfindahl_effective_n"] <= len(engine.positions)
    assert 1.0 <= pca["effective_bets_enb"] <= len(engine.positions)
