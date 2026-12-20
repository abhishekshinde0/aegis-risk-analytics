"""
AegisRisk — FastAPI Risk Analytics Microservice (v3.1)
======================================================
Exposes portfolio VaR/CVaR, Euler decomposition, stress testing, and live
Yahoo Finance calibration with Dual-Horizon EWMA, Newey-West, ERA & VRA.

Run locally:
    uvicorn src.api:app --reload --port 8000
"""

from typing import List, Literal, Optional
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.market_data import (
    DEFAULT_LIVE_MANDATE,
    calibrate_engine_from_prices,
    fetch_historical_prices,
)
from src.risk_engine import PortfolioRiskEngine, Position, RiskPolicyLimits


app = FastAPI(
    title="AegisRisk Enterprise Portfolio Risk API",
    version="3.1.0",
    description="Multi-asset VaR/CVaR, Cholesky Monte Carlo, Axioma V4 & MSCI USE4 Calibration, and Model Validation API.",
)


class PositionSchema(BaseModel):
    ticker: str = Field(..., min_length=1, max_length=16)
    name: str
    asset_class: str
    weight: float = Field(..., gt=0)
    volatility: float = Field(..., ge=0)
    expected_return: float
    beta: float = 1.0
    duration: float = 0.0


class LiveHoldingSchema(BaseModel):
    ticker: str = Field(..., min_length=1, max_length=16)
    name: str
    asset_class: str = "Equity"
    weight: float = Field(..., gt=0)
    duration: float = 0.0


class AnalyzeRequest(BaseModel):
    nav_millions: float = Field(100.0, gt=0)
    confidence: float = Field(0.99, gt=0.5, lt=1.0)
    horizon_days: int = Field(10, ge=1, le=252)
    mc_paths: int = Field(10_000, ge=500, le=100_000)
    seed: Optional[int] = 42
    positions: List[PositionSchema]


class LiveAnalyzeRequest(BaseModel):
    nav_millions: float = Field(100.0, gt=0)
    lookback: str = Field("2y", description="Yahoo Finance lookback window: 6mo, 1y, 2y, 5y")
    horizon_mode: Literal["short", "long"] = "short"
    confidence: float = Field(0.99, gt=0.5, lt=1.0)
    horizon_days: int = Field(10, ge=1, le=252)
    mc_paths: int = Field(10_000, ge=500, le=100_000)
    shrinkage: float = Field(0.15, ge=0.0, le=0.5)
    use_mad_winsor: bool = True
    use_era: bool = True
    use_vra: bool = True
    benchmark_ticker: str = "SPY"
    holdings: Optional[List[LiveHoldingSchema]] = None


class CustomShockRequest(BaseModel):
    nav_millions: float = Field(100.0, gt=0)
    equity_shock_pct: float = -20.0
    rate_shift_bps: float = 150.0
    credit_spread_bps: float = 200.0
    commodity_shock_pct: float = 10.0
    positions: List[PositionSchema]


@app.get("/health")
def health_check() -> dict:
    return {"status": "ok", "service": "aegis-risk-engine", "version": "3.1.0"}


@app.post("/api/v1/risk/analyze")
def analyze_portfolio(req: AnalyzeRequest) -> dict:
    try:
        positions = [Position(**p.model_dump()) for p in req.positions]
        engine = PortfolioRiskEngine(positions=positions, nav_millions=req.nav_millions)
        return engine.analyze(
            confidence=req.confidence,
            horizon_days=req.horizon_days,
            mc_paths=req.mc_paths,
            seed=req.seed,
            limits=RiskPolicyLimits(),
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/v1/risk/live")
def analyze_live_market_portfolio(req: LiveAnalyzeRequest) -> dict:
    """Pull live Yahoo Finance prices and run full Axioma V4 / MSCI USE4 calibration & validation."""
    try:
        mandate = [h.model_dump() for h in req.holdings] if req.holdings else DEFAULT_LIVE_MANDATE
        tickers = [m["ticker"] for m in mandate]
        prices = fetch_historical_prices(tickers=tickers, lookback=req.lookback)
        engine, _, snapshot = calibrate_engine_from_prices(
            prices=prices,
            mandate=mandate,
            nav_millions=req.nav_millions,
            benchmark_ticker=req.benchmark_ticker,
            horizon_mode=req.horizon_mode,
            shrinkage=req.shrinkage,
            use_mad_winsor=req.use_mad_winsor,
            use_era=req.use_era,
            use_vra=req.use_vra,
        )
        report = engine.analyze(
            confidence=req.confidence,
            horizon_days=req.horizon_days,
            mc_paths=req.mc_paths,
            seed=42,
            limits=RiskPolicyLimits(),
        )
        report["market_data"] = {
            "source": snapshot["source"],
            "as_of_date": snapshot["as_of_date"],
            "observations": snapshot["observations"],
            "horizon_mode": snapshot["horizon_mode"],
            "vra_multiplier": snapshot["vra_multiplier"],
            "era_enabled": snapshot["era_enabled"],
        }
        return report
    except (ImportError, RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/v1/risk/stress-test")
def custom_stress_test(req: CustomShockRequest) -> dict:
    try:
        positions = [Position(**p.model_dump()) for p in req.positions]
        engine = PortfolioRiskEngine(positions=positions, nav_millions=req.nav_millions)
        return engine.run_custom_shock(
            equity_shock_pct=req.equity_shock_pct,
            rate_shift_bps=req.rate_shift_bps,
            credit_spread_bps=req.credit_spread_bps,
            commodity_shock_pct=req.commodity_shock_pct,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


class OptimizeRequest(BaseModel):
    nav_millions: float = Field(100.0, gt=0)
    objective: Literal["min_variance", "max_sharpe", "risk_parity"] = "min_variance"
    positions: List[PositionSchema]


@app.post("/api/v1/risk/optimize")
def optimize_portfolio_weights(req: OptimizeRequest) -> dict:
    """Run constrained long-only Min-Variance, Max-Sharpe, or Risk Parity optimization."""
    try:
        positions = [Position(**p.model_dump()) for p in req.positions]
        engine = PortfolioRiskEngine(positions=positions, nav_millions=req.nav_millions)
        return engine.optimize_portfolio(objective=req.objective)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
