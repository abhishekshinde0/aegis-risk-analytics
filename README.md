# AegisRisk — Enterprise Risk Analytics Platform (v3.1)

![Python](https://img.shields.io/badge/Python-3.10%2B-0f172a?style=flat-square)
![FastAPI](https://img.shields.io/badge/API-FastAPI-059669?style=flat-square)
![Market Data](https://img.shields.io/badge/Live%20Data-Yahoo%20Finance-7c3aed?style=flat-square)
![Frontend](https://img.shields.io/badge/Dashboard-GitHub%20Pages%20Ready-2563eb?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-64748b?style=flat-square)

**[Launch Live Interactive Dashboard →](https://abhishekshinde0.github.io/aegis-risk-analytics/)**

**AegisRisk** is a multi-asset institutional portfolio risk analytics prototype combining a **live Yahoo Finance calibration pipeline (`yfinance`)**, a **vectorized Python quantitative risk engine**, a **FastAPI REST microservice**, and a **zero-build interactive executive dashboard** (deployed directly on GitHub Pages).

Designed around production institutional standards drawn from **Basel III / FRTB**, **Axioma Robust Risk Model V4**, **Qontigo Risk Model Evaluation**, and **MSCI Barra USE4** methodologies.

---

## Key Capabilities

- **Institutional Covariance Calibration (`src/market_data.py`)**:
  - **MAD Outlier Winsorization (`4.5 MADs`)**: Robust return cleaning immune to outlier masking (Axioma V4).
  - **Dual-Horizon EWMA + Newey-West**: Separate volatility vs. correlation half-lives (`Short-Horizon: 63d/252d` vs. `Long-Horizon: 180d/504d`) with Bartlett-kernel autocorrelation adjustment.
  - **Eigenfactor Risk Adjustment (ERA)**: Monte Carlo eigenfactor de-biasing to eliminate under-prediction of risk in optimized portfolios (MSCI Barra USE4).
  - **Volatility Regime Adjustment (VRA)**: Cross-sectional standardized-return multiplier (`λ_VRA`) that adapts risk forecasts rapidly during volatility regime shifts without distorting correlations.
- **Triple-Method VaR, Active Risk & Portfolio Optimization (`src/risk_engine.py`)**:
  - Historical Simulation, Parametric Variance-Covariance, and Cholesky-Correlated Monte Carlo (`2,500–10,000` paths) across 1-day, 10-day (Basel), and 21-day horizons, plus Max Drawdown and Sortino Ratio.
  - **Active Risk vs. Benchmark**: Ex-Ante Tracking Error (`√[(w − w_b)ᵀ Σ (w − w_b)]`), Active Share, Active Beta, and Information Ratio against a 60/40 Strategic Benchmark (Qontigo / MSCI USE4).
  - **1-Click Portfolio Optimizer**: Long-only constrained **Minimum-Variance**, **Max Sharpe**, and **Risk Parity (Equal Risk Contribution)** optimizers with Shepard (2009) analytical optimization-bias diagnostics.
  - **Numeraire Currency Transform**: Switches reporting numeraire (`USD $ / INR ₹ / EUR € / GBP £`) with Axioma V4 §9.2 FX variance and FX-equity correlation adjustment.
- **PCA Eigenfactor Decomposition & Concentration Diagnostics**:
  - Full covariance eigendecomposition displaying variance explained per Principal Component, Systematic (Top-3 PCs) vs. Specific Risk split, **Herfindahl Effective N (`1 / Σwᵢ²`)**, and **Effective Number of Independent Bets (ENB)**.
- **Model Validation & Backtesting Suite**:
  - Out-of-sample **Bias Statistic** (`std(r_t / σ_t)`) with 95% CI `[1 − √(2/T), 1 + √(2/T)]`, **Rolling Bias Band Chart (`0.66 / 1.00 / 1.34`)**, **Kurtosis-Adjusted MRAD Benchmark Floor** (MSCI USE4 Fig. C2), **Model-Predicted Beta** (`wᵀQm / mᵀQm`), **Forecast Variability (`FC`)**, and **Induced Active Turnover (`≈ 6 × FC`)**.
- **Euler Component Risk Attribution, Stress Testing & Governance**:
  - Exact Marginal/Component VaR decomposition (summing strictly to 100%), 5 historical crisis scenarios (*2008 GFC, 2020 COVID-19, 2022 Rate-Hike Shock, EM/FX Contagion, Stagflation*), an interactive custom macro shock builder, live policy-limit monitoring (`PASS / WARNING / BREACH`), and a one-click Risk Committee executive brief generator.

---

## Repository Structure

```text
aegis-risk-analytics/
├── index.html                  # Self-contained interactive dashboard (GitHub Pages ready)
├── src/
│   ├── market_data.py          # Live yfinance pipeline: MAD, Dual-EWMA, Newey-West, ERA, VRA
│   ├── risk_engine.py          # Vectorized VaR/CVaR, Active Risk, Optimizer, PCA & Validation
│   └── api.py                  # FastAPI microservice (/api/v1/risk/live, /analyze, /optimize, /stress-test)
├── data/
│   └── sample_portfolio.csv    # Illustrative 9-asset global + India institutional mandate
├── tests/
│   └── test_risk_engine.py     # 11-test unit suite (Euler, MAD, ERA, VRA, Bias/MRAD, Active Risk, Optimizer, PCA)
├── requirements.txt
└── README.md
```

---

## Quick Start

### 1. Pull Live Market Data & Export Empirical Snapshot
```bash
pip install -r requirements.txt
python -m src.market_data --lookback 2y --horizon-mode short --export data/live_snapshot.json
```
Open `index.html` in your browser and click **Load Snapshot** to run the interactive dashboard on your live empirical covariance matrix, VRA multiplier, and rolling backtest validation results.

### 2. Run the FastAPI Risk Microservice
```bash
uvicorn src.api:app --reload --port 8000
# Open Swagger UI at http://localhost:8000/docs and test POST /api/v1/risk/live or /api/v1/risk/optimize
```

### 3. Run Unit Tests
```bash
python -m pytest -v
```

---

## Limits

- **Not a vendor model.** The methods are simplified versions of published Axioma, Qontigo and MSCI Barra techniques. Results have not been compared with those vendors' models. Risk is modelled on the assets themselves, not on a set of common factors.
- **The crisis scenarios are approximate.** Each applies one fixed shock per asset class, set in `src/risk_engine.py`. They do not replay actual daily market moves.
- **Fat tails are understated.** Parametric and Monte Carlo VaR both assume normal returns and share one covariance matrix, so agreement between them is not independent confirmation.
- **Ten-day historical VaR rests on little data.** Two years of prices gives about 500 overlapping windows, or roughly 50 independent ones, which is thin for a 99% estimate.
- **The backtest checks a simpler model.** It tests an EWMA forecast of the portfolio's own volatility with the regime adjustment, not the full covariance with Newey-West, shrinkage and eigenfactor adjustment.
- **Max Sharpe looks backwards.** With market data loaded, its expected returns are past average returns, which are poor forecasts.
- **The online dashboard opens on the latest saved market snapshot**, with its date in the badge at the top. Opened from disk, after Reset, or with your own CSV, it uses illustrative figures or assumed correlations, and its backtest is simulated.
- **Prices come from Yahoo Finance** and are not checked against a second source.

---

*Disclaimer: Built for analytical demonstration and educational purposes; does not constitute investment advice.*
