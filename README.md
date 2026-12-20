# AegisRisk — Enterprise Portfolio Risk Analytics Platform (v3.0)

![Python](https://img.shields.io/badge/Python-3.10%2B-0f172a?style=flat-square)
![FastAPI](https://img.shields.io/badge/API-FastAPI-059669?style=flat-square)
![Market Data](https://img.shields.io/badge/Live%20Data-Yahoo%20Finance-7c3aed?style=flat-square)
![Frontend](https://img.shields.io/badge/Dashboard-GitHub%20Pages%20Ready-2563eb?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-64748b?style=flat-square)

**AegisRisk** is a multi-asset institutional portfolio risk analytics prototype combining a **live Yahoo Finance calibration pipeline (`yfinance`)**, a **vectorized Python quantitative risk engine**, a **FastAPI REST microservice**, and a **zero-build interactive executive dashboard** (deployable directly on GitHub Pages).

Designed around production institutional standards drawn from **Basel III / FRTB**, **Axioma Robust Risk Model V4**, **Qontigo Risk Model Evaluation**, and **MSCI Barra USE4** methodologies.

---

## Key Capabilities

- **Institutional Covariance Calibration (`src/market_data.py`)**:
  - **MAD Outlier Winsorization (`4.5 MADs`)**: Robust return cleaning immune to outlier masking (Axioma V4).
  - **Dual-Horizon EWMA + Newey-West**: Separate volatility vs. correlation half-lives (`Short-Horizon: 63d/252d` vs. `Long-Horizon: 180d/504d`) with Bartlett-kernel autocorrelation adjustment.
  - **Eigenfactor Risk Adjustment (ERA)**: Monte Carlo eigenfactor de-biasing to eliminate under-prediction of risk in optimized portfolios (MSCI Barra USE4).
  - **Volatility Regime Adjustment (VRA)**: Cross-sectional standardized-return multiplier (`λ_VRA`) that adapts risk forecasts rapidly during volatility regime shifts without distorting correlations.
- **Triple-Method VaR & Expected Shortfall (CVaR)**: Historical Simulation, Parametric Variance-Covariance, and Cholesky-Correlated Monte Carlo (`2,500–10,000` paths) across 1-day, 10-day (Basel), and 21-day horizons, plus Max Drawdown and Sortino Ratio.
- **Model Validation & Backtesting Suite**: Evaluates out-of-sample **Bias Statistic** (`std(r_t / σ_t)`) against its 95% confidence interval `[1 − √(2/T), 1 + √(2/T)]`, **Rolling MRAD**, **Model-Predicted Beta** (`wᵀQm / mᵀQm`), **Forecast Variability (`FC`)**, and **Induced Active Turnover (`≈ 6 × FC`)**.
- **Euler Component Risk Attribution & Stress Testing**: Exact Marginal/Component VaR decomposition (summing strictly to 100%) plus 5 historical crisis scenarios (*2008 GFC, 2020 COVID-19, 2022 Rate-Hike Shock, EM/FX Contagion, Stagflation*) and an interactive custom macro shock builder.
- **Automated Governance & Risk Committee Brief**: Live policy-limit monitoring (`PASS / WARNING / BREACH`) with a one-click executive risk memo generator and JSON/CSV import-export.

---

## Repository Structure

```text
aegis-portfolio-risk-analytics/
├── index.html                  # Self-contained interactive dashboard (GitHub Pages ready)
├── src/
│   ├── market_data.py          # Live yfinance pipeline: MAD, Dual-EWMA, Newey-West, ERA, VRA
│   ├── risk_engine.py          # Vectorized VaR/CVaR, Euler attribution & Bias/MRAD validation
│   └── api.py                  # FastAPI microservice (/api/v1/risk/live, /analyze, /stress-test)
├── data/
│   └── sample_portfolio.csv    # Illustrative 9-asset global + India institutional mandate
├── tests/
│   └── test_risk_engine.py     # Unit test suite (Euler additivity, MAD, ERA, VRA, Bias/MRAD)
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
# Open Swagger UI at http://localhost:8000/docs and test POST /api/v1/risk/live
```

### 3. Run Unit Tests
```bash
pytest -v
```

---

## Suggested CV Bullet Points

- **Built AegisRisk, an institutional multi-asset portfolio risk analytics prototype (Python/FastAPI + interactive GitHub Pages workbench)** ingesting live Yahoo Finance feeds (`yfinance`) with MAD outlier winsorization, Dual-Horizon EWMA + Newey-West covariance, MSCI USE4-style Eigenfactor Risk Adjustment (ERA), and Volatility Regime Adjustment (VRA).
- **Implemented out-of-sample risk-model validation and governance workflows** featuring Bias Statistic testing with 95% confidence bands, Rolling MRAD, Forecast Variability / Induced Turnover (`6×FC`), Euler Component VaR attribution, 5 macro stress regimes, and automated Risk Committee briefs backed by a verified `pytest` suite.

---

*Disclaimer: Built for analytical demonstration and educational purposes; does not constitute investment advice.*
