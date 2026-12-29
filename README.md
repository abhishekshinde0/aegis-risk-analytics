# Aegis Risk Analytics

Aegis Risk Analytics measures the risk of a multi-asset portfolio. It calculates value at risk, applies stress scenarios, optimises portfolio weights and validates the volatility forecast. The project comprises an interactive dashboard, a Python risk engine and a REST API.

**[Open the dashboard](https://abhishekshinde0.github.io/aegis-risk-analytics/)**

The global multi-asset portfolio uses Yahoo Finance prices and is updated every weekday. Users can also upload a portfolio as a CSV file, which is processed in the browser and is not uploaded to a server.

## Features

| Area | Coverage |
|---|---|
| Value at risk | Parametric, historical and Monte Carlo VaR and expected shortfall over 1, 10 and 21 days |
| Risk allocation | Marginal and component VaR by position and asset class |
| Active risk | Tracking error, active share, active beta and information ratio relative to a 60/40 benchmark |
| Optimisation | Long-only minimum-variance, maximum Sharpe ratio and risk parity portfolios |
| Stress testing | Five predefined scenarios and a user-defined scenario |
| Factor analysis | Principal components, effective number of positions, beta and duration |
| Model validation | Bias statistic, rolling deviation, forecast variability and predicted beta |
| Risk limits | Limit monitoring and a risk committee report |
| Currency | Reporting in USD, INR, EUR and GBP |

## Covariance model

- **Outlier treatment.** Daily returns are winsorised at 4.5 median absolute deviations.
- **Estimation.** Volatilities and correlations are estimated with separate exponentially weighted half-lives and a Newey-West adjustment.
- **Eigenfactor risk adjustment (ERA).** A Monte Carlo procedure corrects the under-prediction of risk in optimised portfolios.
- **Volatility regime adjustment (VRA).** Volatilities are scaled to recent market conditions without changing correlations.

The methods are simplified versions of techniques published by Axioma, Qontigo and MSCI Barra.

## Repository structure

```text
index.html                  Dashboard
src/market_data.py          Market data and covariance estimation
src/risk_engine.py          VaR, active risk, optimisation, factor analysis and validation
src/api.py                  REST API (FastAPI)
data/live_snapshot.json     Latest market data used by the dashboard
data/sample_portfolio.csv   Example of the portfolio upload format
tests/test_risk_engine.py   Automated tests
```

## Usage

Install the dependencies and update the market data:

```bash
pip install -r requirements.txt
python -m src.market_data --lookback 2y --horizon-mode short --export data/live_snapshot.json
```

Start the API, with documentation available at `http://localhost:8000/docs`:

```bash
uvicorn src.api:app --reload --port 8000
```

Run the tests:

```bash
python -m pytest -v
```

## Limitations

- **Comparison with vendor models.** Results have not been compared with the models of Axioma, Qontigo or MSCI Barra. Risk is modelled on the assets directly and not on a set of common factors.
- **Stress scenarios.** Each scenario applies one fixed shock per asset class, as defined in `src/risk_engine.py`. The scenarios do not replay historical daily market movements.
- **Return distribution.** Parametric and Monte Carlo VaR assume normal returns and share one covariance matrix. Tail losses may be understated, and agreement between the two methods is not independent confirmation.
- **Historical VaR.** Two years of prices provide approximately 500 overlapping ten-day windows, or 50 independent windows, which is limited for a 99% estimate.
- **Backtest.** The backtest evaluates an exponentially weighted forecast of portfolio volatility with the regime adjustment, and not the full covariance model.
- **Expected returns.** The maximum Sharpe ratio portfolio uses historical average returns, which are weak predictors of future returns.
- **Illustrative data.** The other portfolios and uploaded files use illustrative or assumed correlations, and their backtests are simulated.
- **Data source.** Prices are obtained from Yahoo Finance and are not verified against a second source.

## Author

Abhishek Shinde

This project is provided for informational purposes only and does not constitute investment advice.
