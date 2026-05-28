# PJM DA/RT Spread Forecasting & Battery Arbitrage Backtesting

## Project Overview

This project is a research-grade analytics framework for forecasting PJM Real-Time minus Day-Ahead LMP spreads and evaluating how those forecasts translate into battery arbitrage revenue. It combines market prices, load, weather, natural gas, and generation mix data with time-series validation and a constrained battery dispatch backtest.

The repository is designed as a portfolio project and a reusable experimentation framework. It is not a production trading system.

## Motivation

Battery storage value in organized power markets depends on both price volatility and the ability to anticipate profitable charge/discharge windows. PJM publishes rich market and system data, making it a useful setting for studying whether spread forecasts can improve storage dispatch relative to naive and perfect-hindsight benchmarks.

## Data Sources

The validated dashboard results use 2025 PJM Western Hub data and external explanatory variables:

- PJM Data Miner Day-Ahead LMP
- PJM Data Miner Real-Time LMP
- PJM Historical Load Forecast
- PJM Actual Metered Load
- PJM Generation by Fuel Type
- Open-Meteo historical weather data for a Western Hub regional proxy
- FRED/EIA Henry Hub natural gas spot price

Raw PJM and external data files are not included by default. The dashboard uses saved processed outputs, and data source instructions are provided in `docs/data_sources.md`.

## Methodology

The modeling target is the hourly Real-Time minus Day-Ahead LMP spread at PJM Western Hub:

```text
RT-DA spread = Real-Time LMP - Day-Ahead LMP
```

Rather than directly forecasting the outright Real-Time LMP level, this project forecasts the RT-DA spread because the Day-Ahead LMP is already known before real-time operation and provides a market-implied price benchmark. The model focuses on predicting how real-time market outcomes deviate from day-ahead expectations, which can reflect load forecast errors, weather-driven demand changes, fuel cost movements, generation mix, congestion conditions, and other real-time system uncertainties.

The predicted spread is converted into a predicted Real-Time LMP:

```text
Predicted RT LMP = Day-Ahead LMP + Predicted RT-DA spread
```

This predicted Real-Time LMP is used by the battery dispatch logic to identify expected low-price charging hours and high-price discharging hours. Actual Real-Time LMP is used only after the fact to calculate realized revenue, not to make dispatch decisions. This design helps avoid look-ahead bias and keeps the backtest closer to a realistic forecasting-and-dispatch workflow.

## Feature Engineering

Features include:

- Calendar variables such as hour, weekday/weekend, and month
- Lagged and rolling market-price features
- Lagged load forecast error and actual load features
- Weather proxy features such as temperature, humidity, wind, solar radiation, heating/cooling degree hours, and extreme-weather flags
- Henry Hub gas price levels and rolling/change features
- Lagged and rolling PJM generation mix share features

Current-hour generation mix is not used as a model input. Generation features are lagged or rolling to avoid look-ahead bias.

## Models

The framework compares:

- Naive 24-hour lag baseline
- Ridge Regression
- Random Forest
- XGBoost
- LightGBM
- Tuned Random Forest, XGBoost, and LightGBM variants

## Time-Series Validation

Model tuning uses `TimeSeriesSplit` on the training period only. Final validation uses monthly expanding-window walk-forward evaluation, where each test month is predicted using only prior historical data.

Saved walk-forward outputs are stored in `outputs/` and loaded by the dashboard.

## Battery Backtest

The battery strategy converts predicted RT prices into daily ranked charge/discharge hours subject to:

- Power capacity
- Energy capacity
- Round-trip efficiency
- Minimum and maximum state of charge
- Degradation cost
- Minimum daily spread requirement
- Maximum charge/discharge hours per day

The backtest reports gross revenue, degradation cost, net revenue, trading hours, win rate, and max drawdown. It also compares forecast-driven strategies to No Trade and Perfect Hindsight benchmarks.

## Key Results

On the validated 2025 walk-forward test period:

- Tuned XGBoost achieved the best weighted average walk-forward MAE among saved model results.
- Tuned LightGBM produced the highest forecast-driven net battery revenue in the saved strategy comparison.
- Perfect Hindsight remains a non-tradable upper bound and is shown only as context.

Exact results are available in the Streamlit dashboard and saved CSV files under `outputs/`.

## Streamlit Dashboard

The dashboard presents:

- Project overview and data diagnostics
- Hyperparameter tuning results
- Monthly walk-forward model validation
- Strategy backtest results
- Battery scenario analysis
- Experimental custom data upload and reusable pipeline runs

Run locally with:

```bash
streamlit run streamlit_app.py
```

## How to Run Locally

Create and activate a virtual environment, then install dependencies:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Launch the dashboard:

```bash
streamlit run streamlit_app.py
```

Optional pipeline commands:

```bash
python src\model_tuning.py
python src\walk_forward.py
python src\walk_forward_battery.py
python src\run_pipeline.py
```

## Custom Data / Run Pipeline

The Streamlit dashboard includes an experimental custom data tab. Users can upload DA/RT LMP CSVs and optional load, generation, weather, and gas files. Uploaded files are saved under:

```text
runs/<run_name>/raw/
runs/<run_name>/external/
runs/<run_name>/outputs/
```

Custom runs do not overwrite `outputs/`. Full TimeSeriesSplit tuning is not run automatically from the dashboard to keep runtime manageable. Walk-forward runs can fall back to the validated `outputs/best_model_params.json`.

## Limitations

- This is a research and portfolio project, not trading advice.
- Backtests are simplified and do not model all market participation rules, uplift, transaction costs, bidding constraints, or settlement details.
- Weather and fuel features are proxies and may not capture all real system drivers.
- Results depend on data quality, timestamp alignment, and the selected market node/hub.
- Perfect Hindsight is a benchmark only and is not tradable.

## Future Work

- Add richer custom dataset templates and validation examples.
- Expand support for additional PJM hubs/nodes.
- Add probabilistic forecasting and uncertainty-aware dispatch.
- Model ancillary service participation and more detailed battery degradation.
- Add automated dashboard tests for deployment.
