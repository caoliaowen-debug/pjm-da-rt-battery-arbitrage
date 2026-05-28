# Data Sources

This project uses publicly available market, system, weather, and fuel data to study PJM Western Hub DA/RT spread forecasting and battery arbitrage.

## PJM Data Miner DA/RT LMP

PJM Data Miner provides hourly Locational Marginal Price data for Day-Ahead and Real-Time markets. The validated results use Western Hub DA and RT LMP files aligned by timestamp.

Expected local filenames:

- `data/raw/pjm_da_lmp.csv`
- `data/raw/pjm_rt_lmp.csv`

The reusable pipeline also handles accidental `.csv.csv` extensions.

## PJM Historical Load Forecast

PJM Historical Load Forecast data is used to represent information that would have been available before the operating hour. The pipeline selects forecasts with sufficient lead time where possible to reduce look-ahead risk.

Expected local filename:

- `data/raw/pjm_load_forecast.csv`

## PJM Actual Metered Load

PJM Actual Metered Load provides realized system load. The feature pipeline uses lagged and rolling actual-load features, not future actual load.

Expected local filename:

- `data/raw/pjm_actual_load.csv`

## PJM Generation by Fuel Type

PJM Generation by Fuel Type data is used to build hourly generation mix features. Fuel categories are pivoted into generation shares such as gas, coal, nuclear, renewable, and thermal shares.

Expected local filename:

- `data/raw/pjm_generation_by_fuel.csv`

Only lagged and rolling generation mix features are used as model inputs.

## Open-Meteo Historical Weather Data

Open-Meteo historical weather data is used to construct a regional Western Hub weather proxy across nearby cities. Features include temperature, apparent temperature, humidity, wind speed, shortwave radiation, precipitation, heating degree hours, cooling degree hours, and extreme temperature flags.

Expected local filename:

- `data/external/weather_western_hub_2025.csv`

## FRED/EIA Henry Hub Gas Price

Henry Hub natural gas spot price is used as a fuel-market explanatory variable. The pipeline supports the FRED-style `DHHNGSP` column and creates daily price, change, and rolling average features.

Expected local filename:

- `data/external/henry_hub_2025.csv`

The reusable pipeline also handles accidental `.csv.csv` extensions.

## Repository Data Policy

Raw PJM and external files are excluded from version control by default. The dashboard is designed to load saved model and backtest outputs from `outputs/`, while raw-data recreation instructions remain documented here.
