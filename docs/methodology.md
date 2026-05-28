# Methodology

## RT-DA Spread Target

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

## Leakage Control

The project treats leakage control as a first-order modeling requirement. Feature engineering avoids using information that would not have been known before the forecasted operating hour.

Controls include:

- Chronological train/test splits
- Lagged market, load, and generation features
- Rolling features computed from shifted historical values
- Load forecast selection based on forecast lead time
- No current-hour generation mix inputs in model feature columns
- Walk-forward validation that trains only on prior months

## TimeSeriesSplit Tuning

Tree-based models are tuned with `TimeSeriesSplit` on the training period. This preserves time order during cross-validation and avoids randomly mixing future observations into past training folds.

Tuned models include:

- Random Forest
- XGBoost
- LightGBM

Best parameters are saved to `outputs/best_model_params.json` and used by walk-forward validation.

## Monthly Walk-Forward Validation

Monthly walk-forward validation simulates repeated out-of-sample forecasting. For each test month, models are trained on an expanding historical window and evaluated on the next month.

The process saves:

- Monthly metrics
- Weighted overall metrics
- Hourly out-of-sample predictions

This validation is more realistic than a single static train/test split because every prediction is generated from past data only.

## Battery Dispatch Backtest

The battery backtest converts hourly model predictions into a rule-based arbitrage strategy. For each day, the strategy ranks predicted prices and selects charge/discharge windows subject to operational limits.

Battery constraints include:

- Power capacity
- Energy capacity
- Round-trip efficiency
- Initial, minimum, and maximum state of charge
- Degradation cost per MWh
- Minimum daily spread requirement
- Maximum charge and discharge hours per day

The backtest reports gross revenue, degradation cost, net revenue, state of charge, dispatch, trading hours, win rate, and drawdown. It also includes No Trade and Perfect Hindsight benchmarks for context.
