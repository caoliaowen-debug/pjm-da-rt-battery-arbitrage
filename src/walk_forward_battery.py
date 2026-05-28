"""Battery backtest using out-of-sample walk-forward model predictions."""

from pathlib import Path

import pandas as pd

try:
    from src.battery_optimizer import calculate_backtest_metrics, run_battery_backtest
    from src.data_loader import load_real_pjm_dataset_with_load
except ImportError:
    from battery_optimizer import calculate_backtest_metrics, run_battery_backtest
    from data_loader import load_real_pjm_dataset_with_load


PREDICTIONS_PATH = Path("outputs/walk_forward_predictions.csv")
RESULTS_PATH = Path("outputs/walk_forward_battery_backtest_results.csv")
LOGS_PATH = Path("outputs/walk_forward_battery_trading_logs.csv")
PREDICTION_COLUMNS = [
    "pred_naive",
    "pred_ridge",
    "pred_tuned_rf",
    "pred_tuned_xgboost",
    "pred_tuned_lightgbm",
]
MODEL_LABELS = {
    "pred_naive": "Naive",
    "pred_ridge": "Ridge",
    "pred_tuned_rf": "Tuned Random Forest",
    "pred_tuned_xgboost": "Tuned XGBoost",
    "pred_tuned_lightgbm": "Tuned LightGBM",
}
BATTERY_PARAMS = {
    "power_mw": 10.0,
    "energy_mwh": 40.0,
    "efficiency": 0.85,
    "initial_soc_pct": 0.50,
    "soc_min_pct": 0.10,
    "soc_max_pct": 0.90,
    "degradation_cost_per_mwh": 5.0,
    "min_daily_spread_required": 25.0,
    "max_charge_hours_per_day": 4,
    "max_discharge_hours_per_day": 4,
}


def load_backtest_dataset(
    output_dir: str = "outputs",
    raw_dir: str = "data/raw",
    external_dir: str = "data/external",
) -> pd.DataFrame:
    """Merge walk-forward predictions with observed market prices."""
    predictions_path = Path(output_dir) / "walk_forward_predictions.csv"
    if not predictions_path.exists():
        raise FileNotFoundError(
            f"Missing walk-forward prediction file: {predictions_path}. "
            "Run src/walk_forward.py first."
        )

    predictions_df = pd.read_csv(predictions_path, parse_dates=["timestamp"])
    market_df = load_real_pjm_dataset_with_load(raw_dir=raw_dir, external_dir=external_dir)
    market_df = market_df[["timestamp", "da_lmp", "rt_lmp"]].copy()
    market_df["rt_da_spread"] = market_df["rt_lmp"] - market_df["da_lmp"]

    backtest_df = predictions_df.merge(market_df, on="timestamp", how="left")
    missing_prices = backtest_df[["da_lmp", "rt_lmp", "rt_da_spread"]].isna().sum()
    if missing_prices.sum() > 0:
        raise ValueError(f"Missing market prices after merge: {missing_prices.to_dict()}")

    return backtest_df.sort_values("timestamp").reset_index(drop=True)


def summarize_backtest(model_name: str, backtest_df: pd.DataFrame) -> dict:
    """Convert battery optimizer metrics into output table columns."""
    metrics = calculate_backtest_metrics(backtest_df)
    return {
        "Model": model_name,
        "Total Gross Revenue": metrics["total_gross_revenue"],
        "Total Degradation Cost": metrics["total_degradation_cost"],
        "Total Net Revenue": metrics["total_net_revenue"],
        "Trading Win Rate": metrics["trading_win_rate"],
        "Max Drawdown": metrics["max_drawdown"],
        "Charge Hours": metrics["number_of_charge_hours"],
        "Discharge Hours": metrics["number_of_discharge_hours"],
        "Idle Hours": metrics["number_of_idle_hours"],
        "Trading Hours": metrics["number_of_trading_hours"],
    }


def run_walk_forward_battery_backtest(
    output_dir: str = "outputs",
    raw_dir: str = "data/raw",
    external_dir: str = "data/external",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run battery backtests for walk-forward predictions and benchmarks."""
    base_df = load_backtest_dataset(
        output_dir=output_dir,
        raw_dir=raw_dir,
        external_dir=external_dir,
    )
    summary_rows = []
    log_frames = []

    for prediction_col in PREDICTION_COLUMNS:
        model_name = MODEL_LABELS[prediction_col]
        model_df = base_df.copy()
        model_df["predicted_rt_lmp"] = model_df["da_lmp"] + model_df[prediction_col]
        backtest_df = run_battery_backtest(
            model_df,
            predicted_price_col="predicted_rt_lmp",
            **BATTERY_PARAMS,
        )
        summary_rows.append(summarize_backtest(model_name, backtest_df))
        backtest_df["Model"] = model_name
        log_frames.append(backtest_df)

    no_trade_row = {
        "Model": "No Trade Benchmark",
        "Total Gross Revenue": 0.0,
        "Total Degradation Cost": 0.0,
        "Total Net Revenue": 0.0,
        "Trading Win Rate": 0.0,
        "Max Drawdown": 0.0,
        "Charge Hours": 0,
        "Discharge Hours": 0,
        "Idle Hours": len(base_df),
        "Trading Hours": 0,
    }
    summary_rows.append(no_trade_row)

    hindsight_df = base_df.copy()
    hindsight_df["actual_rt_price_signal"] = hindsight_df["rt_lmp"]
    hindsight_backtest_df = run_battery_backtest(
        hindsight_df,
        predicted_price_col="actual_rt_price_signal",
        **BATTERY_PARAMS,
    )
    summary_rows.append(
        summarize_backtest(
            "Perfect Hindsight Upper Bound (non-tradable)",
            hindsight_backtest_df,
        )
    )
    hindsight_backtest_df["Model"] = "Perfect Hindsight Upper Bound (non-tradable)"
    log_frames.append(hindsight_backtest_df)

    results_df = pd.DataFrame(summary_rows)
    logs_df = pd.concat(log_frames, ignore_index=True)

    output_path = Path(output_dir)
    results_path = output_path / "walk_forward_battery_backtest_results.csv"
    logs_path = output_path / "walk_forward_battery_trading_logs.csv"
    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(results_path, index=False)
    logs_df.to_csv(logs_path, index=False)

    best_model = results_df.loc[
        ~results_df["Model"].str.contains("Benchmark|Hindsight", regex=True)
    ].sort_values("Total Net Revenue", ascending=False).iloc[0]
    lowest_drawdown_model = results_df.loc[
        ~results_df["Model"].str.contains("Benchmark|Hindsight", regex=True)
    ].sort_values("Max Drawdown", ascending=False).iloc[0]
    benchmark_df = results_df.loc[
        results_df["Model"].str.contains("Benchmark|Hindsight", regex=True)
    ]

    print("Strategy comparison table:")
    print(results_df.to_string(index=False))
    print(
        "Best model by total net revenue: "
        f"{best_model['Model']} ({best_model['Total Net Revenue']:.2f})"
    )
    print(
        "Model with lowest max drawdown: "
        f"{lowest_drawdown_model['Model']} ({lowest_drawdown_model['Max Drawdown']:.2f})"
    )
    print("Benchmark comparison:")
    print(benchmark_df.to_string(index=False))
    print(f"Saved summary results to: {results_path}")
    print(f"Saved hourly trading logs to: {logs_path}")

    return results_df, logs_df


if __name__ == "__main__":
    run_walk_forward_battery_backtest()
