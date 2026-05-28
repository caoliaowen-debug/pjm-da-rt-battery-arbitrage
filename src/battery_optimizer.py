"""Battery dispatch decision helpers for arbitrage strategies."""

import pandas as pd

try:
    from src.data_loader import load_sample_data
    from src.features import create_features
    from src.models import run_model_comparison
except ImportError:
    from data_loader import load_sample_data
    from features import create_features
    from models import run_model_comparison


def run_battery_backtest(
    df,
    predicted_price_col="predicted_rt_lmp",
    power_mw=10.0,
    energy_mwh=40.0,
    efficiency=0.85,
    initial_soc_pct=0.50,
    soc_min_pct=0.10,
    soc_max_pct=0.90,
    degradation_cost_per_mwh=5.0,
    min_daily_spread_required=25.0,
    max_charge_hours_per_day=None,
    max_discharge_hours_per_day=None,
):
    """Backtest daily ranked-hour battery arbitrage dispatch."""
    result_df = df.sort_values("timestamp").reset_index(drop=True).copy()

    if predicted_price_col not in result_df.columns:
        raise ValueError(f"Missing required predicted price column: {predicted_price_col}")

    if power_mw <= 0:
        max_charge_hours = 0
        max_discharge_hours = 0
    else:
        battery_duration_hours = int(energy_mwh / power_mw)
        max_charge_hours = (
            battery_duration_hours
            if max_charge_hours_per_day is None
            else max_charge_hours_per_day
        )
        max_discharge_hours = (
            battery_duration_hours
            if max_discharge_hours_per_day is None
            else max_discharge_hours_per_day
        )

    max_charge_hours = max(0, int(max_charge_hours))
    max_discharge_hours = max(0, int(max_discharge_hours))

    result_df["dispatch_signal"] = "idle"
    for _, daily_df in result_df.groupby(result_df["timestamp"].dt.date):
        daily_prices = daily_df[predicted_price_col]
        daily_price_range = daily_prices.max() - daily_prices.min()

        if daily_price_range < min_daily_spread_required:
            continue

        ranked_daily_df = daily_df.sort_values(predicted_price_col)
        charge_index = ranked_daily_df.head(max_charge_hours).index
        discharge_index = ranked_daily_df.tail(max_discharge_hours).index.difference(
            charge_index
        )

        result_df.loc[charge_index, "dispatch_signal"] = "charge"
        result_df.loc[discharge_index, "dispatch_signal"] = "discharge"

    soc_mwh = initial_soc_pct * energy_mwh
    soc_min_mwh = soc_min_pct * energy_mwh
    soc_max_mwh = soc_max_pct * energy_mwh

    dispatch_values = []
    soc_mwh_values = []
    soc_pct_values = []
    gross_revenues = []
    degradation_costs = []
    net_revenues = []

    for row in result_df.itertuples(index=False):
        rt_lmp = row.rt_lmp

        dispatch_mw = 0.0
        gross_revenue = 0.0

        if row.dispatch_signal == "discharge" and soc_mwh > soc_min_mwh:
            available_discharge_mwh = max((soc_mwh - soc_min_mwh) * efficiency, 0.0)
            discharge_mwh = min(power_mw, available_discharge_mwh)

            dispatch_mw = discharge_mwh
            soc_mwh -= discharge_mwh / efficiency
            gross_revenue = discharge_mwh * rt_lmp

        elif row.dispatch_signal == "charge" and soc_mwh < soc_max_mwh:
            available_charge_mwh = max((soc_max_mwh - soc_mwh) / efficiency, 0.0)
            charge_mwh = min(power_mw, available_charge_mwh)

            dispatch_mw = -charge_mwh
            soc_mwh += charge_mwh * efficiency
            gross_revenue = -charge_mwh * rt_lmp

        degradation_cost = abs(dispatch_mw) * degradation_cost_per_mwh
        net_revenue = gross_revenue - degradation_cost

        dispatch_values.append(dispatch_mw)
        soc_mwh_values.append(soc_mwh)
        soc_pct_values.append(soc_mwh / energy_mwh)
        gross_revenues.append(gross_revenue)
        degradation_costs.append(degradation_cost)
        net_revenues.append(net_revenue)

    result_df["dispatch_mw"] = dispatch_values
    result_df["soc_mwh"] = soc_mwh_values
    result_df["soc_pct"] = soc_pct_values
    result_df["gross_revenue"] = gross_revenues
    result_df["degradation_cost"] = degradation_costs
    result_df["net_revenue"] = net_revenues
    result_df["cumulative_revenue"] = result_df["net_revenue"].cumsum()
    result_df["action"] = "Idle"
    result_df.loc[result_df["dispatch_mw"] < 0, "action"] = "Charge"
    result_df.loc[result_df["dispatch_mw"] > 0, "action"] = "Discharge"

    return result_df


def calculate_backtest_metrics(result_df: pd.DataFrame) -> dict[str, float]:
    """Calculate summary metrics for battery arbitrage backtest results."""
    running_max = result_df["cumulative_revenue"].cummax()
    drawdown = result_df["cumulative_revenue"] - running_max

    active_hours = result_df["dispatch_mw"] != 0
    active_result_df = result_df.loc[active_hours]
    if active_result_df.empty:
        trading_win_rate = 0.0
    else:
        trading_win_rate = (active_result_df["net_revenue"] > 0).mean() * 100

    charge_hours = int((result_df["dispatch_mw"] < 0).sum())
    discharge_hours = int((result_df["dispatch_mw"] > 0).sum())
    idle_hours = int((result_df["dispatch_mw"] == 0).sum())
    trading_hours = charge_hours + discharge_hours

    return {
        "total_gross_revenue": float(result_df["gross_revenue"].sum()),
        "total_degradation_cost": float(result_df["degradation_cost"].sum()),
        "total_net_revenue": float(result_df["net_revenue"].sum()),
        "average_hourly_revenue": float(result_df["net_revenue"].mean()),
        "trading_win_rate": float(trading_win_rate),
        "max_drawdown": float(drawdown.min()),
        "number_of_charge_hours": charge_hours,
        "number_of_discharge_hours": discharge_hours,
        "number_of_idle_hours": idle_hours,
        "number_of_trading_hours": trading_hours,
    }


if __name__ == "__main__":
    sample_df = load_sample_data()
    feature_df = create_features(sample_df)
    test_df, _ = run_model_comparison(feature_df)
    test_df["predicted_rt_lmp"] = test_df["da_lmp"] + test_df["pred_xgboost"]
    backtest_df = run_battery_backtest(test_df)
    metrics = calculate_backtest_metrics(backtest_df)

    selected_columns = [
        "timestamp",
        "rt_lmp",
        "pred_xgboost",
        "predicted_rt_lmp",
        "dispatch_signal",
        "action",
        "dispatch_mw",
        "soc_pct",
        "gross_revenue",
        "degradation_cost",
        "net_revenue",
        "cumulative_revenue",
    ]

    print(metrics)
    print(backtest_df[selected_columns].head(10))
