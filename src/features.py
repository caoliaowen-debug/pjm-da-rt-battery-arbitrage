"""Feature engineering helpers for DA/RT spread forecasting."""

import pandas as pd

try:
    from src.data_loader import load_real_pjm_dataset_with_load
except ImportError:
    from data_loader import load_real_pjm_dataset_with_load


def create_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create forecast-ready features from raw PJM sample market data."""
    feature_df = df.copy()
    feature_df = feature_df.sort_values("timestamp").reset_index(drop=True)

    neutral_defaults = {
        "load_forecast": 0,
        "actual_load": 0,
        "temperature": 65,
        "apparent_temperature": 65,
        "relative_humidity": 50,
        "wind_speed": 0,
        "shortwave_radiation": 0,
        "avg_temperature": 65,
        "max_temperature": 65,
        "min_temperature": 65,
        "avg_apparent_temperature": 65,
        "avg_relative_humidity": 50,
        "avg_wind_speed": 0,
        "avg_shortwave_radiation": 0,
        "avg_precipitation": 0,
        "extreme_heat_flag": 0,
        "extreme_cold_flag": 0,
        "gas_price": 0,
        "gas_price_change_1d": 0,
        "gas_price_rolling_7d": 0,
        "gas_price_rolling_30d": 0,
        "coal_generation_mw": 0,
        "gas_generation_mw": 0,
        "hydro_generation_mw": 0,
        "nuclear_generation_mw": 0,
        "oil_generation_mw": 0,
        "solar_generation_mw": 0,
        "wind_generation_mw": 0,
        "other_generation_mw": 0,
        "total_generation_mw": 0,
        "gas_share": 0,
        "coal_share": 0,
        "nuclear_share": 0,
        "wind_share": 0,
        "solar_share": 0,
        "renewable_generation_mw": 0,
        "renewable_share": 0,
        "thermal_generation_mw": 0,
        "thermal_share": 0,
    }
    for column, default_value in neutral_defaults.items():
        if column not in feature_df.columns:
            feature_df[column] = default_value
        feature_df[column] = (
            pd.to_numeric(feature_df[column], errors="coerce").fillna(default_value)
        )

    if "cooling_degree_hour" not in feature_df.columns:
        feature_df["cooling_degree_hour"] = (feature_df["avg_temperature"] - 65).clip(
            lower=0
        )
    if "heating_degree_hour" not in feature_df.columns:
        feature_df["heating_degree_hour"] = (65 - feature_df["avg_temperature"]).clip(
            lower=0
        )

    feature_df["rt_da_spread"] = feature_df["rt_lmp"] - feature_df["da_lmp"]
    if {"actual_load", "load_forecast"}.issubset(feature_df.columns):
        feature_df["load_forecast_error"] = (
            feature_df["actual_load"] - feature_df["load_forecast"]
        )
    else:
        feature_df["load_forecast_error"] = 0

    feature_df["hour"] = feature_df["timestamp"].dt.hour
    feature_df["day_of_week"] = feature_df["timestamp"].dt.dayofweek
    feature_df["month"] = feature_df["timestamp"].dt.month
    feature_df["is_weekend"] = feature_df["day_of_week"].isin([5, 6]).astype(int)

    feature_df["lag_spread_1h"] = feature_df["rt_da_spread"].shift(1)
    feature_df["lag_spread_24h"] = feature_df["rt_da_spread"].shift(24)
    feature_df["lag_da_lmp_24h"] = feature_df["da_lmp"].shift(24)
    feature_df["lag_actual_load_1h"] = feature_df["actual_load"].shift(1)
    feature_df["lag_actual_load_24h"] = feature_df["actual_load"].shift(24)
    feature_df["lag_temperature_24h"] = feature_df["temperature"].shift(24)
    feature_df["lag_avg_temperature_24h"] = feature_df["avg_temperature"].shift(24)
    feature_df["lag_cooling_degree_hour_24h"] = feature_df[
        "cooling_degree_hour"
    ].shift(24)
    feature_df["lag_heating_degree_hour_24h"] = feature_df[
        "heating_degree_hour"
    ].shift(24)
    feature_df["lag_avg_wind_speed_24h"] = feature_df["avg_wind_speed"].shift(24)
    feature_df["lag_avg_shortwave_radiation_24h"] = feature_df[
        "avg_shortwave_radiation"
    ].shift(24)
    feature_df["lag_load_forecast_error_1h"] = feature_df[
        "load_forecast_error"
    ].shift(1)
    feature_df["lag_load_forecast_error_24h"] = feature_df[
        "load_forecast_error"
    ].shift(24)
    feature_df["lag_gas_share_1h"] = feature_df["gas_share"].shift(1)
    feature_df["lag_gas_share_24h"] = feature_df["gas_share"].shift(24)
    feature_df["lag_renewable_share_1h"] = feature_df["renewable_share"].shift(1)
    feature_df["lag_renewable_share_24h"] = feature_df["renewable_share"].shift(24)
    feature_df["lag_thermal_share_1h"] = feature_df["thermal_share"].shift(1)
    feature_df["lag_thermal_share_24h"] = feature_df["thermal_share"].shift(24)

    # Shift first so rolling statistics only use information available before
    # the current timestamp.
    shifted_spread = feature_df["rt_da_spread"].shift(1)
    feature_df["rolling_spread_mean_24h"] = shifted_spread.rolling(window=24).mean()
    feature_df["rolling_spread_std_24h"] = shifted_spread.rolling(window=24).std()
    shifted_load_error = feature_df["load_forecast_error"].shift(1)
    feature_df["rolling_load_error_mean_24h"] = shifted_load_error.rolling(
        window=24
    ).mean()
    feature_df["rolling_load_error_std_24h"] = shifted_load_error.rolling(
        window=24
    ).std()
    shifted_temperature = feature_df["temperature"].shift(1)
    feature_df["rolling_temperature_mean_24h"] = shifted_temperature.rolling(
        window=24
    ).mean()
    feature_df["rolling_temperature_std_24h"] = shifted_temperature.rolling(
        window=24
    ).std()
    shifted_avg_temperature = feature_df["avg_temperature"].shift(1)
    feature_df["rolling_avg_temperature_mean_24h"] = (
        shifted_avg_temperature.rolling(window=24).mean()
    )
    feature_df["rolling_avg_temperature_std_24h"] = (
        shifted_avg_temperature.rolling(window=24).std()
    )
    shifted_gas_share = feature_df["gas_share"].shift(1)
    feature_df["rolling_gas_share_mean_24h"] = shifted_gas_share.rolling(
        window=24
    ).mean()
    shifted_renewable_share = feature_df["renewable_share"].shift(1)
    feature_df["rolling_renewable_share_mean_24h"] = (
        shifted_renewable_share.rolling(window=24).mean()
    )
    shifted_thermal_share = feature_df["thermal_share"].shift(1)
    feature_df["rolling_thermal_share_mean_24h"] = shifted_thermal_share.rolling(
        window=24
    ).mean()

    required_feature_columns = [
        "lag_spread_1h",
        "lag_spread_24h",
        "lag_da_lmp_24h",
        "lag_actual_load_1h",
        "lag_actual_load_24h",
        "lag_temperature_24h",
        "lag_avg_temperature_24h",
        "lag_cooling_degree_hour_24h",
        "lag_heating_degree_hour_24h",
        "lag_avg_wind_speed_24h",
        "lag_avg_shortwave_radiation_24h",
        "lag_load_forecast_error_1h",
        "lag_load_forecast_error_24h",
        "lag_gas_share_1h",
        "lag_gas_share_24h",
        "lag_renewable_share_1h",
        "lag_renewable_share_24h",
        "lag_thermal_share_1h",
        "lag_thermal_share_24h",
        "rolling_spread_mean_24h",
        "rolling_spread_std_24h",
        "rolling_load_error_mean_24h",
        "rolling_load_error_std_24h",
        "rolling_temperature_mean_24h",
        "rolling_temperature_std_24h",
        "rolling_avg_temperature_mean_24h",
        "rolling_avg_temperature_std_24h",
        "rolling_gas_share_mean_24h",
        "rolling_renewable_share_mean_24h",
        "rolling_thermal_share_mean_24h",
    ]
    feature_df = feature_df.dropna(subset=required_feature_columns).reset_index(
        drop=True
    )

    return feature_df


if __name__ == "__main__":
    pjm_df = load_real_pjm_dataset_with_load()
    features_df = create_features(pjm_df)

    selected_columns = [
        "timestamp",
        "da_lmp",
        "rt_lmp",
        "rt_da_spread",
    ]

    print(f"Shape: {features_df.shape}")
    print(features_df[selected_columns].head())
    print(f"Missing values: {features_df.isna().sum().sum()}")
