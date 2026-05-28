"""Forecasting model interfaces for RT - DA price spreads."""

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

try:
    from src.data_loader import load_real_pjm_dataset_with_load
    from src.features import create_features
except ImportError:
    from data_loader import load_real_pjm_dataset_with_load
    from features import create_features


TARGET_COLUMN = "rt_da_spread"


def get_feature_columns(df: pd.DataFrame | None = None) -> list[str]:
    """Return the model input columns used for spread forecasting."""
    feature_columns = [
        "da_lmp",
        "load_forecast",
        "temperature",
        "apparent_temperature",
        "relative_humidity",
        "wind_speed",
        "shortwave_radiation",
        "avg_temperature",
        "max_temperature",
        "min_temperature",
        "avg_apparent_temperature",
        "avg_relative_humidity",
        "avg_wind_speed",
        "avg_shortwave_radiation",
        "avg_precipitation",
        "cooling_degree_hour",
        "heating_degree_hour",
        "extreme_heat_flag",
        "extreme_cold_flag",
        "lag_temperature_24h",
        "rolling_temperature_mean_24h",
        "rolling_temperature_std_24h",
        "lag_avg_temperature_24h",
        "rolling_avg_temperature_mean_24h",
        "rolling_avg_temperature_std_24h",
        "lag_cooling_degree_hour_24h",
        "lag_heating_degree_hour_24h",
        "lag_avg_wind_speed_24h",
        "lag_avg_shortwave_radiation_24h",
        "gas_price",
        "gas_price_change_1d",
        "gas_price_rolling_7d",
        "gas_price_rolling_30d",
        "lag_gas_share_1h",
        "lag_gas_share_24h",
        "lag_renewable_share_1h",
        "lag_renewable_share_24h",
        "lag_thermal_share_1h",
        "lag_thermal_share_24h",
        "rolling_gas_share_mean_24h",
        "rolling_renewable_share_mean_24h",
        "rolling_thermal_share_mean_24h",
        "lag_actual_load_1h",
        "lag_actual_load_24h",
        "lag_load_forecast_error_1h",
        "lag_load_forecast_error_24h",
        "rolling_load_error_mean_24h",
        "rolling_load_error_std_24h",
        "hour",
        "day_of_week",
        "month",
        "is_weekend",
        "lag_spread_1h",
        "lag_spread_24h",
        "lag_da_lmp_24h",
        "rolling_spread_mean_24h",
        "rolling_spread_std_24h",
    ]

    if df is None:
        return feature_columns

    return [column for column in feature_columns if column in df.columns]


def get_available_feature_columns(df: pd.DataFrame) -> list[str]:
    """Return configured model input columns that exist in a feature DataFrame."""
    return get_feature_columns(df)


def time_series_train_test_split(
    df: pd.DataFrame, test_size: float = 0.3
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split a time-ordered DataFrame into train and test sets without shuffling."""
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1.")

    ordered_df = df.sort_values("timestamp").reset_index(drop=True)
    split_index = int(len(ordered_df) * (1 - test_size))

    train_df = ordered_df.iloc[:split_index].copy()
    test_df = ordered_df.iloc[split_index:].copy()

    return train_df, test_df


def naive_predict(test_df: pd.DataFrame) -> pd.Series:
    """Use the same-hour prior-day spread as a naive forecast."""
    return test_df["lag_spread_24h"]


def train_ridge_model(train_df: pd.DataFrame) -> Pipeline:
    """Train a standardized Ridge regression model."""
    feature_columns = get_available_feature_columns(train_df)
    model = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("ridge", Ridge()),
        ]
    )
    model.fit(train_df[feature_columns], train_df[TARGET_COLUMN])

    return model


def train_xgboost_model(train_df: pd.DataFrame) -> XGBRegressor:
    """Train an XGBoost spread forecasting model."""
    feature_columns = get_available_feature_columns(train_df)
    model = XGBRegressor(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        objective="reg:squarederror",
    )
    model.fit(train_df[feature_columns], train_df[TARGET_COLUMN])

    return model


def train_random_forest_model(train_df: pd.DataFrame) -> RandomForestRegressor:
    """Train a Random Forest spread forecasting model."""
    feature_columns = get_available_feature_columns(train_df)
    model = RandomForestRegressor(
        n_estimators=300,
        max_depth=10,
        min_samples_leaf=3,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(train_df[feature_columns], train_df[TARGET_COLUMN])

    return model


def train_lightgbm_model(train_df: pd.DataFrame) -> LGBMRegressor:
    """Train a LightGBM spread forecasting model."""
    feature_columns = get_available_feature_columns(train_df)
    model = LGBMRegressor(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        objective="regression",
        verbosity=-1,
    )
    model.fit(train_df[feature_columns], train_df[TARGET_COLUMN])

    return model


def predict_model(model, test_df: pd.DataFrame) -> np.ndarray:
    """Generate predictions for a fitted model."""
    return model.predict(test_df[get_available_feature_columns(test_df)])


def evaluate_predictions(y_true, y_pred) -> dict[str, float]:
    """Evaluate forecast error and spread direction accuracy."""
    y_true_array = np.asarray(y_true)
    y_pred_array = np.asarray(y_pred)

    directional_accuracy = np.mean(
        np.sign(y_true_array) == np.sign(y_pred_array)
    ) * 100

    return {
        "MAE": mean_absolute_error(y_true_array, y_pred_array),
        "RMSE": np.sqrt(mean_squared_error(y_true_array, y_pred_array)),
        "Directional Accuracy": directional_accuracy,
    }


def run_model_comparison(
    feature_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Train and evaluate spread forecasting models."""
    train_df, test_df = time_series_train_test_split(feature_df)
    test_df = test_df.copy()

    ridge_model = train_ridge_model(train_df)
    random_forest_model = train_random_forest_model(train_df)
    xgboost_model = train_xgboost_model(train_df)
    lightgbm_model = train_lightgbm_model(train_df)

    test_df["pred_naive"] = naive_predict(test_df).to_numpy()
    test_df["pred_ridge"] = predict_model(ridge_model, test_df)
    test_df["pred_rf"] = predict_model(random_forest_model, test_df)
    test_df["pred_xgboost"] = predict_model(xgboost_model, test_df)
    test_df["pred_lightgbm"] = predict_model(lightgbm_model, test_df)

    metrics = []
    for model_name, prediction_column in [
        ("Naive", "pred_naive"),
        ("Ridge", "pred_ridge"),
        ("Random Forest", "pred_rf"),
        ("XGBoost", "pred_xgboost"),
        ("LightGBM", "pred_lightgbm"),
    ]:
        model_metrics = evaluate_predictions(
            test_df[TARGET_COLUMN], test_df[prediction_column]
        )
        metrics.append({"model": model_name, **model_metrics})

    metrics_df = pd.DataFrame(metrics)

    return test_df, metrics_df


if __name__ == "__main__":
    pjm_df = load_real_pjm_dataset_with_load()
    feature_df = create_features(pjm_df)
    test_results_df, metrics_df = run_model_comparison(feature_df)

    selected_columns = [
        "timestamp",
        "rt_da_spread",
        "pred_naive",
        "pred_ridge",
        "pred_rf",
        "pred_xgboost",
        "pred_lightgbm",
    ]

    print(metrics_df)
    print(f"Feature DataFrame shape: {feature_df.shape}")
    print(f"Feature columns used: {get_available_feature_columns(feature_df)}")
    print(f"Missing values: {feature_df.isna().sum().sum()}")
    print(test_results_df[selected_columns].head())
