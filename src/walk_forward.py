"""Monthly walk-forward validation for PJM spread forecasting models."""

import json
from pathlib import Path

import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

try:
    from src.data_loader import load_real_pjm_dataset_with_load
    from src.features import create_features
    from src.models import TARGET_COLUMN, evaluate_predictions, get_feature_columns
except ImportError:
    from data_loader import load_real_pjm_dataset_with_load
    from features import create_features
    from models import TARGET_COLUMN, evaluate_predictions, get_feature_columns


PARAMS_PATH = Path("outputs/best_model_params.json")
MONTHLY_METRICS_PATH = Path("outputs/walk_forward_monthly_metrics.csv")
OVERALL_METRICS_PATH = Path("outputs/walk_forward_overall_metrics.csv")
PREDICTIONS_PATH = Path("outputs/walk_forward_predictions.csv")
RANDOM_STATE = 42
DEFAULT_BEST_PARAMS = {
    "Tuned Random Forest": {
        "n_estimators": 300,
        "max_depth": 10,
        "min_samples_leaf": 3,
    },
    "Tuned XGBoost": {
        "n_estimators": 300,
        "max_depth": 4,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
    },
    "Tuned LightGBM": {
        "n_estimators": 300,
        "max_depth": 4,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
    },
}


def load_best_params(path: Path = PARAMS_PATH) -> dict:
    """Load tuned model parameters from Phase 11A."""
    if not path.exists():
        raise FileNotFoundError(
            f"Missing tuned parameter file: {path}. Run src/model_tuning.py first."
        )
    return json.loads(path.read_text(encoding="utf-8"))


def load_best_params_with_fallback(
    output_dir: str = "outputs",
    best_params_path: str | Path | None = None,
) -> tuple[dict, Path | None]:
    """Load tuned params from a preferred path, then defaults if unavailable."""
    candidate_paths = []
    if best_params_path is not None:
        candidate_paths.append(Path(best_params_path))
    candidate_paths.append(Path(output_dir) / "best_model_params.json")
    candidate_paths.append(PARAMS_PATH)

    seen_paths = set()
    for path in candidate_paths:
        if path in seen_paths:
            continue
        seen_paths.add(path)
        if path.exists():
            print(f"Using best model params from: {path}")
            return load_best_params(path), path

    print("No best_model_params.json found. Using built-in default model settings.")
    return DEFAULT_BEST_PARAMS, None


def build_models(best_params: dict) -> dict:
    """Build fresh model instances for one walk-forward window."""
    rf_params = best_params["Tuned Random Forest"]
    xgb_params = best_params["Tuned XGBoost"]
    lgbm_params = best_params["Tuned LightGBM"]

    return {
        "Ridge": Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                ("ridge", Ridge()),
            ]
        ),
        "Tuned Random Forest": RandomForestRegressor(
            **rf_params,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "Tuned XGBoost": XGBRegressor(
            **xgb_params,
            random_state=RANDOM_STATE,
            objective="reg:squarederror",
            n_jobs=-1,
        ),
        "Tuned LightGBM": LGBMRegressor(
            **lgbm_params,
            random_state=RANDOM_STATE,
            objective="regression",
            verbosity=-1,
            subsample_freq=1,
            n_jobs=-1,
        ),
    }


def iter_monthly_windows() -> list[tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp]]:
    """Return expanding monthly train/test windows for Apr-Dec 2025."""
    windows = []
    for month in range(4, 13):
        test_start = pd.Timestamp(year=2025, month=month, day=1)
        test_end = test_start + pd.offsets.MonthEnd(0)
        train_end = test_start - pd.Timedelta(hours=1)
        windows.append((pd.Timestamp("2025-01-02"), train_end, test_end))
    return windows


def weighted_overall_metrics(monthly_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate monthly metrics using test-row counts as weights."""
    rows = []
    for model_name, model_df in monthly_df.groupby("model"):
        weights = model_df["test_rows"]
        rows.append(
            {
                "model": model_name,
                "weighted_average_mae": (
                    model_df["MAE"] * weights
                ).sum()
                / weights.sum(),
                "weighted_average_rmse": (
                    model_df["RMSE"] * weights
                ).sum()
                / weights.sum(),
                "weighted_average_directional_accuracy": (
                    model_df["Directional Accuracy"] * weights
                ).sum()
                / weights.sum(),
                "total_test_rows": int(weights.sum()),
            }
        )
    return pd.DataFrame(rows).sort_values("weighted_average_mae")


def run_walk_forward(
    output_dir: str = "outputs",
    raw_dir: str = "data/raw",
    external_dir: str = "data/external",
    best_params_path: str | Path | None = None,
    params_path: str | Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run monthly expanding-window walk-forward validation."""
    output_path = Path(output_dir)
    preferred_params_path = best_params_path if best_params_path is not None else params_path
    best_params, _ = load_best_params_with_fallback(
        output_dir=output_dir,
        best_params_path=preferred_params_path,
    )
    feature_df = create_features(
        load_real_pjm_dataset_with_load(raw_dir=raw_dir, external_dir=external_dir)
    )
    feature_df = feature_df.sort_values("timestamp").reset_index(drop=True)
    feature_columns = get_feature_columns(feature_df)

    print(f"Feature row count: {len(feature_df)}")
    print(
        "Feature timestamp min/max: "
        f"{feature_df['timestamp'].min()} / {feature_df['timestamp'].max()}"
    )
    print(f"Feature count: {len(feature_columns)}")
    print(f"Feature columns used: {feature_columns}")

    monthly_rows = []
    prediction_frames = []

    for train_start, train_end, test_end in iter_monthly_windows():
        test_start = train_end + pd.Timedelta(hours=1)
        train_df = feature_df.loc[
            (feature_df["timestamp"] >= train_start)
            & (feature_df["timestamp"] <= train_end)
        ].copy()
        test_df = feature_df.loc[
            (feature_df["timestamp"] >= test_start)
            & (feature_df["timestamp"] <= test_end)
        ].copy()

        if train_df.empty or test_df.empty:
            continue

        print(
            "Window: "
            f"Train {train_df['timestamp'].min()} to {train_df['timestamp'].max()} "
            f"({len(train_df)} rows), "
            f"Test {test_df['timestamp'].min()} to {test_df['timestamp'].max()} "
            f"({len(test_df)} rows)"
        )

        prediction_df = pd.DataFrame(
            {
                "timestamp": test_df["timestamp"].to_numpy(),
                "actual_rt_da_spread": test_df[TARGET_COLUMN].to_numpy(),
                "pred_naive": test_df["lag_spread_24h"].to_numpy(),
            }
        )
        naive_metrics = evaluate_predictions(
            test_df[TARGET_COLUMN], prediction_df["pred_naive"]
        )
        monthly_rows.append(
            {
                "test_month": test_start.strftime("%Y-%m"),
                "model": "Naive",
                "MAE": naive_metrics["MAE"],
                "RMSE": naive_metrics["RMSE"],
                "Directional Accuracy": naive_metrics["Directional Accuracy"],
                "test_rows": len(test_df),
            }
        )

        model_to_column = {
            "Ridge": "pred_ridge",
            "Tuned Random Forest": "pred_tuned_rf",
            "Tuned XGBoost": "pred_tuned_xgboost",
            "Tuned LightGBM": "pred_tuned_lightgbm",
        }
        for model_name, model in build_models(best_params).items():
            model.fit(train_df[feature_columns], train_df[TARGET_COLUMN])
            prediction_column = model_to_column[model_name]
            prediction_df[prediction_column] = model.predict(test_df[feature_columns])
            metrics = evaluate_predictions(
                test_df[TARGET_COLUMN], prediction_df[prediction_column]
            )
            monthly_rows.append(
                {
                    "test_month": test_start.strftime("%Y-%m"),
                    "model": model_name,
                    "MAE": metrics["MAE"],
                    "RMSE": metrics["RMSE"],
                    "Directional Accuracy": metrics["Directional Accuracy"],
                    "test_rows": len(test_df),
                }
            )

        prediction_frames.append(prediction_df)

    monthly_df = pd.DataFrame(monthly_rows)
    overall_df = weighted_overall_metrics(monthly_df)
    predictions_df = pd.concat(prediction_frames, ignore_index=True)

    monthly_path = output_path / "walk_forward_monthly_metrics.csv"
    overall_path = output_path / "walk_forward_overall_metrics.csv"
    predictions_path = output_path / "walk_forward_predictions.csv"
    monthly_path.parent.mkdir(parents=True, exist_ok=True)
    monthly_df.to_csv(monthly_path, index=False)
    overall_df.to_csv(overall_path, index=False)
    predictions_df.to_csv(predictions_path, index=False)

    print("Monthly metrics table:")
    print(monthly_df.to_string(index=False))
    print("Overall metrics table:")
    print(overall_df.to_string(index=False))
    print(f"Saved monthly metrics to: {monthly_path}")
    print(f"Saved overall metrics to: {overall_path}")
    print(f"Saved predictions to: {predictions_path}")

    return monthly_df, overall_df, predictions_df


if __name__ == "__main__":
    run_walk_forward()
