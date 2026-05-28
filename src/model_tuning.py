"""Time-series hyperparameter tuning for PJM spread forecasting models."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from xgboost import XGBRegressor

try:
    from src.data_loader import load_real_pjm_dataset_with_load
    from src.features import create_features
    from src.models import (
        TARGET_COLUMN,
        evaluate_predictions,
        get_feature_columns,
        naive_predict,
        predict_model,
        time_series_train_test_split,
        train_lightgbm_model,
        train_random_forest_model,
        train_ridge_model,
        train_xgboost_model,
    )
except ImportError:
    from data_loader import load_real_pjm_dataset_with_load
    from features import create_features
    from models import (
        TARGET_COLUMN,
        evaluate_predictions,
        get_feature_columns,
        naive_predict,
        predict_model,
        time_series_train_test_split,
        train_lightgbm_model,
        train_random_forest_model,
        train_ridge_model,
        train_xgboost_model,
    )


RANDOM_STATE = 42
N_ITER = 20


def _json_safe(value):
    """Convert numpy scalar values to JSON-serializable Python values."""
    if isinstance(value, np.generic):
        return value.item()
    return value


def _format_params(params: dict | None) -> str:
    """Format parameter dictionaries for CSV-friendly output."""
    if not params:
        return ""
    return json.dumps({key: _json_safe(value) for key, value in params.items()})


def _print_cv_results(model_name: str, search: RandomizedSearchCV) -> pd.DataFrame:
    """Print and return candidate-level CV MAE results."""
    results_df = pd.DataFrame(search.cv_results_)
    candidate_df = pd.DataFrame(
        {
            "model": model_name,
            "mean_cv_mae": -results_df["mean_test_score"],
            "std_cv_mae": results_df["std_test_score"],
            "params": results_df["params"].map(_format_params),
        }
    ).sort_values("mean_cv_mae")

    print(f"{model_name} CV candidate MAE results:")
    print(candidate_df.to_string(index=False))
    return candidate_df


def _tune_model(
    model_name: str,
    estimator,
    param_distributions: dict,
    x_train: pd.DataFrame,
    y_train: pd.Series,
    cv: TimeSeriesSplit,
) -> tuple[object, dict, float, pd.DataFrame]:
    """Tune one model with TimeSeriesSplit on training data only."""
    n_candidates = int(
        np.prod([len(candidate_values) for candidate_values in param_distributions.values()])
    )
    search = RandomizedSearchCV(
        estimator=estimator,
        param_distributions=param_distributions,
        n_iter=min(N_ITER, n_candidates),
        scoring="neg_mean_absolute_error",
        cv=cv,
        random_state=RANDOM_STATE,
        n_jobs=1,
        refit=True,
        verbose=0,
    )
    search.fit(x_train, y_train)
    candidate_df = _print_cv_results(model_name, search)

    return (
        search.best_estimator_,
        search.best_params_,
        -float(search.best_score_),
        candidate_df,
    )


def _evaluate_holdout(model, test_df: pd.DataFrame, feature_columns: list[str]) -> dict:
    """Evaluate a fitted estimator on the untouched holdout set."""
    predictions = model.predict(test_df[feature_columns])
    return evaluate_predictions(test_df[TARGET_COLUMN], predictions)


def run_tuning(
    output_dir: str = "outputs",
    raw_dir: str = "data/raw",
    external_dir: str = "data/external",
) -> tuple[pd.DataFrame, dict]:
    """Run baseline evaluation and time-series hyperparameter tuning."""
    full_df = create_features(
        load_real_pjm_dataset_with_load(raw_dir=raw_dir, external_dir=external_dir)
    )
    train_df, test_df = time_series_train_test_split(full_df)
    feature_columns = get_feature_columns(full_df)

    print(f"Full feature row count: {len(full_df)}")
    print(f"Train row count: {len(train_df)}")
    print(f"Test row count: {len(test_df)}")
    print(f"Full timestamp min/max: {full_df['timestamp'].min()} / {full_df['timestamp'].max()}")
    print(
        "Train timestamp min/max: "
        f"{train_df['timestamp'].min()} / {train_df['timestamp'].max()}"
    )
    print(
        "Test timestamp min/max: "
        f"{test_df['timestamp'].min()} / {test_df['timestamp'].max()}"
    )
    print(f"Number of feature columns: {len(feature_columns)}")
    print(f"Feature columns used: {feature_columns}")

    x_train = train_df[feature_columns]
    y_train = train_df[TARGET_COLUMN]
    cv = TimeSeriesSplit(n_splits=4)

    comparison_rows = []

    baseline_models = [
        ("Naive", None),
        ("Ridge", train_ridge_model(train_df)),
        ("Random Forest", train_random_forest_model(train_df)),
        ("XGBoost", train_xgboost_model(train_df)),
        ("LightGBM", train_lightgbm_model(train_df)),
    ]

    for model_name, model in baseline_models:
        if model_name == "Naive":
            metrics = evaluate_predictions(test_df[TARGET_COLUMN], naive_predict(test_df))
        else:
            metrics = evaluate_predictions(test_df[TARGET_COLUMN], predict_model(model, test_df))
        comparison_rows.append(
            {
                "Model": model_name,
                "Type": "baseline",
                "CV MAE": np.nan,
                "Holdout MAE": metrics["MAE"],
                "Holdout RMSE": metrics["RMSE"],
                "Holdout Directional Accuracy": metrics["Directional Accuracy"],
                "Best Params": "",
            }
        )

    tuned_specs = [
        (
            "Tuned Random Forest",
            RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1),
            {
                "n_estimators": [200, 400, 600],
                "max_depth": [6, 10, 14, None],
                "min_samples_leaf": [1, 3, 5, 10],
                "max_features": ["sqrt", 0.5, 0.8],
            },
        ),
        (
            "Tuned XGBoost",
            XGBRegressor(
                random_state=RANDOM_STATE,
                objective="reg:squarederror",
                n_jobs=-1,
            ),
            {
                "n_estimators": [300, 500, 800],
                "max_depth": [2, 3, 4, 5],
                "learning_rate": [0.02, 0.05, 0.1],
                "subsample": [0.7, 0.9, 1.0],
                "colsample_bytree": [0.7, 0.9, 1.0],
                "reg_lambda": [1, 5, 10],
            },
        ),
        (
            "Tuned LightGBM",
            LGBMRegressor(
                random_state=RANDOM_STATE,
                objective="regression",
                verbosity=-1,
                subsample_freq=1,
                n_jobs=-1,
            ),
            {
                "n_estimators": [300, 500, 800],
                "num_leaves": [15, 31, 63],
                "max_depth": [-1, 4, 6, 8],
                "learning_rate": [0.02, 0.05, 0.1],
                "subsample": [0.7, 0.9, 1.0],
                "colsample_bytree": [0.7, 0.9, 1.0],
                "reg_lambda": [0, 1, 5, 10],
            },
        ),
    ]

    best_params = {}
    for model_name, estimator, param_distributions in tuned_specs:
        best_model, params, cv_mae, _ = _tune_model(
            model_name,
            estimator,
            param_distributions,
            x_train,
            y_train,
            cv,
        )
        metrics = _evaluate_holdout(best_model, test_df, feature_columns)
        best_params[model_name] = {key: _json_safe(value) for key, value in params.items()}
        comparison_rows.append(
            {
                "Model": model_name,
                "Type": "tuned",
                "CV MAE": cv_mae,
                "Holdout MAE": metrics["MAE"],
                "Holdout RMSE": metrics["RMSE"],
                "Holdout Directional Accuracy": metrics["Directional Accuracy"],
                "Best Params": _format_params(params),
            }
        )

    comparison_df = pd.DataFrame(comparison_rows)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    results_path = output_path / "model_tuning_results.csv"
    params_path = output_path / "best_model_params.json"
    comparison_df.to_csv(results_path, index=False)
    params_path.write_text(json.dumps(best_params, indent=2), encoding="utf-8")

    print("Best params:")
    print(json.dumps(best_params, indent=2))
    print("Final holdout comparison table:")
    print(comparison_df.to_string(index=False))
    print(f"Saved tuning results to: {results_path}")
    print(f"Saved best params to: {params_path}")

    return comparison_df, best_params


if __name__ == "__main__":
    run_tuning()
