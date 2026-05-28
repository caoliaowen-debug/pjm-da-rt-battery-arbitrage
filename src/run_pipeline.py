"""Reusable project pipeline runner for PJM forecasting/backtesting workflows."""

from __future__ import annotations

import json
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import pandas as pd

try:
    from src.data_loader import load_real_pjm_dataset_with_load
    from src.features import create_features
    from src.model_tuning import run_tuning
    from src.models import get_feature_columns, run_model_comparison
    from src.walk_forward import run_walk_forward
    from src.walk_forward_battery import run_walk_forward_battery_backtest
except ImportError:
    from data_loader import load_real_pjm_dataset_with_load
    from features import create_features
    from model_tuning import run_tuning
    from models import get_feature_columns, run_model_comparison
    from walk_forward import run_walk_forward
    from walk_forward_battery import run_walk_forward_battery_backtest


@dataclass
class PipelineConfig:
    """Configuration for a reusable PJM modeling pipeline run."""

    run_name: str
    raw_dir: str = "data/raw"
    external_dir: str = "data/external"
    output_dir: str = "outputs"
    use_load_features: bool = True
    use_weather_features: bool = True
    use_gas_features: bool = True
    use_generation_features: bool = True
    run_tuning: bool = True
    run_walk_forward: bool = True
    run_battery_backtest: bool = True
    quick_mode: bool = False


def ensure_output_dir(config: PipelineConfig) -> Path:
    """Create and return the configured output directory."""
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def _resolve_csv(base_dir: Path, filename: str) -> Path:
    """Resolve exact, double-extension, or prefixed CSV names."""
    path = base_dir / filename
    if path.exists():
        return path
    double_path = base_dir / f"{filename}.csv"
    if double_path.exists():
        return double_path
    matches = sorted(base_dir.glob(f"*{filename}"))
    if matches:
        return matches[0]
    return path


def _normalize_columns(columns) -> list[str]:
    return [
        str(column).strip().lower().replace(" ", "_").replace("-", "_")
        for column in columns
    ]


def _detect_timestamp_columns(columns: list[str]) -> list[str]:
    candidates = {
        "timestamp",
        "datetime_beginning_ept",
        "datetime_beginning_utc",
        "datetime_beginning",
        "date",
        "observation_date",
        "forecast_hour_beginning_ept",
    }
    return [
        column
        for column in columns
        if column in candidates or "time" in column or "date" in column
    ]


def _detect_price_columns(columns: list[str], market_type: str) -> list[str]:
    if market_type == "da":
        preferred = ["total_lmp_day_ahead", "total_lmp_da", "total_lmp"]
    else:
        preferred = ["total_lmp_real_time", "total_lmp_rt", "total_lmp"]
    return [column for column in preferred if column in columns] + [
        column for column in columns if "lmp" in column and column not in preferred
    ]


def _inspect_csv(path: Path, market_type: str | None = None) -> dict[str, Any]:
    """Inspect one CSV and return validation metadata."""
    report: dict[str, Any] = {
        "path": str(path),
        "exists": path.exists(),
        "detected_columns": [],
        "row_count": 0,
        "timestamp_columns": [],
        "timestamp_min_max": {},
        "price_column_candidates": [],
        "warnings": [],
        "errors": [],
    }
    if not path.exists():
        report["warnings"].append("File not found.")
        return report

    try:
        df = pd.read_csv(path)
    except Exception as exc:
        report["errors"].append(f"Could not read CSV: {exc}")
        return report

    df.columns = _normalize_columns(df.columns)
    report["detected_columns"] = list(df.columns)
    report["row_count"] = int(len(df))
    timestamp_columns = _detect_timestamp_columns(list(df.columns))
    report["timestamp_columns"] = timestamp_columns
    for column in timestamp_columns:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            parsed = pd.to_datetime(df[column], errors="coerce")
        if parsed.notna().any():
            report["timestamp_min_max"][column] = {
                "min": str(parsed.min()),
                "max": str(parsed.max()),
                "parsed_rows": int(parsed.notna().sum()),
            }
    if market_type is not None:
        report["price_column_candidates"] = _detect_price_columns(
            list(df.columns), market_type
        )
        if not timestamp_columns:
            report["errors"].append("No timestamp column detected.")
        if not report["price_column_candidates"]:
            report["errors"].append("No LMP price column detected.")
    return report


def validate_dataset(config: PipelineConfig) -> dict[str, Any]:
    """Validate configured raw/external files and save a JSON report."""
    output_dir = ensure_output_dir(config)
    raw_dir = Path(config.raw_dir)
    external_dir = Path(config.external_dir)
    files = {
        "da_lmp": _resolve_csv(raw_dir, "pjm_da_lmp.csv"),
        "rt_lmp": _resolve_csv(raw_dir, "pjm_rt_lmp.csv"),
        "load_forecast": _resolve_csv(raw_dir, "pjm_load_forecast.csv"),
        "actual_load": _resolve_csv(raw_dir, "pjm_actual_load.csv"),
        "generation_by_fuel": _resolve_csv(raw_dir, "pjm_generation_by_fuel.csv"),
        "weather": _resolve_csv(external_dir, "weather_western_hub_2025.csv"),
        "gas": _resolve_csv(external_dir, "henry_hub_2025.csv"),
    }
    report: dict[str, Any] = {
        "config": asdict(config),
        "files": {
            "da_lmp": _inspect_csv(files["da_lmp"], "da"),
            "rt_lmp": _inspect_csv(files["rt_lmp"], "rt"),
            "load_forecast": _inspect_csv(files["load_forecast"]),
            "actual_load": _inspect_csv(files["actual_load"]),
            "generation_by_fuel": _inspect_csv(files["generation_by_fuel"]),
            "weather": _inspect_csv(files["weather"]),
            "gas": _inspect_csv(files["gas"]),
        },
        "warnings": [],
        "errors": [],
    }

    da_report = report["files"]["da_lmp"]
    rt_report = report["files"]["rt_lmp"]
    if not da_report["exists"]:
        report["errors"].append("Required DA LMP file is missing.")
    if not rt_report["exists"]:
        report["errors"].append("Required RT LMP file is missing.")
    report["errors"].extend(da_report["errors"])
    report["errors"].extend(rt_report["errors"])

    try:
        da_col = da_report["timestamp_columns"][0]
        rt_col = rt_report["timestamp_columns"][0]
        da_df = pd.read_csv(files["da_lmp"])
        rt_df = pd.read_csv(files["rt_lmp"])
        da_df.columns = _normalize_columns(da_df.columns)
        rt_df.columns = _normalize_columns(rt_df.columns)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            da_ts = pd.to_datetime(da_df[da_col], errors="coerce")
            rt_ts = pd.to_datetime(rt_df[rt_col], errors="coerce")
        overlap_start = max(da_ts.min(), rt_ts.min())
        overlap_end = min(da_ts.max(), rt_ts.max())
        report["market_timestamp_overlap"] = {
            "start": str(overlap_start),
            "end": str(overlap_end),
            "has_overlap": bool(overlap_start <= overlap_end),
        }
        if overlap_start > overlap_end:
            report["errors"].append("DA and RT timestamp ranges do not overlap.")
    except Exception as exc:
        report["warnings"].append(f"Could not compute DA/RT timestamp overlap: {exc}")

    report["validation_status"] = "pass" if not report["errors"] else "fail"
    (output_dir / "validation_report.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )
    return report


def _feature_summary(
    config: PipelineConfig,
    merged_df: pd.DataFrame,
    feature_df: pd.DataFrame,
    feature_columns: list[str],
) -> dict[str, Any]:
    return {
        "run_name": config.run_name,
        "merged_row_count": int(len(merged_df)),
        "feature_row_count": int(len(feature_df)),
        "feature_count": int(len(feature_columns)),
        "timestamp_min": str(feature_df["timestamp"].min()),
        "timestamp_max": str(feature_df["timestamp"].max()),
        "feature_columns": feature_columns,
        "missing_values_total": int(feature_df.isna().sum().sum()),
    }


def run_basic_pipeline(config: PipelineConfig) -> dict[str, Any]:
    """Validate data, create features, and run current model comparison."""
    output_dir = ensure_output_dir(config)
    validation_report = validate_dataset(config)
    if validation_report["validation_status"] != "pass":
        raise ValueError(
            "Dataset validation failed. See validation_report.json for details."
        )

    merged_df = load_real_pjm_dataset_with_load(
        raw_dir=config.raw_dir,
        external_dir=config.external_dir,
        use_load_features=config.use_load_features,
        use_weather_features=config.use_weather_features,
        use_gas_features=config.use_gas_features,
        use_generation_features=config.use_generation_features,
    )
    feature_df = create_features(merged_df)
    feature_columns = get_feature_columns(feature_df)
    _, metrics_df = run_model_comparison(feature_df)
    metrics_df.to_csv(output_dir / "basic_model_results.csv", index=False)

    summary = _feature_summary(config, merged_df, feature_df, feature_columns)
    (output_dir / "feature_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    return {
        "validation_report": validation_report,
        "merged_df": merged_df,
        "feature_df": feature_df,
        "feature_columns": feature_columns,
        "metrics_df": metrics_df,
        "feature_summary": summary,
    }


def run_full_pipeline(config: PipelineConfig) -> dict[str, Any]:
    """Run the configured reusable pipeline stages."""
    output_dir = ensure_output_dir(config)
    results = run_basic_pipeline(config)
    if config.run_tuning:
        tuning_results = run_tuning(
            output_dir=config.output_dir,
            raw_dir=config.raw_dir,
            external_dir=config.external_dir,
        )
        results["tuning_results"] = tuning_results
    if config.run_walk_forward:
        best_params_path = output_dir / "best_model_params.json"
        if not best_params_path.exists() and Path("outputs/best_model_params.json").exists():
            best_params_path = Path("outputs/best_model_params.json")
        walk_forward_results = run_walk_forward(
            output_dir=config.output_dir,
            raw_dir=config.raw_dir,
            external_dir=config.external_dir,
            best_params_path=best_params_path,
        )
        results["walk_forward_results"] = walk_forward_results
    if config.run_battery_backtest:
        battery_results = run_walk_forward_battery_backtest(
            output_dir=config.output_dir,
            raw_dir=config.raw_dir,
            external_dir=config.external_dir,
        )
        results["battery_results"] = battery_results
    return results


if __name__ == "__main__":
    test_config = PipelineConfig(
        run_name="test_2025_full_no_tuning",
        raw_dir="data/raw",
        external_dir="data/external",
        output_dir="runs/test_2025_full_no_tuning/outputs",
        use_load_features=True,
        use_weather_features=True,
        use_gas_features=True,
        use_generation_features=True,
        run_tuning=False,
        run_walk_forward=True,
        run_battery_backtest=True,
        quick_mode=False,
    )
    pipeline_results = run_full_pipeline(test_config)
    output_dir = ensure_output_dir(test_config)
    saved_files = sorted(path.name for path in output_dir.iterdir() if path.is_file())
    walk_forward_test_rows = "n/a"
    best_walk_forward_model = "n/a"
    best_battery_model = "n/a"
    if "walk_forward_results" in pipeline_results:
        _, overall_df, _ = pipeline_results["walk_forward_results"]
        walk_forward_test_rows = int(overall_df["total_test_rows"].max())
        best_walk_forward_row = overall_df.sort_values("weighted_average_mae").iloc[0]
        best_walk_forward_model = (
            f"{best_walk_forward_row['model']} "
            f"(MAE={best_walk_forward_row['weighted_average_mae']:.4f})"
        )
    if "battery_results" in pipeline_results:
        battery_df, _ = pipeline_results["battery_results"]
        strategy_df = battery_df.loc[
            ~battery_df["Model"].str.contains("Benchmark|Hindsight", regex=True)
        ]
        best_battery_row = strategy_df.sort_values(
            "Total Net Revenue", ascending=False
        ).iloc[0]
        best_battery_model = (
            f"{best_battery_row['Model']} "
            f"(net_revenue={best_battery_row['Total Net Revenue']:.2f})"
        )

    print("Pipeline run summary")
    print(f"run_name: {test_config.run_name}")
    print(f"output_dir: {test_config.output_dir}")
    print(f"merged_row_count: {len(pipeline_results['merged_df'])}")
    print(f"feature_row_count: {len(pipeline_results['feature_df'])}")
    print(f"walk_forward_test_rows: {walk_forward_test_rows}")
    print(f"best_walk_forward_model_by_mae: {best_walk_forward_model}")
    print(f"best_battery_model_by_total_net_revenue: {best_battery_model}")
    print(f"saved_files: {saved_files}")
