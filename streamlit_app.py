"""Final Streamlit dashboard for saved PJM forecasting and battery results."""

import json
import re
from datetime import date, datetime
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from src.battery_optimizer import calculate_backtest_metrics, run_battery_backtest
from src.data_loader import load_real_pjm_dataset_with_load
from src.features import create_features
from src.models import get_feature_columns
from src.run_pipeline import (
    PipelineConfig,
    run_basic_pipeline,
    run_full_pipeline,
    validate_dataset,
)


FINAL_STRATEGY_MODEL = "Tuned LightGBM"
PREDICTION_MODEL_COLUMNS = {
    "Naive": "pred_naive",
    "Ridge": "pred_ridge",
    "Tuned Random Forest": "pred_tuned_rf",
    "Tuned XGBoost": "pred_tuned_xgboost",
    "Tuned LightGBM": "pred_tuned_lightgbm",
}
OUTPUT_SCRIPTS = {
    "outputs/model_tuning_results.csv": r"python src\model_tuning.py",
    "outputs/best_model_params.json": r"python src\model_tuning.py",
    "outputs/walk_forward_monthly_metrics.csv": r"python src\walk_forward.py",
    "outputs/walk_forward_overall_metrics.csv": r"python src\walk_forward.py",
    "outputs/walk_forward_predictions.csv": r"python src\walk_forward.py",
    "outputs/walk_forward_battery_backtest_results.csv": r"python src\walk_forward_battery.py",
    "outputs/walk_forward_battery_trading_logs.csv": r"python src\walk_forward_battery.py",
}


st.set_page_config(
    page_title="PJM DA/RT Spread Forecasting & Battery Storage Arbitrage Backtesting",
    layout="wide",
)


def normalize_name(name: str) -> str:
    """Normalize a column name for robust lookup."""
    return str(name).strip().lower().replace(" ", "_")


def get_col(df: pd.DataFrame, *candidates: str) -> str | None:
    """Return the actual column matching one of the candidate names."""
    normalized_to_actual = {normalize_name(column): column for column in df.columns}
    for candidate in candidates:
        actual = normalized_to_actual.get(normalize_name(candidate))
        if actual is not None:
            return actual
    return None


def require_col(df: pd.DataFrame, *candidates: str) -> str:
    """Return a required column or raise a useful error."""
    column = get_col(df, *candidates)
    if column is None:
        raise KeyError(f"Missing expected column. Tried: {', '.join(candidates)}")
    return column


def format_dollars(value, decimals: int = 0) -> str:
    """Format dollar values with readable signs and thousands separators."""
    if pd.isna(value):
        return "N/A"
    sign = "-" if float(value) < 0 else ""
    return f"{sign}${abs(float(value)):,.{decimals}f}"


def format_percent(value, decimals: int = 2) -> str:
    """Format percentage values."""
    if pd.isna(value):
        return "N/A"
    return f"{float(value):.{decimals}f}%"


def to_date_safe(value):
    """Convert Timestamp/datetime to date without calling date() on date objects."""
    if isinstance(value, date):
        return value
    if hasattr(value, "date"):
        return value.date()
    return value


@st.cache_data(show_spinner=False)
def load_csv_if_exists(path: str) -> pd.DataFrame | None:
    """Load a CSV if present, otherwise return None."""
    csv_path = Path(path)
    if not csv_path.exists():
        return None
    return pd.read_csv(csv_path)


@st.cache_data(show_spinner=False)
def load_json_if_exists(path: str) -> dict | None:
    """Load a JSON file if present, otherwise return None."""
    json_path = Path(path)
    if not json_path.exists():
        return None
    return json.loads(json_path.read_text(encoding="utf-8"))


@st.cache_data(show_spinner="Loading final PJM dataset diagnostics...")
def load_data_diagnostics() -> tuple[pd.DataFrame, pd.DataFrame, list[str], str]:
    """Load diagnostics from raw data, falling back to saved outputs for deployment."""
    try:
        merged_df = load_real_pjm_dataset_with_load()
        merged_df = merged_df.copy()
        merged_df["rt_da_spread"] = merged_df["rt_lmp"] - merged_df["da_lmp"]
        feature_df = create_features(merged_df)
        feature_columns = get_feature_columns(feature_df)
        return merged_df, feature_df, feature_columns, "raw_data"
    except Exception as exc:
        logs_path = Path("outputs/walk_forward_battery_trading_logs.csv")
        predictions_path = Path("outputs/walk_forward_predictions.csv")
        if logs_path.exists():
            logs_df = pd.read_csv(logs_path, parse_dates=["timestamp"])
            if "Model" in logs_df.columns and FINAL_STRATEGY_MODEL in set(logs_df["Model"]):
                logs_df = logs_df.loc[logs_df["Model"] == FINAL_STRATEGY_MODEL].copy()
            merged_df = logs_df.drop_duplicates(subset=["timestamp"]).reset_index(drop=True)
        elif predictions_path.exists():
            merged_df = pd.read_csv(predictions_path, parse_dates=["timestamp"])
        else:
            raise RuntimeError(
                "Dashboard requires either raw data files or saved output files."
            ) from exc

        if "rt_da_spread" not in merged_df.columns and "actual_rt_da_spread" in merged_df.columns:
            merged_df["rt_da_spread"] = merged_df["actual_rt_da_spread"]
        feature_df = merged_df.copy()
        feature_columns = [
            column
            for column in feature_df.columns
            if column.startswith("pred_") or column in {"da_lmp", "rt_lmp", "rt_da_spread"}
        ]
        return merged_df, feature_df, feature_columns, "saved_outputs"


def warn_if_missing(path: str, label: str) -> None:
    """Show a warning for missing saved outputs."""
    st.warning(f"Missing {label}: `{path}`. Run `{OUTPUT_SCRIPTS[path]}`.")


def is_loaded(df: pd.DataFrame, columns: list[str], nonzero_column: str | None = None) -> bool:
    """Check whether a feature group appears loaded."""
    if not set(columns).issubset(df.columns):
        return False
    if nonzero_column is None:
        return True
    return bool(df[nonzero_column].notna().sum() > 0 and df[nonzero_column].abs().sum() > 0)


def filter_model(df: pd.DataFrame, model_name: str) -> pd.DataFrame:
    """Filter a dataframe by model column, handling column-name casing."""
    model_col = require_col(df, "Model", "model")
    return df.loc[df[model_col] == model_name].copy()


def style_metric_table(df: pd.DataFrame):
    """Apply common numeric formatting to result tables."""
    formatters = {}
    for column in df.columns:
        normalized = normalize_name(column)
        if "revenue" in normalized or "cost" in normalized or "drawdown" in normalized:
            formatters[column] = "${:,.0f}"
        elif "accuracy" in normalized or "win_rate" in normalized:
            formatters[column] = "{:.2f}%"
        elif "mae" in normalized or "rmse" in normalized:
            formatters[column] = "{:.3f}"
        elif "hours" in normalized or "rows" in normalized:
            formatters[column] = "{:,}"
    return df.style.format(formatters, na_rep="")


def params_to_table(params: dict, model_name: str) -> pd.DataFrame:
    """Convert one model's parameter dictionary into a display table."""
    return pd.DataFrame(
        [{"Model": model_name, "Parameter": key, "Value": value} for key, value in params.items()]
    )


def add_soc_bounds(fig, min_soc: float = 0.10, max_soc: float = 0.90):
    """Add standard SOC constraint lines."""
    fig.add_hline(y=min_soc, line_dash="dash", line_color="red", annotation_text="Min SOC")
    fig.add_hline(y=max_soc, line_dash="dash", line_color="green", annotation_text="Max SOC")
    fig.update_yaxes(tickformat=".0%")
    return fig


def dispatch_bar_chart(df: pd.DataFrame, timestamp_col: str, dispatch_col: str, title: str):
    """Create a readable dispatch bar chart with a zero line."""
    fig = px.bar(
        df,
        x=timestamp_col,
        y=dispatch_col,
        title=title,
        labels={dispatch_col: "Dispatch MW", timestamp_col: "Timestamp"},
        opacity=0.45,
    )
    fig.add_hline(y=0, line_color="black", line_width=1)
    return fig


def filter_period_control(
    df: pd.DataFrame,
    timestamp_col: str,
    key: str,
    allow_full_period: bool = True,
) -> pd.DataFrame:
    """Reusable month/custom/full-period filter for hourly charts."""
    df = df.copy()
    df[timestamp_col] = pd.to_datetime(df[timestamp_col], errors="coerce")
    months = sorted(df[timestamp_col].dt.to_period("M").dropna().astype(str).unique())
    mode_options = ["Select Month", "Custom Date Range"]
    if allow_full_period:
        mode_options.append("Full Period")

    mode = st.radio("Display Period", mode_options, index=0, horizontal=True, key=f"{key}_mode")
    if mode == "Select Month":
        selected_month = st.selectbox("Month", months, index=0, key=f"{key}_month")
        return df.loc[df[timestamp_col].dt.to_period("M").astype(str) == selected_month].copy()

    if mode == "Custom Date Range":
        min_date = to_date_safe(df[timestamp_col].min())
        max_date = to_date_safe(df[timestamp_col].max())
        default_end = min_date + pd.Timedelta(days=6)
        default_end = to_date_safe(default_end)
        if default_end > max_date:
            default_end = max_date
        selected_dates = st.date_input(
            "Date range",
            value=(min_date, default_end),
            min_value=min_date,
            max_value=max_date,
            key=f"{key}_dates",
        )
        if isinstance(selected_dates, tuple) and len(selected_dates) == 2:
            start_date, end_date = selected_dates
            return df.loc[
                (df[timestamp_col].dt.date >= start_date)
                & (df[timestamp_col].dt.date <= end_date)
            ].copy()
        return df

    st.warning("Full-period hourly SOC/dispatch charts can be dense. Use month view for readability.")
    return df


def summarize_scenario_metrics(result_df: pd.DataFrame) -> dict:
    """Return display-ready battery metrics for a scenario run."""
    metrics = calculate_backtest_metrics(result_df)
    return {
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


def inspect_uploaded_csv(uploaded_file, label: str) -> dict | None:
    """Inspect an uploaded CSV without changing project files."""
    if uploaded_file is None:
        return None
    uploaded_file.seek(0)
    try:
        df = pd.read_csv(uploaded_file)
    except Exception as exc:
        return {"label": label, "error": str(exc)}

    normalized_columns = [normalize_name(column) for column in df.columns]
    normalized_df = df.copy()
    normalized_df.columns = normalized_columns
    timestamp_columns = [
        column
        for column in normalized_columns
        if column in {"timestamp", "datetime_beginning_ept", "datetime_beginning_utc", "date", "observation_date"}
        or "time" in column
        or "date" in column
    ]
    timestamp_ranges = {}
    for column in timestamp_columns:
        parsed = pd.to_datetime(normalized_df[column], errors="coerce")
        if parsed.notna().any():
            timestamp_ranges[column] = f"{parsed.min()} / {parsed.max()}"
    value_columns = [
        column
        for column in normalized_columns
        if column in {"mw", "generation_mw", "gen_mw", "value", "total_lmp", "dhhngsp", "gas_price"}
        or "lmp" in column
        or "mw" in column
        or "value" in column
    ]
    fuel_columns = [
        column
        for column in normalized_columns
        if column in {"fuel_type", "fuel_type_name", "fuel", "category"} or "fuel" in column
    ]
    return {
        "label": label,
        "error": None,
        "row_count": len(df),
        "columns": list(df.columns),
        "normalized_columns": normalized_columns,
        "timestamp_columns": timestamp_columns,
        "timestamp_ranges": timestamp_ranges,
        "fuel_columns": fuel_columns,
        "value_columns": value_columns,
        "preview": df.head(10),
    }


def show_upload_inspection(result: dict | None) -> None:
    """Render upload inspection details."""
    if result is None:
        return
    st.markdown(f"#### {result['label']}")
    if result["error"]:
        st.error(f"Could not read CSV: {result['error']}")
        return
    st.write(f"Row count: {result['row_count']:,}")
    st.write(f"Original columns: {result['columns']}")
    st.write(f"Normalized columns: {result['normalized_columns']}")
    st.write(f"Timestamp-related columns: {result['timestamp_columns']}")
    st.write(f"Timestamp min/max: {result['timestamp_ranges']}")
    st.write(f"Fuel/category columns: {result['fuel_columns']}")
    st.write(f"Value column candidates: {result['value_columns']}")
    st.dataframe(result["preview"], width="stretch")


def default_custom_run_name() -> str:
    """Return a timestamped default custom run name."""
    return f"custom_run_{datetime.now().strftime('%Y%m%d_%H%M')}"


def sanitize_run_name(run_name: str) -> str:
    """Keep run names filesystem-friendly and scoped inside runs/."""
    sanitized = re.sub(r"[^A-Za-z0-9_.-]+", "_", run_name.strip())
    return sanitized.strip("._") or default_custom_run_name()


def list_existing_runs() -> list[str]:
    """List available run folders for inspection."""
    runs_dir = Path("runs")
    if not runs_dir.exists():
        return []
    return sorted(path.name for path in runs_dir.iterdir() if path.is_dir())


def build_custom_config(run_name: str) -> PipelineConfig:
    """Build a no-tuning custom pipeline config for a run folder."""
    return PipelineConfig(
        run_name=run_name,
        raw_dir=f"runs/{run_name}/raw",
        external_dir=f"runs/{run_name}/external",
        output_dir=f"runs/{run_name}/outputs",
        run_tuning=False,
        run_walk_forward=True,
        run_battery_backtest=True,
        quick_mode=False,
    )


def save_uploaded_file(uploaded_file, destination: Path) -> bool:
    """Save one uploaded file to a stable pipeline filename."""
    if uploaded_file is None:
        return False
    destination.parent.mkdir(parents=True, exist_ok=True)
    uploaded_file.seek(0)
    destination.write_bytes(uploaded_file.getvalue())
    return True


def save_custom_uploads(run_name: str, uploads: dict[str, object]) -> dict[str, list[str]]:
    """Save uploaded files to the run folder expected by PipelineConfig."""
    run_dir = Path("runs") / run_name
    raw_dir = run_dir / "raw"
    external_dir = run_dir / "external"
    output_dir = run_dir / "outputs"
    raw_dir.mkdir(parents=True, exist_ok=True)
    external_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    destination_map = {
        "da": raw_dir / "pjm_da_lmp.csv",
        "rt": raw_dir / "pjm_rt_lmp.csv",
        "load_forecast": raw_dir / "pjm_load_forecast.csv",
        "actual_load": raw_dir / "pjm_actual_load.csv",
        "generation": raw_dir / "pjm_generation_by_fuel.csv",
        "weather": external_dir / "weather_western_hub_2025.csv",
        "gas": external_dir / "henry_hub_2025.csv",
    }
    saved_files = []
    for key, destination in destination_map.items():
        if save_uploaded_file(uploads.get(key), destination):
            saved_files.append(str(destination))

    required_missing = [
        label
        for label, key in [("DA LMP CSV", "da"), ("RT LMP CSV", "rt")]
        if not destination_map[key].exists()
    ]
    return {"saved_files": saved_files, "required_missing": required_missing}


def list_run_output_files(output_dir: str) -> list[str]:
    """Return file names currently present in a run output directory."""
    path = Path(output_dir)
    if not path.exists():
        return []
    return sorted(item.name for item in path.iterdir() if item.is_file())


def show_validation_report(report: dict) -> None:
    """Render the reusable pipeline validation report in Streamlit."""
    status = report.get("validation_status", "unknown")
    if status == "pass":
        st.success("Validation passed.")
    else:
        st.error("Validation failed.")

    errors = report.get("errors", [])
    warnings = report.get("warnings", [])
    if errors:
        st.error("Errors:\n" + "\n".join(f"- {item}" for item in errors))
    if warnings:
        st.warning("Warnings:\n" + "\n".join(f"- {item}" for item in warnings))

    file_rows = []
    for label, file_report in report.get("files", {}).items():
        file_rows.append(
            {
                "file": label,
                "exists": file_report.get("exists", False),
                "rows": file_report.get("row_count", 0),
                "timestamp_columns": ", ".join(file_report.get("timestamp_columns", [])),
                "price_candidates": ", ".join(file_report.get("price_column_candidates", [])),
                "errors": "; ".join(file_report.get("errors", [])),
                "warnings": "; ".join(file_report.get("warnings", [])),
            }
        )
    if file_rows:
        st.dataframe(pd.DataFrame(file_rows), width="stretch", hide_index=True)

    with st.expander("Full validation report JSON"):
        st.json(report)


def render_battery_metrics(metrics: dict) -> None:
    """Render common battery summary metrics."""
    metric_cols = st.columns(5)
    metric_cols[0].metric("Gross Revenue", format_dollars(metrics["Total Gross Revenue"]))
    metric_cols[1].metric("Degradation Cost", format_dollars(metrics["Total Degradation Cost"]))
    metric_cols[2].metric("Net Revenue", format_dollars(metrics["Total Net Revenue"]))
    metric_cols[3].metric("Trading Win Rate", format_percent(metrics["Trading Win Rate"]))
    metric_cols[4].metric("Max Drawdown", format_dollars(metrics["Max Drawdown"]))
    hour_cols = st.columns(4)
    hour_cols[0].metric("Charge Hours", f"{int(metrics['Charge Hours']):,}")
    hour_cols[1].metric("Discharge Hours", f"{int(metrics['Discharge Hours']):,}")
    hour_cols[2].metric("Idle Hours", f"{int(metrics['Idle Hours']):,}")
    hour_cols[3].metric("Trading Hours", f"{int(metrics['Trading Hours']):,}")


merged_data, feature_data, feature_columns, diagnostics_source = load_data_diagnostics()
published_summary = load_json_if_exists("outputs/published_project_summary.json")
model_tuning_results = load_csv_if_exists("outputs/model_tuning_results.csv")
best_model_params = load_json_if_exists("outputs/best_model_params.json")
walk_forward_monthly = load_csv_if_exists("outputs/walk_forward_monthly_metrics.csv")
walk_forward_overall = load_csv_if_exists("outputs/walk_forward_overall_metrics.csv")
walk_forward_predictions = load_csv_if_exists("outputs/walk_forward_predictions.csv")
battery_results = load_csv_if_exists("outputs/walk_forward_battery_backtest_results.csv")
trading_logs = load_csv_if_exists("outputs/walk_forward_battery_trading_logs.csv")

if trading_logs is not None and "timestamp" in trading_logs.columns:
    trading_logs["timestamp"] = pd.to_datetime(trading_logs["timestamp"], errors="coerce")

lmp_loaded = {"da_lmp", "rt_lmp"}.issubset(merged_data.columns)
load_loaded = is_loaded(merged_data, ["load_forecast", "actual_load", "load_forecast_error"], "actual_load")
weather_loaded = is_loaded(merged_data, ["avg_temperature", "cooling_degree_hour", "heating_degree_hour"], "avg_temperature")
gas_loaded = is_loaded(merged_data, ["gas_price"], "gas_price")
generation_loaded = is_loaded(merged_data, ["gas_share", "renewable_share", "thermal_share"], "total_generation_mw")
model_tuning_loaded = model_tuning_results is not None and best_model_params is not None
walk_forward_loaded = walk_forward_monthly is not None and walk_forward_overall is not None and walk_forward_predictions is not None
battery_loaded = battery_results is not None and trading_logs is not None
use_published_summary = diagnostics_source == "saved_outputs" and published_summary is not None
published_feature_groups = (published_summary or {}).get("feature_groups", {})

market_location_display = (
    published_summary["market_location"] if use_published_summary else "WESTERN HUB"
)
market_rows_display = (
    int(published_summary["market_rows"]) if use_published_summary else len(merged_data)
)
feature_rows_display = (
    int(published_summary["feature_rows"]) if use_published_summary else len(feature_data)
)
feature_count_display = (
    int(published_summary["model_input_feature_count"])
    if use_published_summary
    else len(feature_columns)
)
date_start_display = (
    published_summary["date_start"]
    if use_published_summary
    else str(merged_data["timestamp"].min())
)
date_end_display = (
    published_summary["date_end"]
    if use_published_summary
    else str(merged_data["timestamp"].max())
)
price_features_display = (
    bool(published_feature_groups.get("price_features"))
    if use_published_summary
    else lmp_loaded
)
load_features_display = (
    bool(published_feature_groups.get("load_forecast_actual_load"))
    if use_published_summary
    else load_loaded
)
weather_features_display = (
    bool(published_feature_groups.get("weather_proxy"))
    if use_published_summary
    else weather_loaded
)
gas_features_display = (
    bool(published_feature_groups.get("henry_hub_gas"))
    if use_published_summary
    else gas_loaded
)
generation_features_display = (
    bool(published_feature_groups.get("generation_mix"))
    if use_published_summary
    else generation_loaded
)

st.title("PJM DA/RT Spread Forecasting & Battery Storage Arbitrage Backtesting")
st.write(
    "This dashboard presents a multi-factor PJM Western Hub forecasting and battery "
    "arbitrage backtesting project using real 2025 PJM DA/RT LMP data, PJM load "
    "forecast and actual load, regional weather proxy, Henry Hub gas prices, and "
    "PJM generation mix."
)

st.sidebar.header("Project Data Sources")
st.sidebar.markdown(
    f"""
**PJM Data Miner**  
Western Hub DA/RT LMP, load forecast, actual load, generation by fuel  
Status: {'Loaded' if price_features_display and load_features_display and generation_features_display else 'Incomplete'}

**Open-Meteo**  
Regional Western Hub weather proxy  
Status: {'Loaded' if weather_features_display else 'Incomplete'}

**FRED / EIA**  
Henry Hub Natural Gas Spot Price  
Status: {'Loaded' if gas_features_display else 'Incomplete'}

**Outputs**  
Tuning, walk-forward validation, battery backtest  
Status: {'Loaded' if model_tuning_loaded and walk_forward_loaded and battery_loaded else 'Incomplete'}
"""
)
st.sidebar.divider()
st.sidebar.subheader("Compact Diagnostics")
st.sidebar.write(f"Market rows: {market_rows_display:,}")
st.sidebar.write(f"Feature rows: {feature_rows_display:,}")
st.sidebar.write(f"Timestamp min: {date_start_display}")
st.sidebar.write(f"Timestamp max: {date_end_display}")
st.sidebar.write(f"Model input feature count: {feature_count_display:,}")
if walk_forward_predictions is not None:
    st.sidebar.write(f"Walk-forward prediction rows: {len(walk_forward_predictions):,}")

tabs = st.tabs(
    [
        "Project Overview",
        "Model Results",
        "Strategy Backtest",
        "Battery Scenario Analysis",
        "Custom Data / Run Pipeline",
    ]
)

with tabs[0]:
    st.subheader("Project Overview")
    st.write(
        "Western Hub is an aggregate PJM pricing hub. Weather features are "
        "constructed as a regional proxy using multiple western PJM-area cities."
    )
    metric_cols = st.columns(4)
    metric_cols[0].metric("Market Location", market_location_display)
    metric_cols[1].metric("Market Rows", f"{market_rows_display:,}")
    metric_cols[2].metric("Feature Rows", f"{feature_rows_display:,}")
    metric_cols[3].metric("Model Input Feature Count", f"{feature_count_display:,}")
    st.caption(f"Published project date range: {date_start_display} to {date_end_display}")
    if use_published_summary:
        st.info(published_summary["note"])
    if walk_forward_predictions is not None:
        st.caption(f"Walk-forward prediction rows: {len(walk_forward_predictions):,}")

    feature_group_col = "Included in published model" if use_published_summary else "Loaded"

    feature_groups = pd.DataFrame(
        [
            {"Feature Group": "Price features", feature_group_col: "yes" if price_features_display else "no"},
            {"Feature Group": "Load forecast / actual load", feature_group_col: "yes" if load_features_display else "no"},
            {"Feature Group": "Weather proxy", feature_group_col: "yes" if weather_features_display else "no"},
            {"Feature Group": "Henry Hub gas", feature_group_col: "yes" if gas_features_display else "no"},
            {"Feature Group": "Generation mix", feature_group_col: "yes" if generation_features_display else "no"},
        ]
    )
    st.dataframe(feature_groups, width="stretch", hide_index=True)

    preview_columns = [
        "timestamp", "da_lmp", "rt_lmp", "rt_da_spread", "load_forecast",
        "actual_load", "load_forecast_error", "avg_temperature", "gas_price",
        "gas_share", "renewable_share", "thermal_share",
    ]
    st.dataframe(
        merged_data[[column for column in preview_columns if column in merged_data.columns]].head(25),
        width="stretch",
    )

with tabs[1]:
    st.subheader("Model Results")
    st.markdown("### A. Hyperparameter Tuning Results")
    st.write(
        "Hyperparameters were selected using TimeSeriesSplit on the training window only. "
        "The final holdout test set was not used during tuning."
    )
    if model_tuning_results is None:
        warn_if_missing("outputs/model_tuning_results.csv", "model tuning results")
    else:
        st.dataframe(style_metric_table(model_tuning_results), width="stretch")

    if best_model_params is None:
        warn_if_missing("outputs/best_model_params.json", "best model parameter file")
    else:
        for model_name in ["Tuned Random Forest", "Tuned XGBoost", "Tuned LightGBM"]:
            with st.expander(f"{model_name} Parameters", expanded=model_name == FINAL_STRATEGY_MODEL):
                st.dataframe(params_to_table(best_model_params.get(model_name, {}), model_name), width="stretch", hide_index=True)

    st.markdown("### B. Walk-forward Validation")
    st.write(
        "Walk-forward validation trains only on past data and tests on the next month, "
        "creating a realistic out-of-sample evaluation."
    )
    if walk_forward_overall is None:
        warn_if_missing("outputs/walk_forward_overall_metrics.csv", "walk-forward overall metrics")
    else:
        st.dataframe(style_metric_table(walk_forward_overall), width="stretch")
    if walk_forward_monthly is None:
        warn_if_missing("outputs/walk_forward_monthly_metrics.csv", "walk-forward monthly metrics")
    else:
        st.dataframe(style_metric_table(walk_forward_monthly), width="stretch")
        month_col = require_col(walk_forward_monthly, "test_month")
        model_col = require_col(walk_forward_monthly, "model", "Model")
        for metric_col, title in [
            (require_col(walk_forward_monthly, "MAE"), "Monthly MAE by Model"),
            (require_col(walk_forward_monthly, "RMSE"), "Monthly RMSE by Model"),
            (require_col(walk_forward_monthly, "Directional Accuracy"), "Monthly Directional Accuracy by Model"),
        ]:
            fig = px.line(walk_forward_monthly, x=month_col, y=metric_col, color=model_col, markers=True, title=title)
            st.plotly_chart(
                fig,
                width="stretch",
                key=f"model_results_{normalize_name(title)}",
            )

with tabs[2]:
    st.subheader("Strategy Backtest")
    if battery_results is None:
        warn_if_missing("outputs/walk_forward_battery_backtest_results.csv", "battery backtest results")
    elif trading_logs is None:
        warn_if_missing("outputs/walk_forward_battery_trading_logs.csv", "battery trading logs")
    else:
        st.markdown("### A. Final Strategy: Tuned LightGBM")
        st.info(
            "Tuned LightGBM is used as the final strategy model because it achieved "
            "the highest total net revenue in the walk-forward battery backtest."
        )
        st.write(
            "Battery dispatch uses walk-forward out-of-sample predictions. Actual RT LMP "
            "is used only for realized revenue calculation."
        )
        final_summary = filter_model(battery_results, FINAL_STRATEGY_MODEL).iloc[0]
        final_log = filter_model(trading_logs, FINAL_STRATEGY_MODEL)
        summary_cols = {
            "Total Gross Revenue": require_col(battery_results, "Total Gross Revenue", "total_gross_revenue"),
            "Total Degradation Cost": require_col(battery_results, "Total Degradation Cost", "total_degradation_cost"),
            "Total Net Revenue": require_col(battery_results, "Total Net Revenue", "total_net_revenue"),
            "Trading Win Rate": require_col(battery_results, "Trading Win Rate", "trading_win_rate"),
            "Max Drawdown": require_col(battery_results, "Max Drawdown", "max_drawdown"),
            "Charge Hours": require_col(battery_results, "Charge Hours"),
            "Discharge Hours": require_col(battery_results, "Discharge Hours"),
            "Idle Hours": require_col(battery_results, "Idle Hours"),
            "Trading Hours": require_col(battery_results, "Trading Hours"),
        }
        render_battery_metrics({key: final_summary[column] for key, column in summary_cols.items()})

        timestamp_col = require_col(final_log, "timestamp")
        cumulative_col = require_col(final_log, "cumulative_revenue")
        soc_col = require_col(final_log, "soc_pct")
        dispatch_col = require_col(final_log, "dispatch_mw")
        net_revenue_col = require_col(final_log, "net_revenue")

        st.plotly_chart(
            px.line(final_log, x=timestamp_col, y=cumulative_col, title="Tuned LightGBM Cumulative Revenue"),
            width="stretch",
            key="final_strategy_cumulative_revenue",
        )
        monthly_revenue = (
            final_log.assign(month=final_log[timestamp_col].dt.to_period("M").astype(str))
            .groupby("month", as_index=False)[net_revenue_col]
            .sum()
        )
        st.plotly_chart(
            px.bar(monthly_revenue, x="month", y=net_revenue_col, title="Tuned LightGBM Monthly Net Revenue"),
            width="stretch",
            key="final_strategy_monthly_revenue",
        )
        st.write("Hourly SOC and dispatch charts default to month selection for readability.")
        final_window = filter_period_control(final_log, timestamp_col, key="final_strategy", allow_full_period=True)
        st.plotly_chart(
            add_soc_bounds(px.line(final_window, x=timestamp_col, y=soc_col, title="Tuned LightGBM SOC")),
            width="stretch",
            key="final_strategy_soc",
        )
        st.plotly_chart(
            dispatch_bar_chart(final_window, timestamp_col, dispatch_col, "Tuned LightGBM Dispatch MW"),
            width="stretch",
            key="final_strategy_dispatch",
        )

        st.markdown("### B. Strategy Comparison Across Models")
        model_col = require_col(battery_results, "Model", "model")
        comparison_results = battery_results.loc[
            ~battery_results[model_col].astype(str).str.contains(
                "No Trade",
                case=False,
                na=False,
            )
        ].copy()
        comparison_results[model_col] = comparison_results[model_col].replace(
            {
                "Perfect Hindsight Upper Bound": (
                    "Perfect Hindsight Upper Bound (non-tradable)"
                )
            }
        )
        st.write(
            "Perfect Hindsight Upper Bound is non-tradable. No Trade is the "
            "implicit zero-revenue baseline and is omitted from the table and "
            "charts for readability."
        )
        st.dataframe(style_metric_table(comparison_results), width="stretch")
        for y_col, title in [
            (summary_cols["Total Net Revenue"], "Total Net Revenue by Model"),
            (summary_cols["Max Drawdown"], "Max Drawdown by Model"),
            (summary_cols["Trading Hours"], "Trading Hours by Model"),
        ]:
            fig = px.bar(comparison_results, x=model_col, y=y_col, title=title)
            fig.update_xaxes(tickangle=30)
            st.plotly_chart(
                fig,
                width="stretch",
                key=f"strategy_comparison_{normalize_name(title)}",
            )

        st.markdown("### C. Trading Log Diagnostics")
        selected_model = st.selectbox(
            "Select model for detailed diagnostics",
            list(PREDICTION_MODEL_COLUMNS.keys()),
            index=list(PREDICTION_MODEL_COLUMNS.keys()).index(FINAL_STRATEGY_MODEL),
            key="strategy_diag_model",
        )
        selected_full_log = filter_model(trading_logs, selected_model)
        selected_summary = filter_model(battery_results, selected_model).iloc[0]
        selected_window = filter_period_control(selected_full_log, timestamp_col, key="strategy_diag", allow_full_period=True)
        final_cumulative = selected_full_log[cumulative_col].iloc[-1]
        total_net = selected_summary[summary_cols["Total Net Revenue"]]
        diag_cols = st.columns(5)
        diag_cols[0].metric("SOC Min", f"{selected_full_log[soc_col].min():.2%}")
        diag_cols[1].metric("SOC Max", f"{selected_full_log[soc_col].max():.2%}")
        diag_cols[2].metric("Final Cumulative Revenue", format_dollars(final_cumulative))
        diag_cols[3].metric("Total Net Revenue Check", format_dollars(total_net))
        diag_cols[4].metric("Trading Hours", f"{int(selected_summary[summary_cols['Trading Hours']]):,}")
        st.write(f"Cumulative revenue minus total net revenue: `{final_cumulative - total_net:.8f}`")
        st.plotly_chart(
            px.line(selected_window, x=timestamp_col, y=cumulative_col, title=f"{selected_model} Cumulative Revenue"),
            width="stretch",
            key=f"diagnostics_cumulative_revenue_{normalize_name(selected_model)}",
        )
        st.plotly_chart(
            add_soc_bounds(px.line(selected_window, x=timestamp_col, y=soc_col, title=f"{selected_model} SOC")),
            width="stretch",
            key=f"diagnostics_soc_{normalize_name(selected_model)}",
        )
        st.plotly_chart(
            dispatch_bar_chart(selected_window, timestamp_col, dispatch_col, f"{selected_model} Dispatch MW"),
            width="stretch",
            key=f"diagnostics_dispatch_{normalize_name(selected_model)}",
        )
        st.download_button(
            "Download Selected Trading Log CSV",
            data=selected_window.to_csv(index=False),
            file_name=f"{normalize_name(selected_model)}_trading_log.csv",
            mime="text/csv",
        )
        st.dataframe(selected_window, width="stretch")

with tabs[3]:
    st.subheader("Battery Scenario Analysis")
    st.write(
        "Changing battery parameters here reruns the dispatch backtest using saved "
        "walk-forward predictions. It does not retrain the forecasting models."
    )
    if walk_forward_predictions is None:
        warn_if_missing("outputs/walk_forward_predictions.csv", "walk-forward predictions")
    else:
        for state_key, default_value in {
            "scenario_result_df": None,
            "scenario_metrics": None,
            "scenario_trading_log": None,
            "scenario_model_name": None,
            "scenario_soc_bounds": (0.10, 0.90),
        }.items():
            if state_key not in st.session_state:
                st.session_state[state_key] = default_value

        scenario_model = st.selectbox(
            "Prediction model",
            list(PREDICTION_MODEL_COLUMNS.keys()),
            index=list(PREDICTION_MODEL_COLUMNS.keys()).index(FINAL_STRATEGY_MODEL),
            key="scenario_model",
        )
        c1, c2, c3 = st.columns(3)
        with c1:
            power_mw = st.number_input("Power capacity MW", value=10.0, min_value=0.0)
            efficiency = st.slider("Efficiency", 0.70, 0.95, 0.85, 0.01)
            degradation = st.number_input("Degradation cost $/MWh", value=5.0, min_value=0.0)
        with c2:
            energy_mwh = st.number_input("Energy capacity MWh", value=40.0, min_value=0.01)
            initial_soc = st.slider("Initial SOC", 0.10, 0.90, 0.50, 0.01)
            min_spread = st.number_input("Minimum daily spread required", value=25.0, min_value=0.0)
        with c3:
            soc_min = st.slider("Min SOC", 0.00, 0.40, 0.10, 0.01)
            soc_max = st.slider("Max SOC", 0.60, 1.00, 0.90, 0.01)
            max_charge = st.number_input("Max charge hours per day", value=4, min_value=0, max_value=24, step=1)
            max_discharge = st.number_input("Max discharge hours per day", value=4, min_value=0, max_value=24, step=1)

        if st.button("Run Scenario Backtest", type="primary"):
            if soc_min >= soc_max:
                st.error("Minimum SOC must be lower than maximum SOC.")
            elif not soc_min <= initial_soc <= soc_max:
                st.error("Initial SOC must be between minimum and maximum SOC.")
            else:
                scenario_predictions = walk_forward_predictions.copy()
                scenario_predictions["timestamp"] = pd.to_datetime(scenario_predictions["timestamp"], errors="coerce")
                scenario_df = scenario_predictions.merge(
                    merged_data[["timestamp", "da_lmp", "rt_lmp"]],
                    on="timestamp",
                    how="left",
                )
                prediction_col = PREDICTION_MODEL_COLUMNS[scenario_model]
                scenario_df["rt_da_spread"] = scenario_df["rt_lmp"] - scenario_df["da_lmp"]
                scenario_df["predicted_rt_lmp"] = scenario_df["da_lmp"] + scenario_df[prediction_col]
                scenario_result_df = run_battery_backtest(
                    scenario_df,
                    predicted_price_col="predicted_rt_lmp",
                    power_mw=power_mw,
                    energy_mwh=energy_mwh,
                    efficiency=efficiency,
                    initial_soc_pct=initial_soc,
                    soc_min_pct=soc_min,
                    soc_max_pct=soc_max,
                    degradation_cost_per_mwh=degradation,
                    min_daily_spread_required=min_spread,
                    max_charge_hours_per_day=max_charge,
                    max_discharge_hours_per_day=max_discharge,
                )
                st.session_state["scenario_result_df"] = scenario_result_df
                st.session_state["scenario_metrics"] = summarize_scenario_metrics(scenario_result_df)
                st.session_state["scenario_trading_log"] = scenario_result_df
                st.session_state["scenario_soc_bounds"] = (soc_min, soc_max)
                st.session_state["scenario_model_name"] = scenario_model

        if st.session_state.get("scenario_result_df") is not None:
            scenario_results = st.session_state["scenario_result_df"]
            scenario_model_name = st.session_state.get("scenario_model_name") or scenario_model
            scenario_metrics = st.session_state["scenario_metrics"]
            render_battery_metrics(scenario_metrics)
            ts_col = "timestamp"
            st.plotly_chart(
                px.line(scenario_results, x=ts_col, y="cumulative_revenue", title=f"Scenario Cumulative Revenue - {scenario_model_name}"),
                width="stretch",
                key=f"scenario_cumulative_revenue_{normalize_name(scenario_model_name)}",
            )
            scenario_window = filter_period_control(scenario_results, ts_col, key="scenario_output", allow_full_period=True)
            min_soc, max_soc = st.session_state.get("scenario_soc_bounds", (0.10, 0.90))
            st.plotly_chart(
                add_soc_bounds(px.line(scenario_window, x=ts_col, y="soc_pct", title=f"Scenario SOC - {scenario_model_name}"), min_soc, max_soc),
                width="stretch",
                key=f"scenario_soc_{normalize_name(scenario_model_name)}",
            )
            st.plotly_chart(
                dispatch_bar_chart(scenario_window, ts_col, "dispatch_mw", f"Scenario Dispatch - {scenario_model_name}"),
                width="stretch",
                key=f"scenario_dispatch_{normalize_name(scenario_model_name)}",
            )
            monthly_revenue = (
                scenario_results.assign(month=scenario_results[ts_col].dt.to_period("M").astype(str))
                .groupby("month", as_index=False)["net_revenue"]
                .sum()
            )
            st.plotly_chart(
                px.bar(monthly_revenue, x="month", y="net_revenue", title=f"Scenario Monthly Net Revenue - {scenario_model_name}"),
                width="stretch",
                key=f"scenario_monthly_revenue_{normalize_name(scenario_model_name)}",
            )
            st.download_button("Download Scenario Trading Log CSV", scenario_results.to_csv(index=False), "scenario_trading_log.csv", "text/csv")

with tabs[4]:
    st.subheader("Custom Data / Run Pipeline")
    st.warning(
        "Custom runs are experimental. The official dashboard results use the "
        "validated 2025 PJM Western Hub dataset. Full TimeSeriesSplit tuning is "
        "not run automatically here to keep runtime manageable."
    )

    existing_runs = list_existing_runs()
    if existing_runs:
        st.markdown("### Inspect Existing Run")
        selected_run = st.selectbox(
            "Select existing run folder",
            [""] + existing_runs,
            format_func=lambda value: "Choose a run..." if value == "" else value,
            key="custom_existing_run",
        )
        if selected_run:
            selected_config = build_custom_config(selected_run)
            st.write(f"Output directory: `{selected_config.output_dir}`")
            selected_files = list_run_output_files(selected_config.output_dir)
            if selected_files:
                st.write("Saved output files:")
                st.dataframe(
                    pd.DataFrame({"file": selected_files}),
                    width="stretch",
                    hide_index=True,
                )
                existing_validation = load_json_if_exists(
                    f"{selected_config.output_dir}/validation_report.json"
                )
                existing_basic = load_csv_if_exists(
                    f"{selected_config.output_dir}/basic_model_results.csv"
                )
                existing_wf = load_csv_if_exists(
                    f"{selected_config.output_dir}/walk_forward_overall_metrics.csv"
                )
                existing_battery = load_csv_if_exists(
                    f"{selected_config.output_dir}/walk_forward_battery_backtest_results.csv"
                )
                if existing_validation is not None:
                    with st.expander("Existing validation report"):
                        show_validation_report(existing_validation)
                if existing_basic is not None:
                    with st.expander("Existing basic model results"):
                        st.dataframe(style_metric_table(existing_basic), width="stretch")
                if existing_wf is not None:
                    with st.expander("Existing walk-forward overall metrics"):
                        st.dataframe(style_metric_table(existing_wf), width="stretch")
                if existing_battery is not None:
                    with st.expander("Existing battery backtest results"):
                        st.dataframe(style_metric_table(existing_battery), width="stretch")
            else:
                st.info("This run folder does not have output files yet.")

    st.markdown("### Upload Custom Files")
    default_run = st.session_state.get("custom_default_run_name")
    if default_run is None:
        default_run = default_custom_run_name()
        st.session_state["custom_default_run_name"] = default_run
    run_name_input = st.text_input("Run name", value=default_run, key="custom_run_name")
    run_name = sanitize_run_name(run_name_input)
    if run_name != run_name_input:
        st.info(f"Run folder name will be sanitized to `{run_name}`.")
    config = build_custom_config(run_name)
    st.caption(
        f"Files and outputs for this run will be saved under `runs/{run_name}/`."
    )

    upload_col_1, upload_col_2 = st.columns(2)
    with upload_col_1:
        custom_da = st.file_uploader("DA LMP CSV required", type=["csv"], key="custom_da")
        custom_rt = st.file_uploader("RT LMP CSV required", type=["csv"], key="custom_rt")
        custom_load_forecast = st.file_uploader(
            "Load Forecast CSV optional",
            type=["csv"],
            key="custom_load_forecast",
        )
        custom_actual_load = st.file_uploader(
            "Actual Load CSV optional",
            type=["csv"],
            key="custom_actual_load",
        )
    with upload_col_2:
        custom_generation = st.file_uploader(
            "Generation by Fuel CSV optional",
            type=["csv"],
            key="custom_generation",
        )
        custom_weather = st.file_uploader(
            "Weather CSV optional",
            type=["csv"],
            key="custom_weather",
        )
        custom_gas = st.file_uploader("Gas CSV optional", type=["csv"], key="custom_gas")

    uploaded_files = [
        ("DA LMP CSV", custom_da),
        ("RT LMP CSV", custom_rt),
        ("Load Forecast CSV", custom_load_forecast),
        ("Actual Load CSV", custom_actual_load),
        ("Generation by Fuel CSV", custom_generation),
        ("Weather CSV", custom_weather),
        ("Gas CSV", custom_gas),
    ]
    inspections = [
        inspect_uploaded_csv(uploaded_file, label)
        for label, uploaded_file in uploaded_files
        if uploaded_file is not None
    ]
    if inspections:
        st.markdown("### Uploaded File Validation")
        for inspection in inspections:
            show_upload_inspection(inspection)
        da_ready = any(
            item["label"] == "DA LMP CSV"
            and not item["error"]
            and item["timestamp_columns"]
            and item["value_columns"]
            for item in inspections
        )
        rt_ready = any(
            item["label"] == "RT LMP CSV"
            and not item["error"]
            and item["timestamp_columns"]
            and item["value_columns"]
            for item in inspections
        )
        st.markdown("### Merge Feasibility")
        st.dataframe(
            pd.DataFrame(
                [
                    {"Check": "DA LMP has timestamp and price candidates", "Status": "pass" if da_ready else "needs attention"},
                    {"Check": "RT LMP has timestamp and price candidates", "Status": "pass" if rt_ready else "needs attention"},
                    {"Check": "Basic DA/RT merge feasibility", "Status": "pass" if da_ready and rt_ready else "needs DA and RT uploads"},
                ]
            ),
            width="stretch",
            hide_index=True,
        )
    else:
        st.info("Upload one or more CSV files to inspect schema and merge feasibility.")

    uploads = {
        "da": custom_da,
        "rt": custom_rt,
        "load_forecast": custom_load_forecast,
        "actual_load": custom_actual_load,
        "generation": custom_generation,
        "weather": custom_weather,
        "gas": custom_gas,
    }

    st.markdown("### Run Pipeline")
    action_col_1, action_col_2, action_col_3 = st.columns(3)

    with action_col_1:
        validate_clicked = st.button("Validate Uploaded Data", key="custom_validate")
    with action_col_2:
        basic_clicked = st.button("Run Basic Pipeline", key="custom_basic")
    with action_col_3:
        full_clicked = st.button(
            "Run Walk-forward + Battery Backtest",
            type="primary",
            key="custom_full",
        )

    if validate_clicked or basic_clicked or full_clicked:
        save_result = save_custom_uploads(run_name, uploads)
        if save_result["saved_files"]:
            st.success("Saved uploaded files:")
            st.write(save_result["saved_files"])
        if save_result["required_missing"]:
            st.error(
                "Required files are missing: "
                + ", ".join(save_result["required_missing"])
            )
        else:
            try:
                if validate_clicked:
                    report = validate_dataset(config)
                    show_validation_report(report)

                if basic_clicked:
                    report = validate_dataset(config)
                    show_validation_report(report)
                    if report.get("validation_status") != "pass":
                        st.error("Validation failed. Basic pipeline was not run.")
                    else:
                        with st.spinner("Running basic custom pipeline..."):
                            basic_results = run_basic_pipeline(config)
                        st.success("Basic pipeline completed.")
                        summary = basic_results["feature_summary"]
                        metric_cols = st.columns(3)
                        metric_cols[0].metric(
                            "Merged Rows",
                            f"{summary['merged_row_count']:,}",
                        )
                        metric_cols[1].metric(
                            "Feature Rows",
                            f"{summary['feature_row_count']:,}",
                        )
                        metric_cols[2].metric(
                            "Feature Count",
                            f"{summary['feature_count']:,}",
                        )
                        st.dataframe(
                            style_metric_table(basic_results["metrics_df"]),
                            width="stretch",
                        )
                        st.write("Output files created:")
                        st.write(list_run_output_files(config.output_dir))

                if full_clicked:
                    report = validate_dataset(config)
                    show_validation_report(report)
                    if report.get("validation_status") != "pass":
                        st.error("Validation failed. Full pipeline was not run.")
                    else:
                        with st.spinner(
                            "Running walk-forward validation and battery backtest..."
                        ):
                            full_results = run_full_pipeline(config)
                        st.success("Walk-forward + battery backtest completed.")
                        if "walk_forward_results" in full_results:
                            _, overall_df, _ = full_results["walk_forward_results"]
                            st.markdown("#### Walk-forward Overall Metrics")
                            st.dataframe(style_metric_table(overall_df), width="stretch")
                            best_wf = overall_df.sort_values(
                                "weighted_average_mae"
                            ).iloc[0]
                            st.metric(
                                "Best Model by MAE",
                                best_wf["model"],
                                f"MAE {best_wf['weighted_average_mae']:.3f}",
                            )
                        if "battery_results" in full_results:
                            battery_df, _ = full_results["battery_results"]
                            st.markdown("#### Battery Backtest Results")
                            st.dataframe(style_metric_table(battery_df), width="stretch")
                            strategy_df = battery_df.loc[
                                ~battery_df["Model"].str.contains(
                                    "Benchmark|Hindsight",
                                    regex=True,
                                )
                            ]
                            best_strategy = strategy_df.sort_values(
                                "Total Net Revenue",
                                ascending=False,
                            ).iloc[0]
                            st.metric(
                                "Best Strategy by Net Revenue",
                                best_strategy["Model"],
                                format_dollars(best_strategy["Total Net Revenue"]),
                            )
                        st.write("Output files created:")
                        st.write(list_run_output_files(config.output_dir))
            except Exception as exc:
                st.error(f"Custom run failed: {exc}")
