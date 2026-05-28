"""Utilities for loading and organizing PJM market data."""

from pathlib import Path

import pandas as pd

try:
    from src.gas_data import load_henry_hub_gas_price
    from src.generation_data import (
        GENERATION_FEATURE_COLUMNS,
        build_generation_mix_features,
        load_generation_by_fuel,
    )
    from src.generate_sample_data import generate_sample_data
except ImportError:
    from gas_data import load_henry_hub_gas_price
    from generation_data import (
        GENERATION_FEATURE_COLUMNS,
        build_generation_mix_features,
        load_generation_by_fuel,
    )
    from generate_sample_data import generate_sample_data


GAS_PLACEHOLDERS = {
    "gas_price": 0,
    "gas_price_change_1d": 0,
    "gas_price_rolling_7d": 0,
    "gas_price_rolling_30d": 0,
}

WEATHER_PLACEHOLDERS = {
    "avg_temperature": 65,
    "max_temperature": 65,
    "min_temperature": 65,
    "avg_apparent_temperature": 65,
    "avg_relative_humidity": 50,
    "avg_wind_speed": 0,
    "avg_shortwave_radiation": 0,
    "avg_precipitation": 0,
    "cooling_degree_hour": 0,
    "heating_degree_hour": 0,
    "extreme_heat_flag": 0,
    "extreme_cold_flag": 0,
}

GENERATION_PLACEHOLDERS = {column: 0 for column in GENERATION_FEATURE_COLUMNS}


def load_sample_data(path: str = "data/sample/pjm_sample_data.csv") -> pd.DataFrame:
    """Load sample PJM data, generating it first if the CSV is missing."""
    data_path = Path(path)

    if not data_path.exists():
        generate_sample_data(output_path=path)

    df = pd.read_csv(data_path, parse_dates=["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)

    return df


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize PJM CSV column names for easier matching."""
    df = df.copy()
    df.columns = (
        df.columns.str.strip()
        .str.lower()
        .str.replace(" ", "_", regex=False)
        .str.replace("-", "_", regex=False)
    )
    return df


def _find_column(df: pd.DataFrame, candidates: list[str], column_type: str) -> str:
    """Return the first matching column from a list of candidate names."""
    for candidate in candidates:
        if candidate in df.columns:
            return candidate

    raise ValueError(
        f"Could not identify {column_type} column. Available columns: "
        f"{', '.join(df.columns)}"
    )


def _resolve_csv_path(path: str) -> Path:
    """Resolve an expected CSV path, allowing a common accidental .csv.csv suffix."""
    csv_path = Path(path)
    if csv_path.exists():
        return csv_path

    double_suffix_path = Path(f"{path}.csv")
    if double_suffix_path.exists():
        return double_suffix_path

    return csv_path


def _parse_pjm_timestamp(timestamp_series: pd.Series) -> pd.Series:
    """Parse common PJM Data Miner timestamp strings consistently."""
    parsed_timestamps = pd.to_datetime(
        timestamp_series,
        format="%m/%d/%Y %I:%M:%S %p",
        errors="coerce",
    )

    if parsed_timestamps.isna().any():
        fallback_timestamps = pd.to_datetime(timestamp_series, errors="coerce")
        parsed_timestamps = parsed_timestamps.fillna(fallback_timestamps)

    return parsed_timestamps


def _prepare_lmp_frame(
    df: pd.DataFrame,
    price_column_candidates: list[str],
    price_output_column: str,
    location_name: str,
) -> pd.DataFrame:
    """Clean one PJM LMP CSV into timestamp, location, and price columns."""
    timestamp_column = _find_column(
        df,
        [
            "datetime_beginning_ept",
            "datetime_beginning_utc",
            "datetime_beginning",
        ],
        "timestamp",
    )
    price_column = _find_column(df, price_column_candidates, "LMP price")

    location_column = None
    for candidate in ["pricing_node_name", "pnode_name", "location"]:
        if candidate in df.columns:
            location_column = candidate
            break

    if location_column is not None:
        location_mask = df[location_column].astype(str).str.contains(
            location_name, case=False, na=False
        )
        df = df.loc[location_mask].copy()
        df["location"] = location_name
    else:
        df = df.copy()
        df["location"] = location_name

    cleaned_df = pd.DataFrame(
        {
            "timestamp": _parse_pjm_timestamp(df[timestamp_column]),
            "location": df["location"],
            price_output_column: pd.to_numeric(df[price_column], errors="coerce"),
        }
    )
    cleaned_df = cleaned_df.dropna(subset=["timestamp", price_output_column])

    cleaned_df = cleaned_df.sort_values("timestamp")
    cleaned_df = cleaned_df.drop_duplicates(subset=["timestamp"], keep="last")
    cleaned_df = cleaned_df.reset_index(drop=True)

    return cleaned_df


def _load_pjm_lmp_csv_parts(
    da_path: str = "data/raw/pjm_da_lmp.csv",
    rt_path: str = "data/raw/pjm_rt_lmp.csv",
    location_name: str = "WESTERN HUB",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load and clean DA, RT, and merged PJM LMP CSV data."""
    da_file = _resolve_csv_path(da_path)
    rt_file = _resolve_csv_path(rt_path)

    missing_files = [str(path) for path in [da_file, rt_file] if not path.exists()]
    if missing_files:
        raise FileNotFoundError(
            "Missing PJM LMP CSV file(s): "
            f"{', '.join(missing_files)}. Place PJM Data Miner DA and RT hourly "
            "LMP CSV files in data/raw/ as pjm_da_lmp.csv and pjm_rt_lmp.csv."
        )

    da_df = _normalize_columns(pd.read_csv(da_file))
    rt_df = _normalize_columns(pd.read_csv(rt_file))

    da_clean_df = _prepare_lmp_frame(
        da_df,
        ["total_lmp_day_ahead", "total_lmp_da", "total_lmp"],
        "da_lmp",
        location_name,
    )
    rt_clean_df = _prepare_lmp_frame(
        rt_df,
        ["total_lmp_real_time", "total_lmp_rt", "total_lmp"],
        "rt_lmp",
        location_name,
    )

    merged_df = da_clean_df.merge(
        rt_clean_df[["timestamp", "rt_lmp"]], on="timestamp", how="inner"
    )
    merged_df = merged_df.dropna(subset=["da_lmp", "rt_lmp"])
    merged_df = merged_df[["timestamp", "location", "da_lmp", "rt_lmp"]]
    merged_df = merged_df.sort_values("timestamp").reset_index(drop=True)

    return da_clean_df, rt_clean_df, merged_df


def load_pjm_lmp_csv(
    da_path: str = "data/raw/pjm_da_lmp.csv",
    rt_path: str = "data/raw/pjm_rt_lmp.csv",
    location_name: str = "WESTERN HUB",
) -> pd.DataFrame:
    """Load manually downloaded PJM Data Miner DA and RT LMP CSV files."""
    _, _, merged_df = _load_pjm_lmp_csv_parts(da_path, rt_path, location_name)
    return merged_df


def _load_pjm_load_data_parts(
    forecast_path: str = "data/raw/pjm_load_forecast.csv",
    actual_path: str = "data/raw/pjm_actual_load.csv",
    forecast_lag_hours: int = 24,
) -> tuple[int, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load PJM forecast/actual load data and expose intermediate diagnostics."""
    forecast_file = _resolve_csv_path(forecast_path)
    actual_file = _resolve_csv_path(actual_path)

    missing_files = [
        str(path) for path in [forecast_file, actual_file] if not path.exists()
    ]
    if missing_files:
        raise FileNotFoundError(
            "Missing PJM load CSV file(s): "
            f"{', '.join(missing_files)}. Load placeholders will be used."
        )

    forecast_raw_df = _normalize_columns(pd.read_csv(forecast_file))
    actual_raw_df = _normalize_columns(pd.read_csv(actual_file))
    forecast_raw_count = len(forecast_raw_df)

    if "forecast_area" in forecast_raw_df.columns:
        forecast_raw_df = forecast_raw_df.loc[
            forecast_raw_df["forecast_area"].astype(str).str.upper() == "RTO"
        ].copy()

    forecast_df = pd.DataFrame(
        {
            "timestamp": _parse_pjm_timestamp(
                forecast_raw_df["forecast_hour_beginning_ept"]
            ),
            "forecast_evaluated_at": _parse_pjm_timestamp(
                forecast_raw_df["evaluated_at_ept"]
            ),
            "load_forecast": pd.to_numeric(
                forecast_raw_df["forecast_load_mw"], errors="coerce"
            ),
        }
    )
    forecast_df = forecast_df.dropna(
        subset=["timestamp", "forecast_evaluated_at", "load_forecast"]
    )
    forecast_df["forecast_lead_time_hours"] = (
        forecast_df["timestamp"] - forecast_df["forecast_evaluated_at"]
    ).dt.total_seconds() / 3600
    forecast_positive_lead_df = forecast_df.loc[
        forecast_df["forecast_lead_time_hours"] > 0
    ].copy()
    forecast_after_lag_df = forecast_positive_lead_df.loc[
        forecast_positive_lead_df["forecast_lead_time_hours"] >= forecast_lag_hours
    ].copy()

    if forecast_positive_lead_df.empty:
        raise ValueError("No valid load forecast rows have positive lead time.")

    preferred_forecast_df = (
        forecast_after_lag_df.sort_values(["timestamp", "forecast_evaluated_at"])
        .drop_duplicates(subset=["timestamp"], keep="last")
    )
    preferred_forecast_df["forecast_selection_type"] = "24h_or_more"

    preferred_timestamps = set(preferred_forecast_df["timestamp"])
    fallback_forecast_df = forecast_positive_lead_df.loc[
        ~forecast_positive_lead_df["timestamp"].isin(preferred_timestamps)
    ].copy()
    fallback_forecast_df = (
        fallback_forecast_df.sort_values(["timestamp", "forecast_lead_time_hours"])
        .drop_duplicates(subset=["timestamp"], keep="last")
    )
    fallback_forecast_df["forecast_selection_type"] = "fallback_positive_lead"

    selected_forecast_df = pd.concat(
        [preferred_forecast_df, fallback_forecast_df], ignore_index=True
    )
    selected_forecast_df = selected_forecast_df.sort_values("timestamp").reset_index(
        drop=True
    )

    area_masks = []
    for area_column in ["zone", "load_area"]:
        if area_column in actual_raw_df.columns:
            area_masks.append(actual_raw_df[area_column].astype(str).str.upper() == "RTO")
    if area_masks:
        actual_mask = area_masks[0]
        for area_mask in area_masks[1:]:
            actual_mask = actual_mask | area_mask
        actual_raw_df = actual_raw_df.loc[actual_mask].copy()

    actual_df = pd.DataFrame(
        {
            "timestamp": _parse_pjm_timestamp(actual_raw_df["datetime_beginning_ept"]),
            "actual_load": pd.to_numeric(actual_raw_df["mw"], errors="coerce"),
        }
    )
    actual_df = actual_df.dropna(subset=["timestamp", "actual_load"])
    actual_df = (
        actual_df.sort_values("timestamp")
        .drop_duplicates(subset=["timestamp"], keep="last")
        .reset_index(drop=True)
    )

    load_df = selected_forecast_df.merge(actual_df, on="timestamp", how="inner")
    load_df["load_forecast_error"] = (
        load_df["actual_load"] - load_df["load_forecast"]
    )
    load_df = load_df.sort_values("timestamp").drop_duplicates(
        subset=["timestamp"], keep="last"
    )
    load_df = load_df.reset_index(drop=True)

    return (
        forecast_raw_count,
        forecast_positive_lead_df,
        forecast_after_lag_df,
        selected_forecast_df,
        actual_df,
        load_df[
            [
                "timestamp",
                "load_forecast",
                "actual_load",
                "load_forecast_error",
                "forecast_evaluated_at",
                "forecast_lead_time_hours",
                "forecast_selection_type",
            ]
        ],
    )


def load_pjm_load_data(
    forecast_path: str = "data/raw/pjm_load_forecast.csv",
    actual_path: str = "data/raw/pjm_actual_load.csv",
    forecast_lag_hours: int = 24,
) -> pd.DataFrame:
    """Load PJM historical load forecast and actual metered load CSV files."""
    _, _, _, _, _, load_df = _load_pjm_load_data_parts(
        forecast_path, actual_path, forecast_lag_hours
    )
    return load_df


def load_regional_weather_proxy(
    path: str = "data/external/weather_western_hub_2025.csv",
) -> pd.DataFrame | None:
    """Load the regional Western Hub weather proxy if it exists."""
    weather_path = Path(path)
    if not weather_path.exists():
        return None

    weather_df = pd.read_csv(weather_path)
    weather_df["timestamp"] = pd.to_datetime(weather_df["timestamp"], errors="coerce")
    weather_df = weather_df.dropna(subset=["timestamp"])
    weather_df = weather_df.sort_values("timestamp")
    weather_df = weather_df.drop_duplicates(subset=["timestamp"], keep="last")
    weather_df = weather_df.reset_index(drop=True)

    return weather_df


def merge_henry_hub_gas_features(
    hourly_df: pd.DataFrame, gas_df: pd.DataFrame | None
) -> pd.DataFrame:
    """Merge daily Henry Hub gas features onto an hourly PJM dataset."""
    merged_df = hourly_df.copy()
    merged_df["date"] = pd.to_datetime(merged_df["timestamp"]).dt.normalize()

    if gas_df is not None and not gas_df.empty:
        gas_merge_df = gas_df.copy()
        gas_merge_df["date"] = pd.to_datetime(gas_merge_df["date"]).dt.normalize()

        min_date = merged_df["date"].min()
        max_date = merged_df["date"].max()
        gas_merge_df = gas_merge_df.loc[
            (gas_merge_df["date"] >= min_date) & (gas_merge_df["date"] <= max_date)
        ].copy()
        gas_merge_df = gas_merge_df.sort_values("date")
        gas_merge_df = gas_merge_df.drop_duplicates(subset=["date"], keep="last")

        merged_df = merged_df.merge(gas_merge_df, on="date", how="left")

    for column, default_value in GAS_PLACEHOLDERS.items():
        if column not in merged_df.columns:
            merged_df[column] = default_value
        merged_df[column] = (
            pd.to_numeric(merged_df[column], errors="coerce")
            .ffill()
            .bfill()
            .fillna(default_value)
        )

    return merged_df.drop(columns=["date"])


def merge_generation_mix_features(
    hourly_df: pd.DataFrame, generation_mix_df: pd.DataFrame | None
) -> pd.DataFrame:
    """Merge hourly generation mix features onto the PJM modeling dataset."""
    merged_df = hourly_df.copy()

    if generation_mix_df is not None and not generation_mix_df.empty:
        merged_df = merged_df.merge(generation_mix_df, on="timestamp", how="left")

    for column, default_value in GENERATION_PLACEHOLDERS.items():
        if column not in merged_df.columns:
            merged_df[column] = default_value
        merged_df[column] = pd.to_numeric(merged_df[column], errors="coerce").fillna(
            default_value
        )

    return merged_df


def load_real_pjm_dataset_with_load(
    raw_dir: str = "data/raw",
    external_dir: str = "data/external",
    use_load_features: bool = True,
    use_weather_features: bool = True,
    use_gas_features: bool = True,
    use_generation_features: bool = True,
) -> pd.DataFrame:
    """Load real PJM LMP data and merge optional load, weather, gas, and generation."""
    raw_path = Path(raw_dir)
    external_path = Path(external_dir)
    price_df = load_pjm_lmp_csv(
        da_path=str(raw_path / "pjm_da_lmp.csv"),
        rt_path=str(raw_path / "pjm_rt_lmp.csv"),
    )

    if use_load_features:
        try:
            load_df = load_pjm_load_data(
                forecast_path=str(raw_path / "pjm_load_forecast.csv"),
                actual_path=str(raw_path / "pjm_actual_load.csv"),
            )
            merged_df = price_df.merge(load_df, on="timestamp", how="left")
            load_loaded = True
        except (FileNotFoundError, ValueError) as exc:
            print(f"Warning: {exc} Using load placeholders.")
            merged_df = price_df.copy()
            load_loaded = False
    else:
        merged_df = price_df.copy()
        load_loaded = False

    for column in ["load_forecast", "actual_load", "load_forecast_error"]:
        if column not in merged_df.columns:
            merged_df[column] = 0
        merged_df[column] = pd.to_numeric(merged_df[column], errors="coerce").fillna(0)

    if "forecast_evaluated_at" not in merged_df.columns:
        merged_df["forecast_evaluated_at"] = pd.NaT
    if "forecast_lead_time_hours" not in merged_df.columns:
        merged_df["forecast_lead_time_hours"] = 0
    if "forecast_selection_type" not in merged_df.columns:
        merged_df["forecast_selection_type"] = "placeholder"

    merged_df["forecast_lead_time_hours"] = pd.to_numeric(
        merged_df["forecast_lead_time_hours"], errors="coerce"
    ).fillna(0)
    merged_df["forecast_selection_type"] = merged_df[
        "forecast_selection_type"
    ].fillna("placeholder")

    if load_loaded:
        print("PJM load data loaded and merged.")
    else:
        print("PJM load CSV files missing. Using load placeholders.")

    weather_df = (
        load_regional_weather_proxy(str(external_path / "weather_western_hub_2025.csv"))
        if use_weather_features
        else None
    )
    if weather_df is not None:
        merged_df = merged_df.merge(weather_df, on="timestamp", how="left")
        print("Regional weather proxy loaded and merged.")
    else:
        print("Weather file not found. Weather features will use neutral placeholders.")

    for column, default_value in WEATHER_PLACEHOLDERS.items():
        if column not in merged_df.columns:
            merged_df[column] = default_value
        merged_df[column] = pd.to_numeric(merged_df[column], errors="coerce")
        if column in {"extreme_heat_flag", "extreme_cold_flag"}:
            merged_df[column] = merged_df[column].fillna(default_value).astype(int)
        else:
            merged_df[column] = merged_df[column].fillna(default_value)

    if use_gas_features:
        try:
            gas_df = load_henry_hub_gas_price(str(external_path / "henry_hub_2025.csv"))
            merged_df = merge_henry_hub_gas_features(merged_df, gas_df)
            print("Henry Hub gas price data loaded and merged.")
        except (FileNotFoundError, ValueError) as exc:
            print(f"Warning: {exc}")
            print("Gas price file missing. Gas features will use neutral placeholders.")
            merged_df = merge_henry_hub_gas_features(merged_df, None)
    else:
        merged_df = merge_henry_hub_gas_features(merged_df, None)

    if use_generation_features:
        try:
            generation_long_df = load_generation_by_fuel(
                str(raw_path / "pjm_generation_by_fuel.csv")
            )
            generation_mix_df = build_generation_mix_features(generation_long_df)
            merged_df = merge_generation_mix_features(merged_df, generation_mix_df)
            print("PJM generation by fuel data loaded and merged.")
        except (FileNotFoundError, ValueError) as exc:
            print(f"Warning: {exc}")
            print("Generation by fuel file missing. Generation features will use neutral placeholders.")
            merged_df = merge_generation_mix_features(merged_df, None)
    else:
        merged_df = merge_generation_mix_features(merged_df, None)

    return merged_df[
        [
            "timestamp",
            "location",
            "da_lmp",
            "rt_lmp",
            "load_forecast",
            "actual_load",
            "load_forecast_error",
            "forecast_evaluated_at",
            "forecast_lead_time_hours",
            "forecast_selection_type",
            *WEATHER_PLACEHOLDERS.keys(),
            *GAS_PLACEHOLDERS.keys(),
            *GENERATION_PLACEHOLDERS.keys(),
        ]
    ]


def load_project_data(use_real_data: bool = False) -> pd.DataFrame:
    """Load either generated sample data or manually downloaded PJM CSV data."""
    if not use_real_data:
        return load_sample_data()

    return load_real_pjm_dataset_with_load()


if __name__ == "__main__":
    merged_lmp_df = load_pjm_lmp_csv()
    da_lmp_df, rt_lmp_df, _ = _load_pjm_lmp_csv_parts()
    weather_df = load_regional_weather_proxy()
    try:
        gas_df = load_henry_hub_gas_price()
    except (FileNotFoundError, ValueError) as exc:
        print(f"Warning: {exc}")
        gas_df = pd.DataFrame(columns=["date", *GAS_PLACEHOLDERS.keys()])
    try:
        generation_long_df = load_generation_by_fuel()
        generation_mix_df = build_generation_mix_features(generation_long_df)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Warning: {exc}")
        generation_long_df = pd.DataFrame(columns=["timestamp", "fuel_type", "mw"])
        generation_mix_df = pd.DataFrame(
            columns=["timestamp", *GENERATION_PLACEHOLDERS.keys()]
        )

    try:
        (
            forecast_raw_count,
            forecast_positive_lead_df,
            forecast_after_lag_df,
            selected_forecast_df,
            actual_load_df,
            load_df,
        ) = _load_pjm_load_data_parts()
        merged_lmp_load_weather_gas_generation_df = load_real_pjm_dataset_with_load()
    except (FileNotFoundError, ValueError) as exc:
        print(f"Warning: {exc} Using load placeholders.")
        forecast_raw_count = 0
        forecast_positive_lead_df = pd.DataFrame()
        forecast_after_lag_df = pd.DataFrame()
        selected_forecast_df = pd.DataFrame()
        actual_load_df = pd.DataFrame()
        load_df = pd.DataFrame()
        merged_lmp_load_weather_gas_generation_df = load_real_pjm_dataset_with_load()

    real_load_mask = (
        merged_lmp_load_weather_gas_generation_df["forecast_selection_type"] != "placeholder"
    )
    weather_missing_values = merged_lmp_load_weather_gas_generation_df[
        list(WEATHER_PLACEHOLDERS.keys())
    ].isna().sum()
    gas_missing_values = merged_lmp_load_weather_gas_generation_df[
        list(GAS_PLACEHOLDERS.keys())
    ].isna().sum()
    generation_missing_values = merged_lmp_load_weather_gas_generation_df[
        list(GENERATION_PLACEHOLDERS.keys())
    ].isna().sum()
    if gas_df.empty:
        gas_rows_in_range = 0
    else:
        gas_dates = pd.to_datetime(gas_df["date"]).dt.normalize()
        pjm_dates = pd.to_datetime(
            merged_lmp_load_weather_gas_generation_df["timestamp"]
        ).dt.normalize()
        gas_rows_in_range = int(
            ((gas_dates >= pjm_dates.min()) & (gas_dates <= pjm_dates.max())).sum()
        )

    print(f"LMP row count: {len(merged_lmp_df)}")
    print(f"Load row count: {len(load_df)}")
    print(f"Weather row count: {0 if weather_df is None else len(weather_df)}")
    print(f"Gas row count: {len(gas_df)}")
    if gas_df.empty:
        print("Gas date min/max: None / None")
    else:
        print(f"Gas date min/max: {gas_df['date'].min()} / {gas_df['date'].max()}")
    print(f"Valid gas rows in PJM date range: {gas_rows_in_range}")
    print(f"Generation raw row count: {len(generation_long_df)}")
    print(f"Generation hourly row count: {len(generation_mix_df)}")
    if generation_mix_df.empty:
        print("Generation timestamp min/max: None / None")
    else:
        print(
            "Generation timestamp min/max: "
            f"{generation_mix_df['timestamp'].min()} / "
            f"{generation_mix_df['timestamp'].max()}"
        )
    print(f"Forecast raw row count: {forecast_raw_count}")
    print(
        "Forecast rows with positive lead time: "
        f"{len(forecast_positive_lead_df)}"
    )
    print(f"Forecast rows after lag filter: {len(forecast_after_lag_df)}")
    print(f"Selected forecast row count: {len(selected_forecast_df)}")
    if not selected_forecast_df.empty:
        print("Count by forecast_selection_type:")
        print(selected_forecast_df["forecast_selection_type"].value_counts())
        print(
            "Selected forecast timestamp min/max: "
            f"{selected_forecast_df['timestamp'].min()} / "
            f"{selected_forecast_df['timestamp'].max()}"
        )
        print(
            "Selected forecast lead time min/median/max: "
            f"{selected_forecast_df['forecast_lead_time_hours'].min()} / "
            f"{selected_forecast_df['forecast_lead_time_hours'].median()} / "
            f"{selected_forecast_df['forecast_lead_time_hours'].max()}"
        )
    print(f"Actual load row count: {len(actual_load_df)}")
    print(
        "Merged LMP + load + weather + gas + generation row count: "
        f"{len(merged_lmp_load_weather_gas_generation_df)}"
    )
    print(f"Rows with real load_forecast: {int(real_load_mask.sum())}")
    print(f"Rows with placeholder load_forecast: {int((~real_load_mask).sum())}")
    print(f"DA timestamp min/max: {da_lmp_df['timestamp'].min()} / {da_lmp_df['timestamp'].max()}")
    print(f"RT timestamp min/max: {rt_lmp_df['timestamp'].min()} / {rt_lmp_df['timestamp'].max()}")
    print(
        "Merged timestamp min/max: "
        f"{merged_lmp_load_weather_gas_generation_df['timestamp'].min()} / "
        f"{merged_lmp_load_weather_gas_generation_df['timestamp'].max()}"
    )
    if weather_df is not None:
        print(
            "Weather timestamp min/max: "
            f"{weather_df['timestamp'].min()} / {weather_df['timestamp'].max()}"
        )
    else:
        print("Weather timestamp min/max: None / None")
    print("Weather missing values after merge:")
    print(weather_missing_values)
    print("Missing gas values after merge:")
    print(gas_missing_values)
    print("Missing generation values after merge:")
    print(generation_missing_values)
    print("First 5 rows:")
    print(
        merged_lmp_load_weather_gas_generation_df[
            [
                "timestamp",
                "da_lmp",
                "rt_lmp",
                "load_forecast",
                "actual_load",
                "avg_temperature",
                "gas_price",
                "gas_price_change_1d",
                "gas_price_rolling_7d",
                "gas_price_rolling_30d",
                "gas_share",
                "renewable_share",
                "thermal_share",
            ]
        ].head()
    )
