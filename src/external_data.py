"""Optional weather and natural gas feature loading utilities."""

from pathlib import Path

import pandas as pd


WEATHER_COLUMNS = [
    "temperature",
    "apparent_temperature",
    "relative_humidity",
    "wind_speed",
    "shortwave_radiation",
]
GAS_COLUMNS = ["gas_price", "gas_price_change", "gas_price_rolling_7d"]


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize external data column names."""
    df = df.copy()
    df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_", regex=False)
    return df


def load_weather_data(
    path: str = "data/external/weather_western_hub_2025q1.csv",
) -> pd.DataFrame | None:
    """Load optional hourly Western Hub weather data."""
    weather_path = Path(path)
    if not weather_path.exists():
        return None

    weather_df = _normalize_columns(pd.read_csv(weather_path))
    if "timestamp" not in weather_df.columns:
        raise ValueError("Weather data must include a timestamp column.")

    weather_df["timestamp"] = pd.to_datetime(weather_df["timestamp"], errors="coerce")
    weather_df = weather_df.dropna(subset=["timestamp"]).sort_values("timestamp")

    for column in WEATHER_COLUMNS:
        if column not in weather_df.columns:
            weather_df[column] = 0
        weather_df[column] = pd.to_numeric(weather_df[column], errors="coerce").fillna(0)

    return weather_df[["timestamp", *WEATHER_COLUMNS]]


def load_gas_price_data(
    path: str = "data/external/henry_hub_2025q1.csv",
) -> pd.DataFrame | None:
    """Load optional daily Henry Hub natural gas price data."""
    gas_path = Path(path)
    if not gas_path.exists():
        return None

    gas_df = _normalize_columns(pd.read_csv(gas_path))
    if "date" not in gas_df.columns or "gas_price" not in gas_df.columns:
        raise ValueError("Gas price data must include date and gas_price columns.")

    gas_df["date"] = pd.to_datetime(gas_df["date"], errors="coerce").dt.date
    gas_df["gas_price"] = pd.to_numeric(gas_df["gas_price"], errors="coerce")
    gas_df = gas_df.dropna(subset=["date", "gas_price"]).sort_values("date")
    gas_df = gas_df.drop_duplicates(subset=["date"], keep="last")
    gas_df["gas_price_change"] = gas_df["gas_price"].diff().fillna(0)
    gas_df["gas_price_rolling_7d"] = (
        gas_df["gas_price"].rolling(window=7, min_periods=1).mean()
    )

    return gas_df[["date", *GAS_COLUMNS]]


def merge_external_features(
    price_df: pd.DataFrame,
    weather_df: pd.DataFrame | None = None,
    gas_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Merge optional weather and gas features onto hourly price data."""
    merged_df = price_df.copy()
    merged_df["timestamp"] = pd.to_datetime(merged_df["timestamp"], errors="coerce")
    merged_df = merged_df.sort_values("timestamp").reset_index(drop=True)

    if weather_df is not None:
        merged_df = merged_df.merge(weather_df, on="timestamp", how="left")

    for column in WEATHER_COLUMNS:
        if column not in merged_df.columns:
            merged_df[column] = 0
        merged_df[column] = pd.to_numeric(merged_df[column], errors="coerce").fillna(0)

    merged_df["cooling_degree_hour"] = (merged_df["temperature"] - 65).clip(lower=0)
    merged_df["heating_degree_hour"] = (65 - merged_df["temperature"]).clip(lower=0)

    merged_df["date"] = merged_df["timestamp"].dt.date
    if gas_df is not None:
        merged_df = merged_df.merge(gas_df, on="date", how="left")

    for column in GAS_COLUMNS:
        if column not in merged_df.columns:
            merged_df[column] = 0
        merged_df[column] = (
            pd.to_numeric(merged_df[column], errors="coerce")
            .ffill()
            .bfill()
            .fillna(0)
        )

    return merged_df.drop(columns=["date"])
