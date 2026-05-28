"""Build and load a regional weather proxy for PJM Western Hub."""

from pathlib import Path

import pandas as pd
import requests


OPEN_METEO_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
HOURLY_VARIABLES = [
    "temperature_2m",
    "apparent_temperature",
    "relative_humidity_2m",
    "wind_speed_10m",
    "shortwave_radiation",
    "precipitation",
]
CITIES = [
    ("Pittsburgh, PA", 40.4406, -79.9959),
    ("Columbus, OH", 39.9612, -82.9988),
    ("Cleveland, OH", 41.4993, -81.6944),
    ("Cincinnati, OH", 39.1031, -84.5120),
    ("Charleston, WV", 38.3498, -81.6326),
]
REGIONAL_WEATHER_COLUMNS = [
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
]


def fetch_open_meteo_city_weather(
    city_name: str,
    latitude: float,
    longitude: float,
    start_date: str,
    end_date: str,
) -> pd.DataFrame:
    """Fetch hourly historical weather for one city from Open-Meteo."""
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "start_date": start_date,
        "end_date": end_date,
        "hourly": ",".join(HOURLY_VARIABLES),
        "timezone": "America/New_York",
        "temperature_unit": "fahrenheit",
        "wind_speed_unit": "mph",
        "precipitation_unit": "inch",
    }
    response = requests.get(OPEN_METEO_ARCHIVE_URL, params=params, timeout=60)
    response.raise_for_status()
    hourly = response.json().get("hourly", {})

    city_df = pd.DataFrame(
        {
            "timestamp": hourly.get("time", []),
            "temperature": hourly.get("temperature_2m", []),
            "apparent_temperature": hourly.get("apparent_temperature", []),
            "relative_humidity": hourly.get("relative_humidity_2m", []),
            "wind_speed": hourly.get("wind_speed_10m", []),
            "shortwave_radiation": hourly.get("shortwave_radiation", []),
            "precipitation": hourly.get("precipitation", []),
        }
    )
    city_df["timestamp"] = pd.to_datetime(city_df["timestamp"], errors="coerce")
    city_df["city"] = city_name
    city_df = city_df.dropna(subset=["timestamp"])
    city_df = city_df.sort_values("timestamp")
    city_df = city_df.drop_duplicates(subset=["timestamp"], keep="last")
    city_df = city_df.reset_index(drop=True)

    return city_df[
        [
            "timestamp",
            "city",
            "temperature",
            "apparent_temperature",
            "relative_humidity",
            "wind_speed",
            "shortwave_radiation",
            "precipitation",
        ]
    ]


def build_regional_weather_proxy(
    output_path: str = "data/external/weather_western_hub_2025.csv",
) -> pd.DataFrame:
    """Build a multi-city regional weather proxy for PJM Western Hub."""
    city_frames = [
        fetch_open_meteo_city_weather(
            city_name=city_name,
            latitude=latitude,
            longitude=longitude,
            start_date="2025-01-01",
            end_date="2026-01-01",
        )
        for city_name, latitude, longitude in CITIES
    ]
    all_weather = pd.concat(city_frames, ignore_index=True)

    regional_df = (
        all_weather.groupby("timestamp", as_index=False)
        .agg(
            avg_temperature=("temperature", "mean"),
            max_temperature=("temperature", "max"),
            min_temperature=("temperature", "min"),
            avg_apparent_temperature=("apparent_temperature", "mean"),
            avg_relative_humidity=("relative_humidity", "mean"),
            avg_wind_speed=("wind_speed", "mean"),
            avg_shortwave_radiation=("shortwave_radiation", "mean"),
            avg_precipitation=("precipitation", "mean"),
        )
        .sort_values("timestamp")
        .reset_index(drop=True)
    )

    regional_df["cooling_degree_hour"] = (
        regional_df["avg_temperature"] - 65
    ).clip(lower=0)
    regional_df["heating_degree_hour"] = (
        65 - regional_df["avg_temperature"]
    ).clip(lower=0)
    regional_df["extreme_heat_flag"] = (
        regional_df["max_temperature"] >= 90
    ).astype(int)
    regional_df["extreme_cold_flag"] = (
        regional_df["min_temperature"] <= 20
    ).astype(int)

    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    regional_df.to_csv(output_file, index=False)

    return regional_df


def load_weather_data(
    path: str = "data/external/weather_western_hub_2025.csv",
) -> pd.DataFrame | None:
    """Load the saved regional weather proxy."""
    weather_path = Path(path)
    if not weather_path.exists():
        print("Weather file not found. Weather features will use neutral placeholders.")
        return None

    weather_df = pd.read_csv(weather_path)
    weather_df["timestamp"] = pd.to_datetime(weather_df["timestamp"], errors="coerce")
    weather_df = weather_df.dropna(subset=["timestamp"])
    weather_df = weather_df.sort_values("timestamp")
    weather_df = weather_df.drop_duplicates(subset=["timestamp"], keep="last")
    weather_df = weather_df.reset_index(drop=True)

    return weather_df


def merge_weather_features(
    df: pd.DataFrame, weather_df: pd.DataFrame | None
) -> pd.DataFrame:
    """Merge regional weather features while preserving the prior feature interface."""
    merged_df = df.copy()
    merged_df["timestamp"] = pd.to_datetime(merged_df["timestamp"], errors="coerce")
    merged_df = merged_df.sort_values("timestamp").reset_index(drop=True)

    if weather_df is not None:
        merged_df = merged_df.merge(weather_df, on="timestamp", how="left")

    defaults = {
        "avg_temperature": 65,
        "max_temperature": 65,
        "min_temperature": 65,
        "avg_apparent_temperature": 65,
        "avg_relative_humidity": 50,
        "avg_wind_speed": 0,
        "avg_shortwave_radiation": 0,
        "avg_precipitation": 0,
    }
    for column, default_value in defaults.items():
        if column not in merged_df.columns:
            merged_df[column] = default_value
        merged_df[column] = (
            pd.to_numeric(merged_df[column], errors="coerce")
            .ffill()
            .bfill()
            .fillna(default_value)
        )

    # Backward-compatible aliases for the existing feature/model pipeline.
    merged_df["temperature"] = merged_df["avg_temperature"]
    merged_df["apparent_temperature"] = merged_df["avg_apparent_temperature"]
    merged_df["relative_humidity"] = merged_df["avg_relative_humidity"]
    merged_df["wind_speed"] = merged_df["avg_wind_speed"]
    merged_df["shortwave_radiation"] = merged_df["avg_shortwave_radiation"]

    merged_df["cooling_degree_hour"] = (
        merged_df["avg_temperature"] - 65
    ).clip(lower=0)
    merged_df["heating_degree_hour"] = (
        65 - merged_df["avg_temperature"]
    ).clip(lower=0)
    merged_df["extreme_heat_flag"] = (merged_df["max_temperature"] >= 90).astype(int)
    merged_df["extreme_cold_flag"] = (merged_df["min_temperature"] <= 20).astype(int)

    return merged_df


if __name__ == "__main__":
    regional_weather = build_regional_weather_proxy()
    loaded_weather = load_weather_data()

    print(f"City count: {len(CITIES)}")
    print(f"Row count: {len(loaded_weather)}")
    print(
        "Timestamp min/max: "
        f"{loaded_weather['timestamp'].min()} / {loaded_weather['timestamp'].max()}"
    )
    print(f"Column names: {list(loaded_weather.columns)}")
    print("First 5 rows:")
    print(loaded_weather.head())
    print("Missing values by column:")
    print(loaded_weather.isna().sum())
