"""PJM generation-by-fuel loading and feature utilities."""

import re
from pathlib import Path

import pandas as pd


BASE_GENERATION_COLUMNS = [
    "coal_generation_mw",
    "gas_generation_mw",
    "hydro_generation_mw",
    "nuclear_generation_mw",
    "oil_generation_mw",
    "solar_generation_mw",
    "wind_generation_mw",
    "other_generation_mw",
]
GENERATION_FEATURE_COLUMNS = [
    *BASE_GENERATION_COLUMNS,
    "total_generation_mw",
    "gas_share",
    "coal_share",
    "nuclear_share",
    "wind_share",
    "solar_share",
    "renewable_generation_mw",
    "renewable_share",
    "thermal_generation_mw",
    "thermal_share",
]
PRIMARY_FUELS = {"coal", "gas", "hydro", "nuclear", "oil", "solar", "wind"}


def _snake_case(value: str) -> str:
    """Normalize a fuel label into a snake_case identifier."""
    value = str(value).strip().lower()
    value = re.sub(r"[^a-z0-9]+", "_", value)
    return value.strip("_")


def load_generation_by_fuel(
    path: str = "data/raw/pjm_generation_by_fuel.csv",
) -> pd.DataFrame:
    """Load PJM generation-by-fuel data in long format."""
    generation_path = Path(path)
    if not generation_path.exists():
        raise FileNotFoundError(
            f"PJM generation by fuel file not found: {generation_path}."
        )

    generation_df = pd.read_csv(generation_path)
    generation_df.columns = (
        generation_df.columns.str.strip()
        .str.lower()
        .str.replace(" ", "_", regex=False)
    )

    required_columns = {"datetime_beginning_ept", "fuel_type", "mw"}
    missing_columns = required_columns - set(generation_df.columns)
    if missing_columns:
        raise ValueError(
            "Generation by fuel CSV is missing required column(s): "
            f"{', '.join(sorted(missing_columns))}."
        )

    cleaned_df = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(
                generation_df["datetime_beginning_ept"],
                format="%m/%d/%Y %I:%M:%S %p",
                errors="coerce",
            ),
            "fuel_type": generation_df["fuel_type"].astype(str).str.strip(),
            "mw": pd.to_numeric(generation_df["mw"], errors="coerce"),
        }
    )
    cleaned_df = cleaned_df.dropna(subset=["timestamp", "fuel_type", "mw"])
    cleaned_df = cleaned_df.sort_values(["timestamp", "fuel_type"]).reset_index(
        drop=True
    )

    return cleaned_df


def build_generation_mix_features(gen_df: pd.DataFrame) -> pd.DataFrame:
    """Convert long-format generation rows into hourly generation mix features."""
    feature_df = gen_df.copy()
    feature_df["fuel_key"] = feature_df["fuel_type"].map(_snake_case)
    feature_df["fuel_bucket"] = feature_df["fuel_key"].where(
        feature_df["fuel_key"].isin(PRIMARY_FUELS), "other"
    )

    mix_df = (
        feature_df.pivot_table(
            index="timestamp",
            columns="fuel_bucket",
            values="mw",
            aggfunc="sum",
            fill_value=0,
        )
        .reset_index()
        .rename_axis(columns=None)
    )

    for fuel in [*sorted(PRIMARY_FUELS), "other"]:
        if fuel not in mix_df.columns:
            mix_df[fuel] = 0

    rename_map = {fuel: f"{fuel}_generation_mw" for fuel in PRIMARY_FUELS}
    rename_map["other"] = "other_generation_mw"
    mix_df = mix_df.rename(columns=rename_map)

    for column in BASE_GENERATION_COLUMNS:
        if column not in mix_df.columns:
            mix_df[column] = 0
        mix_df[column] = pd.to_numeric(mix_df[column], errors="coerce").fillna(0)

    mix_df["total_generation_mw"] = mix_df[BASE_GENERATION_COLUMNS].sum(axis=1)
    denominator = mix_df["total_generation_mw"].replace(0, pd.NA)

    mix_df["gas_share"] = mix_df["gas_generation_mw"] / denominator
    mix_df["coal_share"] = mix_df["coal_generation_mw"] / denominator
    mix_df["nuclear_share"] = mix_df["nuclear_generation_mw"] / denominator
    mix_df["wind_share"] = mix_df["wind_generation_mw"] / denominator
    mix_df["solar_share"] = mix_df["solar_generation_mw"] / denominator
    mix_df["renewable_generation_mw"] = (
        mix_df["wind_generation_mw"]
        + mix_df["solar_generation_mw"]
        + mix_df["hydro_generation_mw"]
    )
    mix_df["renewable_share"] = mix_df["renewable_generation_mw"] / denominator
    mix_df["thermal_generation_mw"] = (
        mix_df["gas_generation_mw"]
        + mix_df["coal_generation_mw"]
        + mix_df["oil_generation_mw"]
    )
    mix_df["thermal_share"] = mix_df["thermal_generation_mw"] / denominator

    share_columns = [
        "gas_share",
        "coal_share",
        "nuclear_share",
        "wind_share",
        "solar_share",
        "renewable_share",
        "thermal_share",
    ]
    mix_df[share_columns] = (
        mix_df[share_columns]
        .replace([float("inf"), float("-inf")], 0)
        .fillna(0)
    )

    return mix_df[["timestamp", *GENERATION_FEATURE_COLUMNS]].sort_values(
        "timestamp"
    ).reset_index(drop=True)


if __name__ == "__main__":
    generation_long_df = load_generation_by_fuel()
    generation_mix_df = build_generation_mix_features(generation_long_df)

    print(f"Raw row count: {len(generation_long_df)}")
    print(f"Hourly generation mix row count: {len(generation_mix_df)}")
    print(
        "Timestamp min/max: "
        f"{generation_mix_df['timestamp'].min()} / "
        f"{generation_mix_df['timestamp'].max()}"
    )
    print(f"Fuel types found: {sorted(generation_long_df['fuel_type'].unique())}")
    print(f"Output columns: {list(generation_mix_df.columns)}")
    print("First 5 rows:")
    print(generation_mix_df.head())
    print("Missing values by column:")
    print(generation_mix_df.isna().sum())
