"""Henry Hub natural gas price loading utilities."""

from pathlib import Path

import pandas as pd


GAS_COLUMNS = [
    "gas_price",
    "gas_price_change_1d",
    "gas_price_rolling_7d",
    "gas_price_rolling_30d",
]


def _resolve_gas_path(path: str) -> Path:
    """Resolve the expected gas CSV, allowing exported filenames with prefixes."""
    gas_path = Path(path)
    if gas_path.exists():
        return gas_path

    double_suffix_path = Path(f"{path}.csv")
    if double_suffix_path.exists():
        return double_suffix_path

    matches = sorted(gas_path.parent.glob(f"*{gas_path.name}"))
    if matches:
        return matches[0]

    return gas_path


def inspect_henry_hub_schema(path: str = "data/external/henry_hub_2025.csv") -> dict:
    """Inspect the gas CSV schema used by the loader."""
    gas_path = _resolve_gas_path(path)
    if not gas_path.exists():
        raise FileNotFoundError(
            f"Henry Hub gas price file not found: {gas_path}. "
            "Gas features will use neutral placeholders."
        )

    raw_columns = list(pd.read_csv(gas_path, nrows=0).columns)
    normalized_columns = [column.strip().lower() for column in raw_columns]
    date_column = next(
        (
            column
            for column in ["date", "observation_date"]
            if column in normalized_columns
        ),
        None,
    )
    gas_price_column = next(
        (column for column in ["dhhngsp", "gas_price"] if column in normalized_columns),
        None,
    )

    return {
        "path": gas_path,
        "raw_columns": raw_columns,
        "normalized_columns": normalized_columns,
        "date_column": date_column,
        "gas_price_column": gas_price_column,
    }


def load_henry_hub_gas_price(
    path: str = "data/external/henry_hub_2025.csv",
) -> pd.DataFrame:
    """Load Henry Hub daily spot gas prices from a FRED CSV export."""
    gas_path = _resolve_gas_path(path)
    if not gas_path.exists():
        raise FileNotFoundError(
            f"Henry Hub gas price file not found: {gas_path}. "
            "Gas features will use neutral placeholders."
        )

    gas_df = pd.read_csv(gas_path, na_values=[".", ""])
    gas_df.columns = gas_df.columns.str.strip().str.lower()
    gas_df = gas_df.rename(
        columns={
            "date": "date",
            "observation_date": "date",
            "dhhngsp": "gas_price",
        }
    )

    if "date" not in gas_df.columns or "gas_price" not in gas_df.columns:
        raise ValueError("Henry Hub CSV must include DATE and DHHNGSP columns.")

    gas_df["date"] = pd.to_datetime(gas_df["date"], errors="coerce").dt.date
    gas_df["gas_price"] = pd.to_numeric(gas_df["gas_price"], errors="coerce")
    gas_df = gas_df.dropna(subset=["date", "gas_price"])
    gas_df = gas_df.sort_values("date")
    gas_df = gas_df.drop_duplicates(subset=["date"], keep="last")
    gas_df = gas_df.reset_index(drop=True)

    gas_df["gas_price_change_1d"] = gas_df["gas_price"] - gas_df["gas_price"].shift(1)
    shifted_gas = gas_df["gas_price"].shift(1)
    gas_df["gas_price_rolling_7d"] = shifted_gas.rolling(
        window=7, min_periods=1
    ).mean()
    gas_df["gas_price_rolling_30d"] = shifted_gas.rolling(
        window=30, min_periods=1
    ).mean()

    for column in GAS_COLUMNS:
        gas_df[column] = pd.to_numeric(gas_df[column], errors="coerce").fillna(0)

    return gas_df[["date", *GAS_COLUMNS]]


if __name__ == "__main__":
    try:
        schema = inspect_henry_hub_schema()
        print(f"Gas file: {schema['path'].name}")
        print(f"Original columns: {schema['raw_columns']}")
        print(f"Normalized columns: {schema['normalized_columns']}")
        print(f"Selected date column: {schema['date_column']}")
        print(f"Selected gas price column: {schema['gas_price_column']}")
        henry_hub_df = load_henry_hub_gas_price()
    except (FileNotFoundError, ValueError) as exc:
        print(f"Warning: {exc}")
        henry_hub_df = pd.DataFrame(columns=["date", *GAS_COLUMNS])

    if henry_hub_df.empty:
        print("Total row count: 0")
        print("Date min/max: None / None")
        print("Valid 2025 row count: 0")
        print("2025 date min/max: None / None")
        print("Missing gas price count: 0")
        print("First 5 rows:")
        print(henry_hub_df.head())
        print("Last 5 rows:")
        print(henry_hub_df.tail())
    else:
        date_series = pd.to_datetime(henry_hub_df["date"])
        mask_2025 = (date_series >= "2025-01-01") & (date_series < "2026-01-01")
        gas_2025_df = henry_hub_df.loc[mask_2025]

        print(f"Total row count: {len(henry_hub_df)}")
        print(f"Date min/max: {henry_hub_df['date'].min()} / {henry_hub_df['date'].max()}")
        print(f"Valid 2025 row count: {len(gas_2025_df)}")
        if gas_2025_df.empty:
            print("2025 date min/max: None / None")
        else:
            print(
                "2025 date min/max: "
                f"{gas_2025_df['date'].min()} / {gas_2025_df['date'].max()}"
            )
        print(f"Missing gas price count: {henry_hub_df['gas_price'].isna().sum()}")
        print("First 5 rows:")
        print(henry_hub_df.head())
        print("Last 5 rows:")
        print(henry_hub_df.tail())
