"""Generate reproducible PJM-style sample market data for local demos."""

from pathlib import Path

import numpy as np
import pandas as pd


def generate_sample_data(output_path: str = "data/sample/pjm_sample_data.csv") -> pd.DataFrame:
    """Create 90 days of hourly Western Hub sample data and save it as CSV."""
    rng = np.random.default_rng(seed=42)
    periods = 90 * 24
    timestamps = pd.date_range("2023-01-01", periods=periods, freq="h")

    hour = timestamps.hour.to_numpy()
    day_index = np.arange(periods) // 24

    # Daily price shape: low overnight with morning and evening peak premiums.
    morning_peak = 14 * np.exp(-0.5 * ((hour - 8) / 2.2) ** 2)
    evening_peak = 22 * np.exp(-0.5 * ((hour - 18) / 2.8) ** 2)
    overnight_discount = np.where((hour <= 5) | (hour >= 23), -8, 0)
    seasonal_price = 5 * np.sin(2 * np.pi * day_index / 90)

    gas_daily = 2.75 + np.cumsum(rng.normal(0, 0.015, 90))
    gas_price = np.repeat(gas_daily, 24)

    da_lmp = (
        32
        + morning_peak
        + evening_peak
        + overnight_discount
        + seasonal_price
        + 4 * (gas_price - gas_price.mean())
        + rng.normal(0, 2.5, periods)
    )

    rt_lmp = da_lmp + rng.normal(0, 5.0, periods)

    # Real-time markets occasionally clear at stressed or very low prices.
    spike_hours = rng.random(periods) < 0.02
    low_price_hours = rng.random(periods) < 0.015
    rt_lmp[spike_hours] += rng.uniform(40, 140, spike_hours.sum())
    rt_lmp[low_price_hours] -= rng.uniform(25, 60, low_price_hours.sum())

    # Load follows a broad seasonal trend plus daily usage shape.
    seasonal_load = 800 * np.sin(2 * np.pi * day_index / 90 - np.pi / 6)
    daily_load = 900 * np.exp(-0.5 * ((hour - 17) / 4.5) ** 2)
    load_forecast = 14500 + seasonal_load + daily_load + rng.normal(0, 120, periods)
    actual_load = load_forecast + rng.normal(0, 250, periods)

    temperature = (
        45
        + 18 * np.sin(2 * np.pi * day_index / 90 - np.pi / 4)
        + 8 * np.sin(2 * np.pi * (hour - 15) / 24)
        + rng.normal(0, 2.5, periods)
    )

    df = pd.DataFrame(
        {
            "timestamp": timestamps,
            "location": "Western Hub",
            "da_lmp": np.round(da_lmp, 2),
            "rt_lmp": np.round(rt_lmp, 2),
            "load_forecast": np.round(load_forecast, 1),
            "actual_load": np.round(actual_load, 1),
            "temperature": np.round(temperature, 1),
            "gas_price": np.round(gas_price, 3),
        }
    )

    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_file, index=False)

    return df


if __name__ == "__main__":
    sample_df = generate_sample_data()
    print(sample_df.head())
