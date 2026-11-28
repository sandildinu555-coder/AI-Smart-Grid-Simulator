"""Shared test helpers for the Virtual City Engine tests."""

import numpy as np
import pandas as pd
import pytest

from dream_city.time_and_sky.town_location import load_site
from dream_city.city_engine import clear_sky_hourly, clear_sky_index


def _made_up_weather(first="2022-01-01", days=60, seed=0):
    """Plausible-looking hourly weather from a Houston midnight: a daily
    temperature wave, drifting clouds, some showers. Sunlight = k x clear sky."""
    rng = np.random.default_rng(seed)
    hours = pd.date_range(pd.Timestamp(first, tz="America/Chicago").tz_convert("UTC"), periods=24 * days,
                          freq="h", name="hour_utc")
    local = hours.tz_convert("America/Chicago")
    clear = clear_sky_hourly(load_site(), hours)
    temp = 15 + 6 * np.sin(2 * np.pi * (local.hour - 9) / 24) + rng.normal(0, 2, len(hours)).cumsum() * 0.05
    cloud = np.clip(50 + 40 * np.sin(np.arange(len(hours)) / 17.0) + rng.normal(0, 8, len(hours)), 0, 100)
    sunlight = clear * np.clip(1 - 0.75 * (cloud / 100) ** 3.4, 0, 1)
    table = pd.DataFrame({
        "temp_c": temp,
        "humidity_pct": np.clip(75 - 2 * (temp - 15) + rng.normal(0, 5, len(hours)), 5, 100),
        "precip_mm": np.where(rng.random(len(hours)) < 0.08, rng.exponential(0.8, len(hours)), 0.0).round(2),
        "cloud_pct": cloud,
        "solar_w_m2": sunlight,
        "wind_m_s": rng.gamma(3.0, 1.0, len(hours)),
    }, index=hours)
    table["clear_w_m2"] = clear
    table["k"] = clear_sky_index(table["solar_w_m2"].to_numpy(), clear)
    return table


@pytest.fixture(scope="session")
def made_up_weather():
    """A factory: made_up_weather(first="2022-01-01", days=60, seed=0) -> hourly weather table."""
    return _made_up_weather
