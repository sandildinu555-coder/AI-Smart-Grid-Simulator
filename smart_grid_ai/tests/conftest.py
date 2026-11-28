"""Made-up brain data for the grid brain's tests: a small meter log and its forecasts.

Brain-side tests use only the brain's own kind of data (a meter log and
day-ahead forecasts), never the city's code.
"""

import numpy as np
import pandas as pd
import pytest

ZONE = "America/Chicago"
WEATHER = ("temp_c", "humidity_pct", "cloud_pct", "precip_mm", "wind_m_s", "solar_w_m2")


def _fake_brain_data(first="2023-11-06", days=40, step_day=None, step_kw=5_000.0, seed=0):
    """(meter log, weather forecast) for `days` whole Houston days from `first`.

    Demand has a daily and weekly rhythm, rises with heat, and jumps by
    `step_kw` from local day `step_day` on (like the data center's New Year
    step). Rooftop solar follows the sun. The forecast is the observed weather
    plus a little noise, issued at every local midnight that has 24 hours after it.
    WHY start on 6 Nov 2023: no daylight-saving change for the next 120 days,
    so every 24-hour block starts at a local midnight.
    """
    rng = np.random.default_rng(seed)
    hours = pd.date_range(pd.Timestamp(first, tz=ZONE).tz_convert("UTC"), periods=24 * days, freq="h",
                          name="hour_utc")
    local = hours.tz_convert(ZONE)
    hour = local.hour.to_numpy()
    day = np.arange(len(hours)) // 24
    temp = 18 + 7 * np.sin(2 * np.pi * (hour - 9) / 24) + 3 * np.sin(2 * np.pi * day / 9) + rng.normal(0, 0.5, len(hours))
    sun = np.where((hour >= 7) & (hour <= 17), 800 * np.sin(np.pi * (hour - 6) / 12), 0.0)
    cloud = np.clip(50 + 30 * np.sin(day / 3.0) + rng.normal(0, 10, len(hours)), 0, 100)
    sun = sun * (1 - 0.6 * cloud / 100)
    weekend = local.day_of_week.to_numpy() >= 5
    demand = (15_000 + 1_500 * np.cos(2 * np.pi * (hour - 18) / 24) - 800 * weekend
              + 300 * np.maximum(temp - 24, 0) + 200 * np.maximum(18 - temp, 0) + rng.normal(0, 100, len(hours)))
    if step_day is not None:
        demand = demand + np.where(day >= step_day, step_kw, 0.0)
    solar = 9.0 * sun
    log = pd.DataFrame({
        "temp_c": temp, "humidity_pct": np.clip(70 - (temp - 18), 0, 100), "cloud_pct": cloud,
        "precip_mm": np.where(rng.random(len(hours)) < 0.05, 0.5, 0.0), "wind_m_s": 3 + rng.random(len(hours)),
        "solar_w_m2": sun, "total_demand_kw": demand, "rooftop_solar_kw": solar,
    }, index=hours)
    log["nuclear_needed_kw"] = log["total_demand_kw"] - log["rooftop_solar_kw"]

    rows = []
    for d in range(days):
        issue = hours[24 * d]
        for lead in range(24):
            target = hours[24 * d + lead]
            row = {"issue_time_utc": issue, "target_time_utc": target, "lead_h": lead}
            for name in WEATHER:
                row[name] = log.at[target, name]
            row["temp_c"] += rng.normal(0, 0.5)
            rows.append(row)
    return log, pd.DataFrame(rows)


@pytest.fixture(scope="session")
def fake_brain_data():
    """A factory: fake_brain_data(first, days, step_day, step_kw, seed) -> (meter log, forecast)."""
    return _fake_brain_data
