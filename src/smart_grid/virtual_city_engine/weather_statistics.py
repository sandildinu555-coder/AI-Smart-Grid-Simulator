"""Judging generated weather (step 5): what a year of weather must share with a real one.

A weather generator is not a forecaster. Its 8 July 2024 is a different day
from the real 8 July 2024 (the real one had Hurricane Beryl), so an
hour-by-hour error against 2024 means nothing: the best "score" would go to a
generator that repeats the average weather every day, which is no weather at
all. The question is whether a generated year has the same CLIMATE:

    monthly means and extremes  is a generated July as hot as a real July,
                                and are its hottest and coldest hours as extreme?
    the daily cycle             the shape of a summer and a winter day
    rainy days                  days per month with at least 1 mm of rain
    solar totals                kWh per m2 per month and per year: what the
                                rooftops can harvest
    heat waves                  how many runs of very hot days, and how long

One real year is only one draw of the weather, so we generate MANY years and
ask whether the real year sits inside their spread (the 5-95 % band), the way
a forecaster's ensemble is checked. The real 2022 and 2023 show how much two
real years differ from each other.

Engine side: never imports Pygame.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from smart_grid.virtual_city_engine.weather_generator import (
    STANDARD_OFFSET,
    TZ,
    WET_MM,
    check_training_only,
    local_dates,
)

WET_DAY_MM = 1.0        # the usual convention (WMO): a wet day has at least 1 mm of rain
HEAT_WAVE_DAYS = 3      # a heat wave: at least 3 days in a row at or above the heat threshold
SEASONS = np.array(["winter", "spring", "summer", "fall"])


def daily_summary(table: pd.DataFrame) -> pd.DataFrame:
    """One row per Houston calendar day: hottest, coldest and mean temperature,
    rain (mm) and sunlight (kWh/m2)."""
    day = pd.DatetimeIndex(local_dates(table.index), name="date")
    grouped = table.groupby(day)
    return pd.DataFrame({
        "t_max": grouped["temp_c"].max(),
        "t_min": grouped["temp_c"].min(),
        "t_mean": grouped["temp_c"].mean(),
        "rain_mm": grouped["precip_mm"].sum(),
        "solar_kwh_m2": grouped["solar_w_m2"].sum() / 1000.0,
    })


def heat_threshold(train: pd.DataFrame, percentile: float = 90.0) -> float:
    """The heat-wave threshold: the 90th percentile of the TRAINING years' daily
    maximum temperature, fixed before any year is judged."""
    check_training_only(train)
    return float(np.percentile(daily_summary(train)["t_max"], percentile))


def runs(flags) -> list[int]:
    """Lengths of the runs of consecutive True values: [T, T, F, T] -> [2, 1]."""
    lengths, current = [], 0
    for flag in flags:
        if flag:
            current += 1
        elif current:
            lengths.append(current)
            current = 0
    if current:
        lengths.append(current)
    return lengths


def climate_statistics(table: pd.DataFrame, heat_threshold_c: float) -> dict:
    """Everything we judge a year of weather by (pass exactly one calendar year).

    Returns {"monthly": DataFrame (12 months), "daily_cycle": DataFrame (24 hours),
             "annual": dict of single numbers}.
    """
    local = table.index.tz_convert(TZ)
    month = np.asarray(local.month)
    hour = np.asarray(local.hour)
    temp, rain = table["temp_c"], table["precip_mm"]
    days = daily_summary(table)
    day_month = np.asarray(days.index.month)

    monthly = pd.DataFrame({
        "temp_mean_c": temp.groupby(month).mean(),
        "temp_max_c": temp.groupby(month).max(),
        "temp_min_c": temp.groupby(month).min(),
        "rain_mm": rain.groupby(month).sum(),
        "wet_days": (days["rain_mm"] >= WET_DAY_MM).groupby(day_month).sum().astype(float),
        "solar_kwh_m2": table["solar_w_m2"].groupby(month).sum() / 1000.0,
        "humidity_mean_pct": table["humidity_pct"].groupby(month).mean(),
        "cloud_mean_pct": table["cloud_pct"].groupby(month).mean(),
        "wind_mean_m_s": table["wind_m_s"].groupby(month).mean(),
    })
    monthly.index.name = "month"

    season = SEASONS[(month % 12) // 3]
    cycle = {}
    for name in ("summer", "winter"):
        rows = season == name
        for column, label in (("temp_c", "temp"), ("solar_w_m2", "solar"), ("humidity_pct", "humidity")):
            cycle[f"{label}_{name}"] = table[column][rows].groupby(hour[rows]).mean()
    daily_cycle = pd.DataFrame(cycle)
    daily_cycle.index.name = "local_hour"

    waves = [n for n in runs(days["t_max"] >= heat_threshold_c) if n >= HEAT_WAVE_DAYS]
    dry_spells = runs(days["rain_mm"] < WET_DAY_MM)
    standard_hour = np.asarray((table.index.tz_convert(None) + STANDARD_OFFSET).hour)
    step = temp.diff().abs().to_numpy()
    annual = {
        "temp_mean_c": float(temp.mean()),
        "hottest_hour_c": float(temp.max()),
        "coldest_hour_c": float(temp.min()),
        "daily_range_c": float((days["t_max"] - days["t_min"]).mean()),
        "freezing_hours": float((temp < 0).sum()),
        "rain_mm": float(rain.sum()),
        "rainy_hours_pct": float(100.0 * (rain >= WET_MM).mean()),
        "wet_days": float((days["rain_mm"] >= WET_DAY_MM).sum()),
        "longest_dry_spell_days": float(max(dry_spells, default=0)),
        "solar_kwh_m2": float(table["solar_w_m2"].sum() / 1000.0),
        "heat_wave_days": float(sum(waves)),
        "heat_waves": float(len(waves)),
        "longest_heat_wave_days": float(max(waves, default=0)),
        "humidity_mean_pct": float(table["humidity_pct"].mean()),
        "cloud_mean_pct": float(table["cloud_pct"].mean()),
        "wind_mean_m_s": float(table["wind_m_s"].mean()),
        # Mean temperature change from 23:00 to 00:00 standard time: where analog
        # days are stitched together (a seam shows up as a bigger jump than real).
        "midnight_step_c": float(np.nanmean(step[standard_hour == 0])),
    }
    return {"monthly": monthly, "daily_cycle": daily_cycle, "annual": annual}


def band(values, low: float = 5.0, high: float = 95.0) -> dict:
    """The spread of one statistic over generated years: 5th percentile, median, 95th."""
    values = np.asarray(values, dtype=float)
    return {"p5": float(np.percentile(values, low)), "median": float(np.median(values)),
            "p95": float(np.percentile(values, high))}


def annual_comparison(real: dict, generated: list[dict]) -> pd.DataFrame:
    """For every annual statistic: the real value, the generated band, and whether
    the real value lies inside the band."""
    rows = {}
    for name, value in real["annual"].items():
        spread = band([g["annual"][name] for g in generated])
        rows[name] = {"real": value, **spread, "inside": spread["p5"] <= value <= spread["p95"]}
    return pd.DataFrame(rows).T


def monthly_bands(generated: list[dict], column: str) -> pd.DataFrame:
    """p5 / median / p95 of one monthly statistic, month by month, over generated years."""
    values = np.stack([g["monthly"][column].reindex(range(1, 13)).to_numpy() for g in generated])
    return pd.DataFrame({"p5": np.nanpercentile(values, 5, axis=0), "median": np.nanmedian(values, axis=0),
                         "p95": np.nanpercentile(values, 95, axis=0)}, index=pd.RangeIndex(1, 13, name="month"))


def monthly_coverage(real: dict, generated: list[dict]) -> dict:
    """Share of the 12 months in which the real value lies inside the generated band, per statistic."""
    coverage = {}
    for column in real["monthly"].columns:
        spread = monthly_bands(generated, column)
        actual = real["monthly"][column].reindex(range(1, 13))
        inside = (actual >= spread["p5"]) & (actual <= spread["p95"])
        coverage[column] = float(inside.mean())
    return coverage
