"""What the grid brain knows: its meter log, its weather forecasts, its calendar, its equipment.

THE BIG RULE: the brain is a power company running a city it cannot see inside.
Everything it learns comes through this file, from smart_grid_ai/data_for_the_ai/ (written on
the city's side by bridge/export_meter_log.py), from smart_grid_ai/settings/brain.yaml (its
rules) and from bridge/settings/grid.yaml (its own equipment's datasheets). It never
imports the city's code and never reads the city's config
(smart_grid_ai/tests/test_black_box_rule.py fails if any brain file does).

Brain side: imports nothing from the city.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from smart_grid_ai.folders import BRAIN_SETTINGS, GRID_DATASHEETS, ROOT

METER_COLUMNS = ("total_demand_kw", "rooftop_solar_kw", "nuclear_needed_kw")
WEATHER = ("temp_c", "humidity_pct", "cloud_pct", "precip_mm", "wind_m_s", "solar_w_m2")
SEASONS = ("winter", "spring", "summer", "fall")
HOUR = pd.Timedelta(hours=1)


# ═══════════════════════════════════════════════════════════════════════════
# STEP 1 — THE BRAIN'S OWN RULES (smart_grid_ai/settings/brain.yaml)
# ═══════════════════════════════════════════════════════════════════════════

def load_brain_config(path=BRAIN_SETTINGS) -> dict:
    """smart_grid_ai/settings/brain.yaml as a plain dict: the brain's rules and settings."""
    with open(path, encoding="utf-8") as file:
        return yaml.safe_load(file)


def load_grid_datasheets(path=GRID_DATASHEETS) -> dict:
    """bridge/settings/grid.yaml: the datasheets of the brain's OWN equipment (reactor,
    battery, flywheels, breakers, frequency bands). A power company knows its
    own equipment's limits; it reads them here, never from the simulated machines."""
    with open(path, encoding="utf-8") as file:
        return yaml.safe_load(file)


def data_file(config: dict, name: str) -> Path:
    """The path of one of the brain's data files, e.g. data_file(config, "meter_log")."""
    return ROOT / config["data"]["folder"] / config["data"][name]


def _missing(path: Path) -> FileNotFoundError:
    return FileNotFoundError(f"{path} is missing. Export the brain's data first (about 5 minutes):\n"
                             "    python bridge/export_meter_log.py")


# ═══════════════════════════════════════════════════════════════════════════
# STEP 2 — ITS DATA: the meter log and the weather forecasts
# ═══════════════════════════════════════════════════════════════════════════

def load_meter_log(config: dict | None = None, path=None) -> pd.DataFrame:
    """The hourly meter log, indexed by each hour's UTC start.

    Columns: the observed weather (temp_c, humidity_pct, cloud_pct, precip_mm,
    wind_m_s, solar_w_m2), total_demand_kw, rooftop_solar_kw, nuclear_needed_kw.
    Raises if an hour is missing or repeated: the brain counts on one row per hour.
    """
    config = config or load_brain_config()
    path = Path(path) if path is not None else data_file(config, "meter_log")
    if not path.exists():
        raise _missing(path)
    log = pd.read_csv(path)
    log.index = pd.DatetimeIndex(pd.to_datetime(log.pop("timestamp_utc"), utc=True), name="hour_utc")
    check_hourly(log.index)
    return log


def load_weather_forecast(config: dict | None = None, path=None) -> pd.DataFrame:
    """Every day-ahead forecast, one row per (issue time, lead hour), times as UTC.

    Columns: issue_time_utc, target_time_utc, lead_h and the forecast weather
    (the same names as the meter log's observed weather).
    """
    config = config or load_brain_config()
    path = Path(path) if path is not None else data_file(config, "weather_forecast")
    if not path.exists():
        raise _missing(path)
    table = pd.read_csv(path)
    for column in ("issue_time_utc", "target_time_utc"):
        table[column] = pd.to_datetime(table[column], utc=True)
    return table.drop(columns=["issue_local", "target_local"], errors="ignore")


def load_area_meters(config: dict | None = None, path=None) -> pd.DataFrame:
    """The hourly breaker meters, one column per area (homes_01 ... data_center), kW,
    indexed by UTC hour. FOR LOCATING FAULTS ONLY: the forecaster never reads them."""
    config = config or load_brain_config()
    path = Path(path) if path is not None else data_file(config, "area_meters")
    if not path.exists():
        raise _missing(path)
    table = pd.read_csv(path)
    table.index = pd.DatetimeIndex(pd.to_datetime(table.pop("timestamp_utc"), utc=True), name="hour_utc")
    table = table.drop(columns=["local_time"], errors="ignore")
    table.columns = [column.removesuffix("_kw") for column in table.columns]
    return table


def normal_levels(area_meters: pd.DataFrame, before_utc, zone: str, days: int = 28) -> dict:
    """Each area's NORMAL level for every local hour: the median of that hour over
    the `days` days before `before_utc` (never later). Returns area -> 24 values (kW).

    WHY the median: one storm or outage in the window doesn't move it.
    WHY per hour of the day: a house tile at 18:00 and at 13:00 (sun on its roofs)
    are different "normals".
    """
    before = pd.Timestamp(before_utc)
    window = area_meters[(area_meters.index < before) & (area_meters.index >= before - pd.Timedelta(days=days))]
    if window.empty:
        raise ValueError(f"no area meter history in the {days} days before {before}")
    hours = window.index.tz_convert(zone).hour
    medians = window.groupby(hours).median().reindex(range(24)).ffill().bfill()
    return {area: medians[area].to_numpy(dtype=float) for area in medians.columns}


def check_hourly(index: pd.DatetimeIndex) -> None:
    """Raise unless `index` is UTC hours, one hour apart, none missing or repeated."""
    if len(index) < 2:
        return
    # WHY subtract timestamps instead of comparing raw integers: pandas may store
    # times in nanoseconds or microseconds; a time difference means the same in both.
    steps = index[1:] - index[:-1]
    if not (steps == HOUR).all():
        raise ValueError("the meter log must have exactly one row per hour, none missing or repeated")


# ═══════════════════════════════════════════════════════════════════════════
# STEP 3 — THE CALENDAR: what every utility knows about a date
# ═══════════════════════════════════════════════════════════════════════════

@lru_cache(maxsize=1)
def us_holidays() -> pd.DatetimeIndex:
    """US federal holidays 2000-2040 (public knowledge, worked out once)."""
    from pandas.tseries.holiday import USFederalHolidayCalendar
    return USFederalHolidayCalendar().holidays(start="2000-01-01", end="2040-12-31")


def season_of_month(month) -> np.ndarray:
    """Meteorological season: Dec-Feb winter, Mar-May spring, Jun-Aug summer, Sep-Nov fall."""
    return np.array(SEASONS)[(np.asarray(month) % 12) // 3]


def as_utc(times) -> pd.DatetimeIndex:
    """Moments as a UTC DatetimeIndex. WHY: the brain keeps every time in UTC;
    a time without a zone (a plain numpy datetime64) is read as UTC."""
    index = pd.DatetimeIndex(times)
    return index.tz_localize("UTC") if index.tz is None else index.tz_convert("UTC")


def calendar(times_utc, zone: str) -> pd.DataFrame:
    """The calendar of each moment, in the utility's local time (one row per moment).

    hour, weekday (0 = Monday), is_weekend, is_holiday, season, day_of_year,
    plus sine/cosine pairs so 23:00 sits next to 00:00 and 31 Dec next to 1 Jan.
    WHY the circles: to a model, hour 23 and hour 0 look 23 apart as plain
    numbers, but they are one hour apart; on a circle they are neighbours.
    """
    local = as_utc(times_utc).tz_convert(zone)
    day = local.normalize().tz_localize(None)
    hour = local.hour.to_numpy()
    weekday = local.day_of_week.to_numpy()
    doy = local.day_of_year.to_numpy()
    return pd.DataFrame({
        "hour": hour,
        "weekday": weekday,
        "is_weekend": (weekday >= 5).astype(float),
        "is_holiday": day.isin(us_holidays()).astype(float),
        "season": season_of_month(local.month.to_numpy()),
        "day_of_year": doy,
        "hour_sin": np.sin(2 * np.pi * hour / 24), "hour_cos": np.cos(2 * np.pi * hour / 24),
        "weekday_sin": np.sin(2 * np.pi * weekday / 7), "weekday_cos": np.cos(2 * np.pi * weekday / 7),
        "doy_sin": np.sin(2 * np.pi * doy / 365.25), "doy_cos": np.cos(2 * np.pi * doy / 365.25),
    })


def local_date(times_utc, zone: str) -> np.ndarray:
    """Each moment's local date as 'YYYY-MM-DD' text (sorts like dates)."""
    return as_utc(times_utc).tz_convert(zone).strftime("%Y-%m-%d").to_numpy()
