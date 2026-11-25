"""What the grid brain knows: its meter log, its weather forecasts, its calendar.

THE BIG RULE: the brain is a power company running a city it cannot see inside.
Everything it learns comes through this file, from data_for_brain/ (written on
the city's side by scripts/export_meter_log.py) and from config/brain.yaml.
It never imports the city's code and never reads config/city.yaml
(tests/grid_brain/test_boundary.py fails if any brain file does).

Brain side: imports nothing from the city.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[3]
BRAIN_CONFIG = ROOT / "config" / "brain.yaml"
MODELS = ROOT / "models"

METER_COLUMNS = ("total_demand_kw", "rooftop_solar_kw", "nuclear_needed_kw")
WEATHER = ("temp_c", "humidity_pct", "cloud_pct", "precip_mm", "wind_m_s", "solar_w_m2")
SEASONS = ("winter", "spring", "summer", "fall")
HOUR = pd.Timedelta(hours=1)


# ═══════════════════════════════════════════════════════════════════════════
# STEP 1 — THE BRAIN'S OWN RULES (config/brain.yaml)
# ═══════════════════════════════════════════════════════════════════════════

def load_brain_config(path=BRAIN_CONFIG) -> dict:
    """config/brain.yaml as a plain dict: the brain's rules and settings."""
    with open(path, encoding="utf-8") as file:
        return yaml.safe_load(file)


def data_file(config: dict, name: str) -> Path:
    """The path of one of the brain's data files, e.g. data_file(config, "meter_log")."""
    return ROOT / config["data"]["folder"] / config["data"][name]


def _missing(path: Path) -> FileNotFoundError:
    return FileNotFoundError(f"{path} is missing. Export the brain's data first (about 5 minutes):\n"
                             "    python scripts/export_meter_log.py")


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
