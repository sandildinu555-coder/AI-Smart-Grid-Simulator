"""The weather service: day-ahead forecasts for Dream City (world side).

A real power company never knows tomorrow's weather: it buys a FORECAST. This
module plays the forecast provider. Every day at 00:00 Houston time it issues
a forecast for the next 24 hours:

    forecast = what really happened (the recorded hour) + a realistic forecast error

The grid brain only ever sees these forecasts (smart_grid_ai/data_for_the_ai/weather_forecast.csv,
written by bridge/export_meter_log.py), never the weather to come.

The error model (every size in dream_city/settings/city.yaml, weather_forecast:)
-------------------------------------------------------------------
Each forecast gives each weather value its own smooth random path over the 24
lead hours, an AR(1) process with hour-to-hour correlation rho (persistence):

    z(0) ~ N(0, 1)
    z(k) = rho * z(k-1) + sqrt(1 - rho^2) * e(k),      e(k) ~ N(0, 1)

z has a standard deviation of exactly 1 at every lead hour, and neighbouring
hours are wrong in the same direction. The error is

    error(lead) = sd(lead) * z(lead)

with sd growing in a straight line from sd(0) to sd(23): the further ahead,
the less the forecast knows.

- Temperature, humidity, wind: the error is added to the recorded value
  (humidity kept inside 0..100 %, wind never below 0).
- Cloud and sunlight share ONE "sky" path, with opposite signs, so a forecast
  that expects more cloud also expects less sun:
      cloud_fc = clip(cloud + sd_cloud * z_sky, 0, 100)
      sun_fc   = clip(sun - sd_k * z_sky * clear_sky, 0, max(clear_sky, sun))
  sd_k is an error in the clear-sky index (sunlight / clear-sky sunlight). At
  night clear_sky is 0, so the forecast sunlight is 0 too.
- Rain: multiplied by a random factor exp(s z - s^2 / 2), whose mean is 1, so
  the forecast has no built-in bias. A dry hour stays dry (no false alarms):
  an ASSUMPTION that keeps it simple.

Why cloud gets a bigger error than temperature: temperature follows the sun
and the season, which a weather model gets right; clouds form and vanish on
scales smaller than its grid. Relative to how much each one varies, the cloud
error is several times the temperature error (dream_city/tests/
test_weather_forecast_service.py checks this).

Why a fixed seed per day: each forecast's random numbers come from
(seed, issue date), so the same day always gets the same forecast, whichever
days you generate, on any computer.

World side: never imports Pygame. The grid brain never imports this file.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from dream_city.folders import CITY_SETTINGS
from dream_city.town_map.city_layout import read_city_config

WEATHER = ("temp_c", "humidity_pct", "cloud_pct", "precip_mm", "wind_m_s", "solar_w_m2")
HOUR = pd.Timedelta(hours=1)


# ═══════════════════════════════════════════════════════════════════════════
# STEP 1 — THE SETTINGS: how wrong the forecast is (dream_city/settings/city.yaml)
# ═══════════════════════════════════════════════════════════════════════════

@dataclass(frozen=True)
class ForecastSettings:
    """How the weather service forecasts (dream_city/settings/city.yaml, weather_forecast:).

    issue_hour_local  the local hour a forecast is issued (0 = midnight)
    hours_ahead       how many hours each forecast covers (24)
    seed              same seed = the same forecast for every day, every run
    persistence       hour-to-hour correlation of the error path (rho)
    error_sd          weather name -> (sd at lead 0, sd at the last lead hour)
    """
    issue_hour_local: int
    hours_ahead: int
    seed: int
    persistence: float
    error_sd: dict

    def __post_init__(self):
        if not 0.0 <= self.persistence < 1.0:
            raise ValueError(f"persistence must be in [0, 1), got {self.persistence}")
        if self.hours_ahead < 1:
            raise ValueError(f"hours_ahead must be at least 1, got {self.hours_ahead}")
        needed = {"temp_c", "humidity_pct", "wind_m_s", "cloud_pct", "clear_sky_index", "precip_log"}
        missing = needed - set(self.error_sd)
        if missing:
            raise ValueError(f"error_sd is missing {sorted(missing)}")
        for name, (first, last) in self.error_sd.items():
            if first < 0 or last < 0:
                raise ValueError(f"error sizes must be >= 0, got {name}: {first}, {last}")

    @classmethod
    def from_config(cls, path=CITY_SETTINGS) -> "ForecastSettings":
        spec = read_city_config(path)["weather_forecast"]
        return cls(issue_hour_local=int(spec["issue_hour_local"]), hours_ahead=int(spec["hours_ahead"]),
                   seed=int(spec["seed"]), persistence=float(spec["persistence"]),
                   error_sd={name: (float(a), float(b)) for name, (a, b) in spec["error_sd"].items()})


# ═══════════════════════════════════════════════════════════════════════════
# STEP 2 — THE ERROR SHAPE: a size that grows with lead, a smooth random path
# ═══════════════════════════════════════════════════════════════════════════

def error_size(first: float, last: float, hours: int) -> np.ndarray:
    """The error's standard deviation at each lead hour 0 .. hours-1: a straight
    line from `first` (lead 0) to `last` (the last lead hour)."""
    if hours == 1:
        return np.array([float(first)])
    return np.linspace(float(first), float(last), hours)


def smooth_noise(rng: np.random.Generator, hours: int, rho: float) -> np.ndarray:
    """One AR(1) path z(0..hours-1) with standard deviation 1 at every lead hour.

        z(0) = e(0);   z(k) = rho * z(k-1) + sqrt(1 - rho^2) * e(k)

    WHY the sqrt(1 - rho^2): it keeps the variance at 1 at every step
    (rho^2 * 1 + (1 - rho^2) * 1 = 1), so the size of the error is set only
    by error_size(), and rho only decides how smooth it is.
    """
    e = rng.standard_normal(hours)
    z = np.empty(hours)
    z[0] = e[0]
    keep = np.sqrt(1.0 - rho * rho)
    for k in range(1, hours):
        z[k] = rho * z[k - 1] + keep * e[k]
    return z


# ═══════════════════════════════════════════════════════════════════════════
# STEP 3 — WHEN: one forecast a day, at the local issue hour
# ═══════════════════════════════════════════════════════════════════════════

def issue_times(first_day, last_day, zone: str, issue_hour: int = 0) -> pd.DatetimeIndex:
    """Every day's issue moment from `first_day` to `last_day` (local dates, both
    included) at the local `issue_hour`, as UTC.

    WHY local: the utility's day starts at Houston midnight. Daylight saving
    changes that moment's UTC time (06:00 UTC in winter, 05:00 UTC in summer).
    """
    days = pd.date_range(pd.Timestamp(first_day), pd.Timestamp(last_day), freq="D")
    local = (days + pd.Timedelta(hours=issue_hour)).tz_localize(zone)
    return pd.DatetimeIndex(local.tz_convert("UTC"), name="issue_time_utc")


# ═══════════════════════════════════════════════════════════════════════════
# STEP 4 — ONE FORECAST: the recorded hours + the errors
# ═══════════════════════════════════════════════════════════════════════════

def forecast_block(observed: dict, clear: np.ndarray, settings: ForecastSettings,
                   rng: np.random.Generator) -> dict:
    """One forecast: the recorded weather of the next hours + realistic errors.

    observed  weather name -> the recorded values for the hours ahead (arrays)
    clear     clear-sky sunlight for the same hours (W/m2)
    Returns weather name -> forecast values (arrays of the same length).
    """
    hours = len(clear)
    rho = settings.persistence
    sd = {name: error_size(*settings.error_sd[name], hours) for name in settings.error_sd}
    # One independent smooth path per weather value, except cloud and sunlight,
    # which share the "sky" path. WHY the fixed order: the same seed must give
    # the same numbers to the same weather value on every run.
    z_temp, z_humid, z_wind, z_sky, z_rain = (smooth_noise(rng, hours, rho) for _ in range(5))

    out = {
        "temp_c": observed["temp_c"] + sd["temp_c"] * z_temp,
        "humidity_pct": np.clip(observed["humidity_pct"] + sd["humidity_pct"] * z_humid, 0.0, 100.0),
        "wind_m_s": np.maximum(observed["wind_m_s"] + sd["wind_m_s"] * z_wind, 0.0),
        "cloud_pct": np.clip(observed["cloud_pct"] + sd["cloud_pct"] * z_sky, 0.0, 100.0),
    }
    # More forecast cloud (z_sky > 0) means less forecast sun: the minus sign.
    # WHY max(clear, sun) as the ceiling: NASA's sunlight is sometimes a little
    # above the clear-sky model; the forecast may go as high as what happened.
    sun = observed["solar_w_m2"]
    out["solar_w_m2"] = np.clip(sun - sd["clear_sky_index"] * z_sky * clear, 0.0, np.maximum(clear, sun))
    s = sd["precip_log"]
    out["precip_mm"] = observed["precip_mm"] * np.exp(s * z_rain - 0.5 * s * s)   # mean factor = 1
    return out


# ═══════════════════════════════════════════════════════════════════════════
# STEP 5 — EVERY DAY: one forecast per issue time, as one table
# ═══════════════════════════════════════════════════════════════════════════

def day_ahead_forecasts(observed: pd.DataFrame, clear_w_m2, settings: ForecastSettings,
                        zone: str = "America/Chicago", first_day=None, last_day=None) -> pd.DataFrame:
    """Every day's forecast, one row per (issue time, lead hour).

    observed     the recorded weather, indexed by each hour's UTC start, with the
                 columns in WEATHER
    clear_w_m2   clear-sky sunlight for the same hours (array or Series, W/m2)
    first_day, last_day   local issue dates (default: every whole day the table covers)

    Columns: issue_time_utc, issue_local, target_time_utc, target_local, lead_h,
    then the forecast weather. lead_h = hours from the issue time to the START
    of the target hour (0 .. hours_ahead-1). An issue whose hours run past the
    end of the table is skipped (it would need weather we don't have).
    """
    missing = [c for c in WEATHER if c not in observed.columns]
    if missing:
        raise ValueError(f"observed weather is missing {missing}")
    index = pd.DatetimeIndex(observed.index)
    if index.tz is None:
        raise ValueError("observed must be indexed by timezone-aware (UTC) hours")
    clear = np.asarray(clear_w_m2, dtype=float)
    if clear.shape != (len(index),):
        raise ValueError(f"{clear.size} clear-sky values for {len(index)} hours")

    local_days = index.tz_convert(zone)
    first_day = first_day or local_days[0].date()
    last_day = last_day or local_days[-1].date()
    issues = issue_times(first_day, last_day, zone, settings.issue_hour_local)

    position = pd.Series(np.arange(len(index)), index=index)
    values = {name: observed[name].to_numpy(dtype=float) for name in WEATHER}
    hours = settings.hours_ahead
    blocks = []
    for issue in issues:
        start = position.get(issue)
        if start is None or start + hours > len(index):
            continue                                       # not enough recorded hours after it
        if index[start + hours - 1] - issue != (hours - 1) * HOUR:
            raise ValueError(f"the hours after {issue} are not one hour apart")
        rows = slice(start, start + hours)
        # WHY seed with the issue date: each day's forecast is reproducible on its own.
        rng = np.random.default_rng([settings.seed, issue.tz_convert(zone).date().toordinal()])
        fc = forecast_block({name: v[rows] for name, v in values.items()}, clear[rows], settings, rng)
        targets = index[rows]
        block = pd.DataFrame({
            "issue_time_utc": issue,
            "issue_local": issue.tz_convert(zone),
            "target_time_utc": targets,
            "target_local": targets.tz_convert(zone),
            "lead_h": np.arange(hours),
        })
        for name in WEATHER:
            block[name] = fc[name]
        blocks.append(block)
    if not blocks:
        raise ValueError("no whole forecast fits inside the observed hours")
    table = pd.concat(blocks, ignore_index=True)
    return table.round({"temp_c": 2, "humidity_pct": 2, "cloud_pct": 2, "precip_mm": 3,
                        "wind_m_s": 2, "solar_w_m2": 2})
