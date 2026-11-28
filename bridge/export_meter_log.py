"""Export the grid brain's data: only what a real power company would have (world side).

    python bridge/export_meter_log.py            (about 5 minutes)

Runs the Virtual City Engine in REPLAY over every recorded hour (Houston
2022-2024) and writes three CSV files to smart_grid_ai/data_for_the_ai/ (git-ignored; rerun
this script to rebuild them):

  meter_log_hourly.csv     the utility's main meters, one row per hour:
                           timestamp_utc, local_time, the observed weather
                           (temp_c, humidity_pct, cloud_pct, precip_mm, wind_m_s,
                           solar_w_m2), total_demand_kw (houses + businesses +
                           data center), rooftop_solar_kw, and
                           nuclear_needed_kw = total_demand_kw - rooftop_solar_kw.
                           ONLY the town's total demand: no per-sector columns.
  area_meters_hourly.csv   one live breaker meter per area (20 house tiles,
                           hospital, police, school, town hall, mall, data
                           center): the NET power through that breaker, kW.
                           For a house tile that is its demand minus its own
                           rooftop solar, so it goes negative when the tile
                           exports at noon. Used ONLY by the controller to
                           locate anomalies, NEVER by the forecaster.
  weather_forecast.csv     a day-ahead forecast issued every day at 00:00
                           Houston time for the next 24 hours (the weather
                           service, dream_city/weather/weather_forecast_service.py).

THE BIG RULE: the grid brain sees only these files, never the city's insides.
This script is the only door between them, and it is on the city's side.

Every area meter adds up to the grid's job: the sum over all 26 areas equals
nuclear_needed_kw every hour (the script checks it).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from bridge.folders import DATA_FOR_THE_AI, ROOT

OUT_DIR = DATA_FOR_THE_AI                    # every path: bridge/folders.py
METER_LOG = "meter_log_hourly.csv"
AREA_METERS = "area_meters_hourly.csv"
WEATHER_FORECAST = "weather_forecast.csv"

OBSERVED_WEATHER = ["temp_c", "humidity_pct", "cloud_pct", "precip_mm", "wind_m_s", "solar_w_m2"]
FACILITIES = ["hospital", "police", "school", "town_hall", "mall"]
TOLERANCE_KW = 0.1      # rounding slack for the add-up checks (26 meters x 2-decimal rounding)


# ═══════════════════════════════════════════════════════════════════════════
# STEP 1 — READ ONE HOUR OF THE CITY: what the meters would show
# ═══════════════════════════════════════════════════════════════════════════

def meters_for_hour(state) -> tuple[dict, dict]:
    """One hour of the city (an engine CityState) as meter readings, in kW.

    Returns (main, areas):
      main   total_demand_kw (houses + businesses + data center) and rooftop_solar_kw
      areas  area id -> net power through its breaker (+ draws from the grid,
             - pushes into it). A house tile's net is its demand minus its own
             rooftop solar.
    WHY net for the areas: a breaker meter measures what flows through the
    breaker. Opening it at noon also switches off that tile's panels
    (anti-islanding), so the net number is exactly what opening it changes.
    """
    main = {"total_demand_kw": float(state.total_demand_kw), "rooftop_solar_kw": float(state.rooftop_solar_kw)}
    areas = {tile: float(kw) for tile, kw in state.tiles["net_kw"].items()}
    for name in FACILITIES:
        areas[name] = float(state.facilities_kw[name])
    areas["data_center"] = float(state.data_center_kw)
    return main, areas


def read_city(engine, hours, progress=print) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run the engine over `hours` (UTC hour starts): (main meters, area meters),
    one row per hour. The engine must be in replay mode (recorded hours)."""
    if engine.mode != "replay":
        raise ValueError("export the meter log from REPLAY (the recorded hours), not generated weather")
    main_rows, area_rows = [], []
    started = time.perf_counter()
    report_every = max(1, len(hours) // 12)
    for i, hour in enumerate(hours):
        main, areas = meters_for_hour(engine.state_at(hour))
        main_rows.append(main)
        area_rows.append(areas)
        if (i + 1) % report_every == 0:
            done = (i + 1) / len(hours)
            elapsed = time.perf_counter() - started
            progress(f"  {done:5.0%}  {hour.tz_convert('America/Chicago'):%Y-%m-%d}  "
                     f"({elapsed:.0f} s, about {elapsed / done - elapsed:.0f} s to go)")
    index = pd.DatetimeIndex(hours, name="hour_utc")
    return pd.DataFrame(main_rows, index=index), pd.DataFrame(area_rows, index=index)


# ═══════════════════════════════════════════════════════════════════════════
# STEP 2 — THE THREE FILES
# ═══════════════════════════════════════════════════════════════════════════

def meter_log(table: pd.DataFrame, main: pd.DataFrame) -> pd.DataFrame:
    """meter_log_hourly.csv: time, observed weather, total demand, rooftop solar
    and nuclear_needed_kw = total_demand_kw - rooftop_solar_kw (what the reactor
    and storage must supply). `table` is the dataset (time + weather columns)."""
    log = table[["timestamp_utc", "local_time"] + OBSERVED_WEATHER].copy()
    log["total_demand_kw"] = main["total_demand_kw"].to_numpy()
    log["rooftop_solar_kw"] = main["rooftop_solar_kw"].to_numpy()
    log["nuclear_needed_kw"] = log["total_demand_kw"] - log["rooftop_solar_kw"]
    return log.round({"total_demand_kw": 2, "rooftop_solar_kw": 2, "nuclear_needed_kw": 2})


def area_meters(table: pd.DataFrame, areas: pd.DataFrame) -> pd.DataFrame:
    """area_meters_hourly.csv: time, then one <area>_kw column per breaker, in a
    reading order: house tiles by number, then the facilities, then the data center."""
    meters = table[["timestamp_utc", "local_time"]].copy()
    tiles = sorted(c for c in areas.columns if c not in FACILITIES and c != "data_center")
    for area in tiles + FACILITIES + ["data_center"]:
        meters[f"{area}_kw"] = areas[area].to_numpy()
    return meters.round(2)


def forecast_file(forecasts: pd.DataFrame) -> pd.DataFrame:
    """weather_forecast.csv: the weather service's table, times written as text
    (UTC with +00:00, local with its -06:00 / -05:00 offset, like the dataset)."""
    out = forecasts.copy()
    for column in ("issue_time_utc", "issue_local", "target_time_utc", "target_local"):
        out[column] = out[column].astype(str)
    return out


# ═══════════════════════════════════════════════════════════════════════════
# STEP 3 — CHECKS: stop loudly if anything doesn't add up
# ═══════════════════════════════════════════════════════════════════════════

def check(table: pd.DataFrame, log: pd.DataFrame, meters: pd.DataFrame, forecasts: pd.DataFrame,
          hours_ahead: int) -> list[str]:
    """Every check the export must pass; returns a list of problems (empty = all good)."""
    problems = []
    if not (len(log) == len(meters) == len(table)):
        problems.append(f"row counts differ: dataset {len(table)}, log {len(log)}, meters {len(meters)}")
    if log.isna().any().any() or meters.isna().any().any() or forecasts.isna().any().any():
        problems.append("blank values in the output")
    gap = (log["total_demand_kw"].to_numpy() - table["total_kw"].to_numpy())
    if np.abs(gap).max() > TOLERANCE_KW:
        problems.append(f"total demand differs from the dataset's total_kw by up to {np.abs(gap).max():.3f} kW")
    area_sum = meters.filter(like="_kw").sum(axis=1).to_numpy()
    gap = area_sum - log["nuclear_needed_kw"].to_numpy()
    if np.abs(gap).max() > TOLERANCE_KW:
        problems.append(f"area meters don't add up to nuclear_needed_kw (off by up to {np.abs(gap).max():.3f} kW)")
    per_issue = forecasts.groupby("issue_time_utc").size()
    if not (per_issue == hours_ahead).all():
        problems.append(f"some forecasts don't have {hours_ahead} hours")
    if (forecasts["solar_w_m2"] < 0).any() or (forecasts["precip_mm"] < 0).any():
        problems.append("negative sunlight or rain in the forecast")
    if not forecasts["cloud_pct"].between(0, 100).all() or not forecasts["humidity_pct"].between(0, 100).all():
        problems.append("cloud or humidity outside 0..100 % in the forecast")
    return problems


def yearly_summary(log: pd.DataFrame) -> pd.DataFrame:
    """min / mean / max of nuclear_needed_kw per Houston calendar year."""
    years = log["local_time"].str[:4]
    return log.groupby(years)["nuclear_needed_kw"].agg(["min", "mean", "max"]).round(0)


# ═══════════════════════════════════════════════════════════════════════════
# STEP 4 — RUN IT
# ═══════════════════════════════════════════════════════════════════════════

def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Write smart_grid_ai/data_for_the_ai/: the grid brain's only data.")
    parser.add_argument("--out", type=Path, default=OUT_DIR, help="output folder (default: smart_grid_ai/data_for_the_ai/)")
    args = parser.parse_args(argv)

    from dream_city.city_engine import VirtualCityEngine
    from dream_city.weather.weather_forecast_service import ForecastSettings, day_ahead_forecasts

    print("Loading the Virtual City Engine (REPLAY: the recorded Houston hours)...")
    engine = VirtualCityEngine(mode="replay")
    table = engine.table
    print(f"Reading the city's meters, {len(table):,} hours:")
    main_meters, areas = read_city(engine, table.index)

    print("Issuing the day-ahead weather forecasts...")
    settings = ForecastSettings.from_config()
    forecasts = day_ahead_forecasts(table[OBSERVED_WEATHER], engine.replay.clear_w_m2, settings,
                                    zone=engine.site.timezone)

    log = meter_log(table, main_meters)
    meters = area_meters(table, areas)
    problems = check(table, log, meters, forecasts, settings.hours_ahead)
    if problems:
        for problem in problems:
            print("FAILED:", problem)
        return 1

    args.out.mkdir(parents=True, exist_ok=True)
    log.to_csv(args.out / METER_LOG, index=False)
    meters.to_csv(args.out / AREA_METERS, index=False)
    forecast_file(forecasts).to_csv(args.out / WEATHER_FORECAST, index=False)

    first, last = log["local_time"].iloc[0], log["local_time"].iloc[-1]
    print()
    print(f"Wrote {args.out.relative_to(ROOT) if args.out.is_relative_to(ROOT) else args.out}/")
    print(f"  {METER_LOG:<24} {len(log):>7,} rows x {log.shape[1]} columns")
    print(f"  {AREA_METERS:<24} {len(meters):>7,} rows x {meters.shape[1]} columns ({areas.shape[1]} areas)")
    print(f"  {WEATHER_FORECAST:<24} {len(forecasts):>7,} rows "
          f"({forecasts['issue_time_utc'].nunique():,} forecasts x {settings.hours_ahead} h)")
    print(f"  Houston time: {first} to {last}")
    print()
    print("nuclear_needed_kw = total_demand_kw - rooftop_solar_kw, per Houston year (kW):")
    print(yearly_summary(log).to_string())
    print("\nAll checks passed: area meters add up to nuclear_needed_kw every hour.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
