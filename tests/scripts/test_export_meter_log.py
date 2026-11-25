"""scripts/export_meter_log.py: the grid brain's only data, built on the city's side."""

import numpy as np
import pandas as pd
import pytest

from scripts.export_meter_log import (
    AREA_METERS, METER_LOG, OUT_DIR, WEATHER_FORECAST, area_meters, check, meter_log, meters_for_hour, read_city,
    yearly_summary,
)
from smart_grid.virtual_city_engine.engine import CityState

LOG_COLUMNS = ["timestamp_utc", "local_time", "temp_c", "humidity_pct", "cloud_pct", "precip_mm", "wind_m_s",
               "solar_w_m2", "total_demand_kw", "rooftop_solar_kw", "nuclear_needed_kw"]


def a_state(hour, solar=(0.0, 0.0)):
    """One made-up hour: two house tiles, five facilities, a data center."""
    tiles = pd.DataFrame({"homes": [100.0, 100.0], "demand_kw": [200.0, 300.0], "solar_kw": list(solar)},
                         index=pd.Index(["homes_01", "homes_02"], name="tile"))
    tiles["net_kw"] = tiles["demand_kw"] - tiles["solar_kw"]
    facilities = {"hospital": 330.0, "police": 15.0, "school": 60.0, "town_hall": 30.0, "mall": 280.0}
    return CityState(hour_utc=hour, local=None, mode="replay", weather={}, overridden=(), tiles=tiles, solar=None,
                     facilities_kw=facilities, data_center_kw=20_000.0, nuclear_kw=0.0, demand_source="test")


def a_table(hours):
    """The dataset's columns that the export copies, for `hours`."""
    local = hours.tz_convert("America/Chicago")
    table = pd.DataFrame({"timestamp_utc": hours.astype(str), "local_time": local.astype(str)}, index=hours)
    for name, value in [("temp_c", 30.0), ("humidity_pct", 60.0), ("cloud_pct", 20.0), ("precip_mm", 0.0),
                        ("wind_m_s", 3.0), ("solar_w_m2", 600.0)]:
        table[name] = value
    return table


class FakeEngine:
    """Just enough of the engine for read_city: a mode and a state per hour."""
    def __init__(self, mode="replay"):
        self.mode = mode

    def state_at(self, hour):
        return a_state(hour, solar=(250.0, 50.0))


HOURS = pd.date_range("2024-06-01 05:00", periods=3, freq="h", tz="UTC", name="hour_utc")


# ---------------------------------------------------------------- one hour

def test_a_house_tiles_meter_is_its_net_flow_and_goes_negative_when_it_exports():
    main, areas = meters_for_hour(a_state(HOURS[0], solar=(250.0, 50.0)))
    assert areas["homes_01"] == -50.0                 # 200 kW demand, 250 kW of sun: exporting
    assert areas["homes_02"] == 250.0
    assert areas["data_center"] == 20_000.0 and areas["hospital"] == 330.0
    assert main["rooftop_solar_kw"] == 300.0
    assert main["total_demand_kw"] == 200 + 300 + 330 + 15 + 60 + 30 + 280 + 20_000


def test_read_city_refuses_generated_weather():
    with pytest.raises(ValueError, match="REPLAY"):
        read_city(FakeEngine(mode="generate"), HOURS)


# ---------------------------------------------------------------- the files

@pytest.fixture
def exported():
    table = a_table(HOURS)
    main, areas = read_city(FakeEngine(), HOURS, progress=lambda message: None)
    return table, meter_log(table, main), area_meters(table, areas)


def test_the_meter_log_has_only_the_total_and_nuclear_needed_is_demand_minus_solar(exported):
    _, log, _ = exported
    assert list(log.columns) == LOG_COLUMNS                                 # no per-sector columns
    assert (log["nuclear_needed_kw"] == log["total_demand_kw"] - log["rooftop_solar_kw"]).all()


def test_the_area_meters_add_up_to_nuclear_needed(exported):
    _, log, meters = exported
    assert list(meters.columns) == ["timestamp_utc", "local_time", "homes_01_kw", "homes_02_kw", "hospital_kw",
                                    "police_kw", "school_kw", "town_hall_kw", "mall_kw", "data_center_kw"]
    np.testing.assert_allclose(meters.filter(like="_kw").sum(axis=1), log["nuclear_needed_kw"])


def test_check_passes_good_files_and_catches_a_meter_that_does_not_add_up(exported):
    table, log, meters = exported
    table = table.assign(total_kw=log["total_demand_kw"].to_numpy())
    forecasts = pd.DataFrame({"issue_time_utc": ["a"] * 24, "solar_w_m2": 0.0, "precip_mm": 0.0,
                              "cloud_pct": 50.0, "humidity_pct": 50.0})
    assert check(table, log, meters, forecasts, hours_ahead=24) == []
    broken = meters.copy()
    broken.loc[broken.index[1], "mall_kw"] += 5.0
    assert any("add up" in p for p in check(table, log, broken, forecasts, hours_ahead=24))


def test_yearly_summary_is_per_houston_year():
    log = pd.DataFrame({"local_time": ["2022-12-31 23:00:00-06:00", "2023-01-01 00:00:00-06:00",
                                       "2023-01-01 01:00:00-06:00"],
                        "nuclear_needed_kw": [10.0, 20.0, 40.0]})
    summary = yearly_summary(log)
    assert list(summary.index) == ["2022", "2023"]
    assert summary.loc["2023", "mean"] == 30.0 and summary.loc["2022", "max"] == 10.0


# ---------------------------------------------------------------- the real files (after the export)

needs_brain_data = pytest.mark.skipif(not (OUT_DIR / METER_LOG).exists(),
                                      reason="export first: python scripts/export_meter_log.py")


@needs_brain_data
def test_the_exported_files_cover_every_recorded_hour():
    log = pd.read_csv(OUT_DIR / METER_LOG)
    meters = pd.read_csv(OUT_DIR / AREA_METERS)
    forecasts = pd.read_csv(OUT_DIR / WEATHER_FORECAST)
    assert len(log) == len(meters) == 26_304 and list(log.columns) == LOG_COLUMNS
    assert log["local_time"].iloc[0].startswith("2022-01-01 00:00")
    assert log["local_time"].iloc[-1].startswith("2024-12-31 23:00")
    assert list(meters.columns[2:]) == ([f"homes_{i:02d}_kw" for i in range(1, 21)]      # 20 tiles in order,
                                        + ["hospital_kw", "police_kw", "school_kw",      # 5 facilities,
                                           "town_hall_kw", "mall_kw", "data_center_kw"]) # the data center
    np.testing.assert_allclose(meters.filter(like="_kw").sum(axis=1), log["nuclear_needed_kw"], atol=0.1)
    np.testing.assert_allclose(log["total_demand_kw"] - log["rooftop_solar_kw"], log["nuclear_needed_kw"], atol=0.011)
    assert forecasts["issue_time_utc"].nunique() == 1_096 and len(forecasts) == 1_096 * 24


@needs_brain_data
def test_houstons_cloud_forecast_is_worse_than_its_temperature_forecast():
    """Relative to how much each one varies in Houston, the day-ahead cloud error
    is several times the temperature error (the user's spec; see weather_service.py)."""
    log = pd.read_csv(OUT_DIR / METER_LOG, usecols=["timestamp_utc", "temp_c", "cloud_pct"]).set_index("timestamp_utc")
    forecasts = pd.read_csv(OUT_DIR / WEATHER_FORECAST)
    last_lead = forecasts[forecasts["lead_h"] == 23]
    relative = {}
    for name in ("temp_c", "cloud_pct"):
        error = last_lead[name].to_numpy() - log.loc[last_lead["target_time_utc"], name].to_numpy()
        relative[name] = error.std() / log[name].std()
    assert relative["cloud_pct"] > 2 * relative["temp_c"]
