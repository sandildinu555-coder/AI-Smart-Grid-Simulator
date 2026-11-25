"""What the grid brain knows: its config, its data files and its calendar."""

import numpy as np
import pandas as pd
import pytest

from smart_grid.grid_brain.brain_data import (
    calendar, check_hourly, data_file, load_brain_config, load_meter_log, load_weather_forecast, local_date,
    season_of_month,
)

ZONE = "America/Chicago"


def test_the_brain_config_has_its_own_clock_and_data():
    config = load_brain_config()
    assert config["site"]["timezone"] == ZONE
    assert data_file(config, "meter_log").name == "meter_log_hourly.csv"
    nf = config["nuclear_forecast"]
    assert nf["history_hours"] == 168 and nf["horizon_hours"] == 24
    assert nf["split"]["test"] == ["2024-01-01", "2024-12-31"]


def test_the_splits_never_overlap_and_run_in_time_order():
    split = load_brain_config()["nuclear_forecast"]["split"]
    assert split["train"][1] < split["validation"][0] <= split["validation"][1] < split["test"][0]


@pytest.mark.parametrize("month, season", [(12, "winter"), (2, "winter"), (3, "spring"), (6, "summer"),
                                           (8, "summer"), (9, "fall"), (11, "fall")])
def test_meteorological_seasons(month, season):
    assert season_of_month(month) == season


def test_calendar_uses_houston_local_time_with_daylight_saving():
    times = pd.DatetimeIndex(["2024-01-15 06:00", "2024-07-04 05:00", "2024-07-06 22:00"], tz="UTC")
    cal = calendar(times, ZONE)
    assert list(cal["hour"]) == [0, 0, 17]                  # CST (UTC-6), then CDT (UTC-5)
    assert list(cal["is_holiday"]) == [1.0, 1.0, 0.0]       # MLK Day and Independence Day
    assert list(cal["is_weekend"]) == [0.0, 0.0, 1.0]       # Monday, Thursday, Saturday
    assert list(cal["season"]) == ["winter", "summer", "summer"]
    assert cal.loc[0, "hour_sin"] == pytest.approx(0.0) and cal.loc[0, "hour_cos"] == pytest.approx(1.0)


def test_local_date_is_houston_date():
    assert list(local_date(pd.DatetimeIndex(["2024-01-01 05:00"], tz="UTC"), ZONE)) == ["2023-12-31"]


def test_check_hourly_refuses_a_gap_or_a_repeat():
    hours = pd.date_range("2024-01-01", periods=5, freq="h", tz="UTC")
    check_hourly(hours)
    with pytest.raises(ValueError):
        check_hourly(hours.delete(2))
    with pytest.raises(ValueError):
        check_hourly(hours.insert(2, hours[1]))


def test_loading_the_meter_log_and_forecast_from_files(tmp_path, fake_brain_data):
    log, forecast = fake_brain_data(days=9)
    log_path, fc_path = tmp_path / "log.csv", tmp_path / "fc.csv"
    log.assign(timestamp_utc=log.index.astype(str)).to_csv(log_path, index=False)
    forecast.assign(issue_time_utc=forecast["issue_time_utc"].astype(str),
                    target_time_utc=forecast["target_time_utc"].astype(str)).to_csv(fc_path, index=False)
    loaded = load_meter_log(load_brain_config(), path=log_path)
    assert loaded.index.tz is not None and len(loaded) == len(log)
    np.testing.assert_allclose(loaded["nuclear_needed_kw"], log["nuclear_needed_kw"])
    fc = load_weather_forecast(load_brain_config(), path=fc_path)
    assert fc["issue_time_utc"].dt.tz is not None and len(fc) == len(forecast)


def test_a_missing_file_says_how_to_make_it(tmp_path):
    with pytest.raises(FileNotFoundError, match="export_meter_log"):
        load_meter_log(load_brain_config(), path=tmp_path / "nothing.csv")
