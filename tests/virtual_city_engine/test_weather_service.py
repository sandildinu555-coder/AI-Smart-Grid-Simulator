"""The weather service: day-ahead forecasts = recorded weather + a realistic error."""

import numpy as np
import pandas as pd
import pytest

from smart_grid.virtual_city_engine.weather_service import (
    WEATHER, ForecastSettings, day_ahead_forecasts, error_size, issue_times, smooth_noise,
)

ZONE = "America/Chicago"


def settings(**changes):
    base = dict(issue_hour_local=0, hours_ahead=24, seed=7, persistence=0.9,
                error_sd={"temp_c": (0.6, 1.8), "humidity_pct": (3.0, 8.0), "wind_m_s": (0.5, 1.5),
                          "cloud_pct": (10.0, 28.0), "clear_sky_index": (0.10, 0.25), "precip_log": (0.3, 0.8)})
    base.update(changes)
    return ForecastSettings(**base)


@pytest.fixture(scope="module")
def year_of_weather(made_up_weather):
    """A made-up year: long enough to measure error sizes from ~360 forecasts."""
    return made_up_weather(first="2022-01-01", days=365, seed=3)


@pytest.fixture(scope="module")
def year_of_forecasts(year_of_weather):
    return day_ahead_forecasts(year_of_weather[list(WEATHER)], year_of_weather["clear_w_m2"], settings())


def errors(forecasts, weather, name):
    """forecast - recorded value, as a (forecasts x lead hours) array."""
    recorded = weather[name].reindex(pd.DatetimeIndex(forecasts["target_time_utc"])).to_numpy()
    return (forecasts[name].to_numpy() - recorded).reshape(-1, 24)


# ---------------------------------------------------------------- the error's shape

def test_error_size_is_a_straight_line_from_lead_0_to_the_last_lead():
    sd = error_size(0.6, 1.8, 24)
    assert sd[0] == 0.6 and sd[-1] == pytest.approx(1.8)
    assert np.allclose(np.diff(sd), 1.2 / 23)


def test_smooth_noise_has_sd_1_at_every_lead_and_hour_to_hour_correlation_rho():
    rng = np.random.default_rng(0)
    paths = np.array([smooth_noise(rng, 24, 0.9) for _ in range(20_000)])
    assert np.allclose(paths.std(axis=0), 1.0, atol=0.03)                   # same size at every lead
    lag1 = np.corrcoef(paths[:, 10], paths[:, 11])[0, 1]
    assert lag1 == pytest.approx(0.9, abs=0.02)                              # smooth: wrong in stretches


def test_issue_times_are_local_midnights_in_utc():
    issues = issue_times("2024-01-01", "2024-07-01", ZONE)
    assert len(issues) == 183                                                # 2024 is a leap year
    assert issues[0] == pd.Timestamp("2024-01-01 06:00", tz="UTC")          # CST: UTC-6
    assert issues[-1] == pd.Timestamp("2024-07-01 05:00", tz="UTC")         # CDT: UTC-5
    assert (issues.tz_convert(ZONE).hour == 0).all()


# ---------------------------------------------------------------- the forecast table

def test_one_row_per_issue_and_lead_hour(year_of_forecasts):
    f = year_of_forecasts
    assert (f.groupby("issue_time_utc").size() == 24).all()
    assert (f["lead_h"].to_numpy().reshape(-1, 24) == np.arange(24)).all()
    lead = (pd.DatetimeIndex(f["target_time_utc"]) - pd.DatetimeIndex(f["issue_time_utc"])) / pd.Timedelta(hours=1)
    assert (lead == f["lead_h"]).all()                                       # target = issue + lead hours
    assert (pd.DatetimeIndex(f["issue_local"]).hour == 0).all()


def test_an_issue_without_24_recorded_hours_after_it_is_skipped(year_of_weather):
    short = year_of_weather.iloc[: 24 * 3 + 10]                              # 3 whole days + 10 hours
    f = day_ahead_forecasts(short[list(WEATHER)], short["clear_w_m2"], settings())
    assert f["issue_time_utc"].nunique() == 3


def test_same_seed_same_forecast_and_another_seed_another(year_of_weather):
    w = year_of_weather.iloc[: 24 * 10]
    a = day_ahead_forecasts(w[list(WEATHER)], w["clear_w_m2"], settings())
    b = day_ahead_forecasts(w[list(WEATHER)], w["clear_w_m2"], settings())
    c = day_ahead_forecasts(w[list(WEATHER)], w["clear_w_m2"], settings(seed=8))
    pd.testing.assert_frame_equal(a, b)
    assert not np.allclose(a["temp_c"], c["temp_c"])


def test_a_days_forecast_does_not_depend_on_which_days_are_generated(year_of_weather):
    w = year_of_weather.iloc[: 24 * 20]
    everything = day_ahead_forecasts(w[list(WEATHER)], w["clear_w_m2"], settings())
    one_day = day_ahead_forecasts(w[list(WEATHER)], w["clear_w_m2"], settings(),
                                  first_day="2022-01-11", last_day="2022-01-11")
    same_day = everything[everything["issue_local"].astype(str).str.startswith("2022-01-11")]
    np.testing.assert_allclose(one_day["temp_c"], same_day["temp_c"])


# ---------------------------------------------------------------- realistic errors

def test_the_error_grows_with_lead_and_matches_its_configured_size(year_of_forecasts, year_of_weather):
    temp = errors(year_of_forecasts, year_of_weather, "temp_c")
    sd = temp.std(axis=0)
    assert sd[23] > 2 * sd[0]
    assert sd[0] == pytest.approx(0.6, rel=0.2) and sd[23] == pytest.approx(1.8, rel=0.2)
    assert abs(temp.mean()) < 0.15                                           # no built-in bias


def test_more_forecast_cloud_means_less_forecast_sun(year_of_forecasts, year_of_weather):
    cloud = errors(year_of_forecasts, year_of_weather, "cloud_pct").ravel()
    sun = errors(year_of_forecasts, year_of_weather, "solar_w_m2").ravel()
    day = sun != 0
    assert np.corrcoef(cloud[day], sun[day])[0, 1] < -0.5


def test_every_value_stays_physical(year_of_forecasts, year_of_weather):
    f = year_of_forecasts
    assert f["cloud_pct"].between(0, 100).all() and f["humidity_pct"].between(0, 100).all()
    assert (f["precip_mm"] >= 0).all() and (f["wind_m_s"] >= 0).all() and (f["solar_w_m2"] >= 0).all()
    hours = pd.DatetimeIndex(f["target_time_utc"])
    clear = year_of_weather["clear_w_m2"].reindex(hours).to_numpy()
    recorded_sun = year_of_weather["solar_w_m2"].reindex(hours).to_numpy()
    assert (f["solar_w_m2"].to_numpy() <= np.maximum(clear, recorded_sun) + 0.01).all()
    assert (f["solar_w_m2"].to_numpy()[clear == 0] == 0).all()               # no sun forecast at night
    dry = year_of_weather["precip_mm"].reindex(hours).to_numpy() == 0
    assert (f["precip_mm"].to_numpy()[dry] == 0).all()                       # a dry hour stays dry


# ---------------------------------------------------------------- settings

def test_settings_come_from_config_city_yaml():
    s = ForecastSettings.from_config()
    assert s.issue_hour_local == 0 and s.hours_ahead == 24 and 0 < s.persistence < 1
    assert s.error_sd["cloud_pct"][1] > s.error_sd["cloud_pct"][0]           # grows with lead
    assert s.error_sd["temp_c"][1] > s.error_sd["temp_c"][0]


def test_bad_settings_are_refused():
    with pytest.raises(ValueError, match="persistence"):
        settings(persistence=1.0)
    with pytest.raises(ValueError, match="missing"):
        settings(error_sd={"temp_c": (0.6, 1.8)})


def test_observed_weather_must_have_every_column_and_utc_hours(year_of_weather):
    w = year_of_weather.iloc[:48]
    with pytest.raises(ValueError, match="missing"):
        day_ahead_forecasts(w[["temp_c"]], w["clear_w_m2"], settings())
    naive = w[list(WEATHER)].tz_localize(None)
    with pytest.raises(ValueError, match="timezone-aware"):
        day_ahead_forecasts(naive, w["clear_w_m2"], settings())
