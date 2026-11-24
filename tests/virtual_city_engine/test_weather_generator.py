"""The weather generator's shared pieces, the analog-days baseline and the
engine-facing GeneratedWeather (step 5). Small made-up weather: no dataset needed."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from smart_grid.core.conditions import BaseWeather
from smart_grid.core.site import load_site
from smart_grid.virtual_city_engine.engine import clear_sky_hourly
from smart_grid.virtual_city_engine.weather_generator import (
    COLUMNS,
    LEAD_HOURS,
    TRAIN_LAST_DATE,
    AnalogDaysGenerator,
    GeneratedWeather,
    check_training_only,
    enforce_physics,
    in_year,
    load_weather_generator,
    local_dates,
    physics_violations,
    training_rows,
    year_span,
)

SITE = load_site()
ROOT = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------- the 2024 guard

def test_the_last_training_day_matches_the_dataset_config():
    config = yaml.safe_load((ROOT / "config" / "dataset.yaml").read_text())
    assert config["split"]["train"][1] == TRAIN_LAST_DATE


def test_training_rows_stop_at_houston_midnight_not_utc_midnight(made_up_weather):
    table = made_up_weather("2023-12-30", days=3)                   # 30 Dec 2023 .. 1 Jan 2024, Houston time
    rows = training_rows(table)
    assert local_dates(rows.index).max() == "2023-12-31"
    # 23:00 on 31 Dec in Houston is already 1 Jan in UTC: it is still a training hour.
    assert rows.index[-1] == pd.Timestamp("2024-01-01 05:00", tz="UTC")
    with pytest.raises(ValueError, match="2024-01-01"):
        check_training_only(table)


def test_nothing_can_be_built_from_rows_that_reach_2024(made_up_weather):
    with pytest.raises(ValueError):
        AnalogDaysGenerator(made_up_weather("2023-12-20", days=20), SITE)


# ---------------------------------------------------------------- physics

def test_enforce_physics_fixes_every_broken_limit():
    hours = pd.date_range("2024-06-21 04:00", periods=4, freq="h", tz="UTC", name="hour_utc")
    frame = pd.DataFrame({"temp_c": [30.0] * 4, "humidity_pct": [-3.0, 104.0, 50.0, 50.0],
                          "precip_mm": [-0.2, 0.0, 1.0, 0.0], "cloud_pct": [120.0, -1.0, 50.0, 50.0],
                          "solar_w_m2": [15.0, 500.0, 900.0, -2.0], "wind_m_s": [-1.0, 2.0, 2.0, 2.0],
                          "clear_w_m2": [0.0, 600.0, 800.0, 300.0]}, index=hours)
    assert sum(physics_violations(frame).values()) > 0
    fixed = enforce_physics(frame)
    assert physics_violations(fixed) == dict.fromkeys(physics_violations(fixed), 0)
    assert fixed["solar_w_m2"].tolist() == [0.0, 500.0, 800.0, 0.0]      # night -> 0, above clear sky -> clear sky
    assert fixed["humidity_pct"].tolist()[:2] == [0.0, 100.0]
    assert fixed["cloud_pct"].tolist()[:2] == [100.0, 0.0]


def test_a_year_span_is_the_houston_year_plus_its_lead_week():
    first, n_hours = year_span(2024)                                   # 2024 is a leap year
    assert first == pd.Timestamp("2023-12-25 06:00", tz="UTC")       # Jan 1 00:00 CST minus 7 days
    assert n_hours == (366 + 7) * 24
    assert LEAD_HOURS == 168


# ---------------------------------------------------------------- analog days

@pytest.fixture(scope="module")
def library(made_up_weather):
    return made_up_weather("2022-01-01", days=60)


def test_analog_days_copy_whole_training_days_from_the_same_season(library):
    generator = AnalogDaysGenerator(library, SITE, window_days=15)
    first = pd.Timestamp("2023-01-20 06:00", tz="UTC")                 # a standard-time midnight
    table, sources = generator.generate(first, 24 * 10, seed=3, return_sources=True)
    assert len(table) == 240 and list(table.columns[:6]) == list(COLUMNS)
    for d, source in enumerate(sources):
        target = (first + pd.Timedelta(days=d)).tz_convert(None) - pd.Timedelta(hours=6)
        gap = abs(source.day_of_year - target.day_of_year)
        assert min(gap, 365 - gap) <= 15                                # the same time of year
        start = (source + pd.Timedelta(hours=6)).tz_localize("UTC")      # standard-time midnight in UTC
        real_day = library.loc[start:start + pd.Timedelta(hours=23), "temp_c"]
        assert np.array_equal(table["temp_c"].iloc[24 * d:24 * (d + 1)].to_numpy(), real_day.to_numpy())


def test_analog_sunlight_follows_the_new_dates_clear_sky(library):
    table = AnalogDaysGenerator(library, SITE).generate(pd.Timestamp("2023-02-01 06:00", tz="UTC"), 24 * 5, seed=1)
    assert physics_violations(table) == dict.fromkeys(physics_violations(table), 0)
    np.testing.assert_allclose(table["solar_w_m2"], np.minimum(table["k"] * table["clear_w_m2"], table["clear_w_m2"]))


def test_the_same_seed_gives_the_same_year_and_another_seed_another(library):
    generator = AnalogDaysGenerator(library, SITE)
    first = pd.Timestamp("2023-01-10 06:00", tz="UTC")
    a = generator.generate(first, 24 * 7, seed=5)
    pd.testing.assert_frame_equal(a, generator.generate(first, 24 * 7, seed=5))
    assert not a.equals(generator.generate(first, 24 * 7, seed=6))


def test_continuity_picks_only_among_the_closest_evenings(library):
    generator = AnalogDaysGenerator(library, SITE)
    pool = generator.candidates(30)
    previous = int(pool[len(pool) // 2])
    linked = pool[generator.day_before[pool] >= 0]
    distance = np.linalg.norm(generator.ending[generator.day_before[linked]] - generator.ending[previous], axis=1)
    k = int(round(np.sqrt(len(linked))))
    closest = set(linked[np.argsort(distance, kind="stable")[:k]].tolist())
    rng = np.random.default_rng(0)
    picks = {generator._pick(pool, previous, rng) for _ in range(300)}
    assert picks <= closest and len(picks) > 1


def test_analog_days_are_whole_standard_time_days(library):
    generator = AnalogDaysGenerator(library, SITE)
    with pytest.raises(ValueError, match="whole"):
        generator.generate(pd.Timestamp("2023-01-10 07:00", tz="UTC"), 48)
    with pytest.raises(ValueError, match="whole"):
        generator.generate(pd.Timestamp("2023-01-10 06:00", tz="UTC"), 30)


# ---------------------------------------------------------------- GeneratedWeather

class SteadyGenerator:
    """A stand-in generator: calm, repeatable weather, counting its calls."""
    name = "steady"

    def __init__(self):
        self.calls = []

    def generate(self, first_hour_utc, n_hours, seed=0):
        self.calls.append((first_hour_utc, n_hours, seed))
        hours = pd.date_range(first_hour_utc, periods=n_hours, freq="h", name="hour_utc")
        clear = clear_sky_hourly(SITE, hours)
        frame = pd.DataFrame({"temp_c": 10.0 + np.arange(n_hours) % 24, "humidity_pct": 60.0, "precip_mm": 0.0,
                              "cloud_pct": 25.0, "solar_w_m2": 0.8 * clear, "wind_m_s": 3.0,
                              "clear_w_m2": clear, "k": 0.8}, index=hours)
        return frame


def test_generated_weather_makes_each_year_once_with_its_own_seed():
    steady = SteadyGenerator()
    weather = GeneratedWeather(steady, SITE, seed=100)
    weather.at(pd.Timestamp("2024-03-01 18:00", tz="UTC").to_pydatetime())
    weather.history(pd.Timestamp("2024-07-01 12:00", tz="UTC"), 168)
    assert len(steady.calls) == 1 and steady.calls[0][2] == 100 + 2024
    weather.history(pd.Timestamp("2023-07-01 12:00", tz="UTC"), 24)
    assert len(steady.calls) == 2 and steady.calls[1][2] == 100 + 2023
    assert weather.label == "steady, seed 100"


def test_history_ends_at_the_hour_and_reaches_into_the_lead_week():
    weather = GeneratedWeather(SteadyGenerator(), SITE)
    new_year = pd.Timestamp("2024-01-01 00:00", tz="America/Chicago").tz_convert("UTC")
    history = weather.history(new_year, 168)
    assert len(history) == 168 and history.index[-1] == new_year
    assert list(history.columns) == list(COLUMNS)
    assert in_year(history, 2024).shape[0] == 1                       # the other 167 hours are the lead week


def test_at_gives_base_weather_with_the_clear_sky_index():
    weather = GeneratedWeather(SteadyGenerator(), SITE)
    now = weather.at(pd.Timestamp("2024-06-21 18:30", tz="UTC").to_pydatetime())
    assert isinstance(now, BaseWeather)
    assert now.cloud_fraction == pytest.approx(0.25)
    assert now.clear_sky_index == pytest.approx(0.8, abs=1e-6)


def test_generate_mode_picks_analog_days_by_default_or_the_lstm_by_name(made_up_weather, tmp_path):
    dataset = made_up_weather("2022-01-01", days=40)
    weather = load_weather_generator(dataset, SITE, seed=11)
    assert weather.label == "analog days, seed 11"
    with pytest.raises(FileNotFoundError, match="train_weather.py"):
        load_weather_generator(dataset, SITE, kind="lstm", path=tmp_path / "missing.pt")
    with pytest.raises(ValueError):
        load_weather_generator(dataset, SITE, kind="auto")
