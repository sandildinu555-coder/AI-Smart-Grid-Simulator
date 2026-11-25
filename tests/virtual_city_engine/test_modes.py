"""The app's run modes (ModeController): REPLAY and LIVE, without a window.

A made-up "dataset" (three weeks from 2022-01-01) keeps these fast and needs
no downloaded data; LIVE uses analog days built from it as its generator.
"""

from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from smart_grid.core.conditions import LiveWeather, temperature_c
from smart_grid.core.site import load_replay_start, load_site
from smart_grid.core.sky import SkyModel
from smart_grid.virtual_city_engine.data_center import it_capacity_kw
from smart_grid.virtual_city_engine.engine import VirtualCityEngine
from smart_grid.virtual_city_engine.modes import LIVE, REPLAY, ModeController
from smart_grid.virtual_city_engine.weather_generator import AnalogDaysGenerator, GeneratedWeather

SITE = load_site()


class FlatDemand:
    """A stand-in demand model: 1.5 kW per house plus 0.01 kW per deg C, 600 kW of business."""

    def predict(self, weather):
        return pd.DataFrame({"per_house_kw": 1.5 + 0.01 * weather["temp_c"], "business_kw": 600.0},
                            index=weather.index)


@pytest.fixture(scope="module")
def town(made_up_weather):
    table = made_up_weather("2022-01-01", days=21)
    table["houses_kw"] = 3000.0
    # A whole year of facilities, so LIVE (any season) finds each building's share of the business load.
    year = pd.date_range(table.index[0], periods=365 * 24, freq="h", name="hour_utc")
    facilities = pd.DataFrame({"hospital": 200.0, "police": 50.0, "school": 100.0, "town_hall": 40.0,
                               "mall": 210.0}, index=year)
    # One generator for the whole module: each year it writes is kept, so LIVE's year is made once.
    generator = GeneratedWeather(AnalogDaysGenerator(table, SITE), SITE, seed=7)
    return table, facilities, generator


def make_modes(town, busy=None):
    table, facilities, generator = town
    replay_start = load_replay_start()
    engine = VirtualCityEngine(mode="replay", start=replay_start, dataset=table, facilities=facilities,
                               demand_model=FlatDemand())
    live = LiveWeather(SkyModel(SITE), base=engine.base_weather())
    return ModeController(engine, live, replay_start, generator_kind="analog", generator=generator, busy=busy)


def test_the_config_says_replay_starts_at_the_first_recorded_hour():
    assert load_replay_start().replace(tzinfo=None) == datetime(2022, 1, 1, 0, 0)
    assert load_replay_start().tzname() == "CST"


def test_replay_starts_at_2022_01_01_midnight_and_has_no_sliders(town):
    modes = make_modes(town)
    assert modes.mode == REPLAY and modes.engine.mode == "replay"
    assert modes.clock.now.replace(tzinfo=None) == datetime(2022, 1, 1, 0, 0)
    assert modes.clock.zone_text == "CST"
    assert not modes.shows_sliders
    assert modes.label == "REPLAY · recorded Houston data"
    assert modes.note.startswith("REPLAY: recorded Houston data, 1 Jan 2022 – ")


def test_pressing_replay_always_goes_back_to_the_start_of_history(town):
    modes = make_modes(town)
    modes.update(3 * 3600)                                   # 3 real hours at 60x: well into the data
    assert modes.clock.now.replace(tzinfo=None) > datetime(2022, 1, 2)
    modes.start_live()
    modes.start_replay()
    assert modes.clock.now.replace(tzinfo=None) == datetime(2022, 1, 1, 0, 0)
    assert modes.engine.mode == "replay" and not modes.shows_sliders


def test_replay_pauses_at_the_end_of_the_data(town):
    modes = make_modes(town)
    modes.update(1_000_000)                                  # far past the last recorded hour
    assert modes.clock.paused
    assert modes.end_of_data
    assert modes.clock.now_utc == modes.engine.replay.last_moment_utc
    modes.clock.toggle_pause()
    modes.update(60)                                         # RESUME can't run past the end
    assert modes.clock.paused and modes.clock.now_utc == modes.engine.replay.last_moment_utc


def test_live_starts_within_a_minute_of_now_with_sliders(town):
    messages = []
    modes = make_modes(town, busy=messages.append)
    assert modes.start_live()
    now = datetime.now(timezone.utc)
    assert abs((modes.clock.now_utc - now).total_seconds()) < 60
    assert modes.mode == LIVE and modes.engine.mode == "generate"
    assert modes.shows_sliders and not modes.clock.paused and modes.clock.speed == 60
    assert modes.label == "LIVE · analog days weather"
    assert not modes.end_of_data


def test_live_runs_past_the_dataset_with_this_years_data_center(town):
    modes = make_modes(town)
    modes.start_live()
    state = modes.engine.state_at(modes.update(0))
    year = modes.clock.now.year
    assert state.local.year == year                          # not clamped back into 2022
    assert state.data_center["it_kw"] == it_capacity_kw(year)
    assert modes.live.step(modes.clock.now_utc).air_temperature_c == pytest.approx(state.weather["temp_c"], abs=5)


def test_live_shows_the_laptops_time_and_houstons(town):
    """time_texts: the laptop's date, time and zone first, then Houston's time for the same moment."""
    modes = make_modes(town)
    assert modes.time_texts()[1] is None                    # REPLAY shows Houston's time only
    modes.start_live()
    moment = datetime(2026, 11, 25, 18, 39, tzinfo=timezone.utc)
    modes.clock.restart(moment)
    main, houston = modes.time_texts()
    laptop = moment.astimezone()                            # whatever zone this computer is in
    assert main.startswith(f"{laptop:%a %d %b %Y}  |  {laptop:%H:%M:%S} ")
    assert houston == "Houston: 12:39 CST"


def test_a_new_year_is_written_with_a_message(town):
    table, facilities, _ = town
    fresh = GeneratedWeather(AnalogDaysGenerator(table, SITE), SITE, seed=11)    # nothing written yet
    messages = []
    replay_start = load_replay_start()
    engine = VirtualCityEngine(mode="replay", start=replay_start, dataset=table, facilities=facilities,
                               demand_model=FlatDemand())
    live = LiveWeather(SkyModel(SITE), base=engine.base_weather())
    modes = ModeController(engine, live, replay_start, generator_kind="analog", generator=fresh,
                           busy=messages.append)
    modes.start_live()
    assert messages == [f"Writing analog days weather for {modes.clock.now.year}…"]


def test_reset_to_realistic_clears_every_override(town):
    modes = make_modes(town)
    modes.start_live()
    realistic = modes.engine.state_at(modes.update(0))
    for name, value in {"cloud": 100, "rain": 60, "wind": 80, "temperature": 95}.items():
        modes.live.controls.set(name, value)
    pushed = modes.engine.state_at(modes.update(0))
    assert len(modes.engine.overrides) == 4
    assert pushed.weather["temp_c"] == pytest.approx(round(temperature_c(95) / 0.5) * 0.5)   # the slider's

    modes.reset_to_realistic()
    assert modes.live.controls.all_auto
    assert modes.engine.overrides == {}
    back = modes.engine.state_at(modes.update(0))
    assert back.weather == realistic.weather
    assert back.total_demand_kw == pytest.approx(realistic.total_demand_kw)


def test_one_auto_button_hands_back_only_its_slider(town):
    modes = make_modes(town)
    modes.start_live()
    modes.live.controls.set("cloud", 100)
    modes.live.controls.set("temperature", 95)
    modes.update(0)
    modes.live.controls.set("cloud", None)                  # its AUTO button
    modes.update(0)
    assert set(modes.engine.overrides) == {"temp_c"}


def test_the_generator_must_be_lstm_or_analog(town):
    table, facilities, _ = town
    engine = VirtualCityEngine(mode="replay", dataset=table, facilities=facilities, demand_model=FlatDemand())
    live = LiveWeather(SkyModel(SITE))
    with pytest.raises(ValueError, match="generator_kind"):
        ModeController(engine, live, load_replay_start(), generator_kind="lstm2")


def test_the_engine_still_keeps_replay_inside_the_data(town):
    modes = make_modes(town)
    later = modes.engine.replay.last_moment_utc + timedelta(days=30)
    assert modes.engine.state_at(later).hour_utc == modes.engine.table.index[-1]
