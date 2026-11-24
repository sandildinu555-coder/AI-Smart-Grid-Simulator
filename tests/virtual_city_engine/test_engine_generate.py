"""Generate mode in the Virtual City Engine (step 5): the weather comes from a
generator, the demand from the demand model. Made-up tables: no dataset needed."""

import pandas as pd
import pytest

from smart_grid.core.site import load_site
from smart_grid.virtual_city_engine.engine import VirtualCityEngine
from smart_grid.virtual_city_engine.weather_generator import AnalogDaysGenerator, GeneratedWeather

SITE = load_site()


class FlatDemand:
    """A stand-in demand model: 1.5 kW per house plus 0.01 kW per deg C, 600 kW of business."""

    def predict(self, weather):
        return pd.DataFrame({"per_house_kw": 1.5 + 0.01 * weather["temp_c"], "business_kw": 600.0},
                            index=weather.index)


@pytest.fixture(scope="module")
def town(made_up_weather):
    """Three weeks of made-up January 2022 as the 'dataset', its facilities, and a generator built from it."""
    table = made_up_weather("2022-01-01", days=21)
    table["houses_kw"] = 3000.0
    facilities = pd.DataFrame({"hospital": 200.0, "police": 50.0, "school": 100.0, "town_hall": 40.0,
                               "mall": 210.0}, index=table.index)
    generator = GeneratedWeather(AnalogDaysGenerator(table, SITE), SITE, seed=7)
    return table, facilities, generator


def make_engine(town, mode="replay", generator="town"):
    table, facilities, built = town
    return VirtualCityEngine(mode=mode, start=table.index[240], dataset=table, facilities=facilities,
                             demand_model=FlatDemand(), generator=built if generator == "town" else generator)


def test_generate_mode_takes_its_weather_from_the_generator(town):
    engine = make_engine(town)
    hour = engine.table.index[250]
    engine.set_mode("generate")
    state = engine.state_at(hour)
    generated = engine.generator.history(hour, 1).iloc[-1]
    assert state.mode == "generate" and state.demand_source == "model"
    assert state.weather["temp_c"] == pytest.approx(generated["temp_c"])
    assert state.houses_kw == pytest.approx((1.5 + 0.01 * generated["temp_c"]) * engine.tiles.total_homes)
    assert state.business_kw == pytest.approx(600.0)          # split over the five facilities by their shares


def test_switching_back_to_replay_gives_the_real_hour_again(town):
    engine = make_engine(town, mode="generate")
    hour = engine.table.index[250]
    engine.state_at(hour)
    engine.set_mode("replay")
    state = engine.state_at(hour)
    assert state.mode == "replay" and state.demand_source == "dataset"
    assert state.weather["temp_c"] == pytest.approx(engine.table.at[hour, "temp_c"])


def test_the_live_weather_follows_the_engines_mode(town):
    engine = make_engine(town)
    assert engine.base_weather() is engine.replay
    engine.set_mode("generate")
    assert engine.base_weather() is engine.generator


def test_generate_mode_needs_a_generator(town):
    with pytest.raises(RuntimeError, match="generator"):
        make_engine(town, mode="generate", generator=None)
    engine = make_engine(town, generator=None)
    with pytest.raises(RuntimeError, match="generator"):
        engine.set_mode("generate")
    engine.use_generator(town[2])
    engine.set_mode("generate")
    assert engine.mode == "generate"


def test_no_rooftop_sun_at_night_in_a_generated_year(town):
    engine = make_engine(town, mode="generate")
    night = pd.Timestamp("2022-01-12 08:00", tz="UTC")              # 02:00 in Houston
    assert engine.state_at(night).rooftop_solar_kw == 0.0
    noon = pd.Timestamp("2022-01-12 18:00", tz="UTC")
    assert engine.state_at(noon).rooftop_solar_kw >= 0.0
