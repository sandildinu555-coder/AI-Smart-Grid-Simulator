"""The Virtual City Engine's replay weather: real Houston hours at any moment."""

from datetime import timedelta

import numpy as np
import pandas as pd
import pytest

from dream_city.time_and_sky.town_location import load_site
from dream_city.city_engine import ReplayWeather, clear_sky_index, load_dataset

SITE = load_site()


def tiny_table(start="2024-06-21 05:00", hours=6, **columns):
    """A few hours shaped like the Dream City CSV."""
    index = pd.date_range(pd.Timestamp(start, tz="UTC"), periods=hours, freq="h")
    base = {"temp_c": np.linspace(25, 30, hours), "humidity_pct": np.full(hours, 70.0),
            "precip_mm": np.zeros(hours), "cloud_pct": np.full(hours, 20.0),
            "wind_m_s": np.full(hours, 3.0), "solar_w_m2": np.zeros(hours)}
    base.update(columns)
    return pd.DataFrame(base, index=index)


def test_each_value_sits_in_the_middle_of_its_hour():
    weather = ReplayWeather(tiny_table(temp_c=[20.0, 22.0, 24.0, 26.0, 28.0, 30.0]), SITE)
    first = pd.Timestamp("2024-06-21 05:00", tz="UTC").to_pydatetime()
    assert weather.at(first + timedelta(minutes=30)).temp_c == pytest.approx(20.0)     # middle of hour 1
    assert weather.at(first + timedelta(minutes=60)).temp_c == pytest.approx(21.0)     # halfway to hour 2
    assert weather.at(first - timedelta(hours=5)).temp_c == pytest.approx(20.0)        # before the data


def test_units_become_what_live_weather_expects():
    weather = ReplayWeather(tiny_table(cloud_pct=[50.0] * 6, precip_mm=[2.0] * 6), SITE)
    now = weather.at(pd.Timestamp("2024-06-21 07:30", tz="UTC").to_pydatetime())
    assert now.cloud_fraction == pytest.approx(0.5)       # percent -> 0..1
    assert now.precip_mm_h == pytest.approx(2.0)          # mm in an hour = mm/h


def test_clear_sky_index_is_measured_over_clear_and_capped():
    k = clear_sky_index(np.array([0.0, 5.0, 450.0, 1200.0, 0.0]), np.array([0.0, 10.0, 900.0, 1000.0, 0.0]))
    assert k[2] == pytest.approx(0.5)
    assert k[3] == 1.0                                     # never above clear sky
    assert k[1] == pytest.approx(0.5)                      # too dim to trust: borrows its neighbour


def test_a_missing_dataset_says_how_to_build_it(tmp_path):
    with pytest.raises(FileNotFoundError, match="build_dataset.py"):
        load_dataset(tmp_path / "nothing.csv")


def test_tiles_add_up_and_net_is_demand_minus_solar():
    from dream_city.town_map.city_layout import load_city
    from dream_city.solar_panels.rooftop_solar import RooftopSolarFleet, weather_for_hour
    from dream_city.city_engine import tile_hour
    from dream_city.electricity_use.house_tiles import load_house_tiles

    city = load_city()
    tiles = load_house_tiles(city)
    fleet = RooftopSolarFleet.from_city(city, dc_kw_per_home=tiles.panel_kw_per_home)
    hour = weather_for_hour(SITE, "2024-06-08 18:00", 1000.0, 33.0, 3.0)
    table = tile_hour(tiles, fleet, hour, town_houses_kw=4000.0)
    assert table["demand_kw"].sum() == pytest.approx(4000.0)
    assert table["solar_kw"].sum() == pytest.approx(fleet.update(hour).total_ac_kw)
    assert np.allclose(table["net_kw"], table["demand_kw"] - table["solar_kw"])
    assert (table["net_kw"] < 0).all()            # a sunny noon: every tile exports
