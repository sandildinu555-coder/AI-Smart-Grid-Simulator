"""The town's rooftop solar fleet: realistic mix, realistic power."""

from datetime import datetime, timedelta

import numpy as np
import pytest
from pvlib import pvsystem

from smart_grid.solar.rooftop_solar import RooftopSolarFleet, default_catalog, default_weather
from smart_grid.core.city import load_city


@pytest.fixture(scope="module")
def fleet():
    return RooftopSolarFleet.from_city(load_city())


@pytest.fixture(scope="module")
def weather():
    return default_weather()


def local(text):
    return datetime.fromisoformat(text).replace(tzinfo=default_weather().site.zone)


# ---------------------------------------------------------------
# The mix matches config/solar.yaml (US data)
# ---------------------------------------------------------------

def test_every_home_has_about_6_kw(fleet):
    assert fleet.homes == 2000
    per_home_kw = fleet.roofs.pdc0_w / 1000
    assert per_home_kw.min() >= 5.9 and per_home_kw.max() <= 6.2
    assert fleet.dc_capacity_kw == pytest.approx(12060, rel=0.01)


def test_shares_follow_the_config(fleet):
    config = default_catalog().fleet

    for key, share in config["panel_shares"].items():
        assert np.mean(fleet.panel_key == key) == pytest.approx(share, abs=0.04)
    for group, spec in config["orientation"].items():
        assert np.mean(fleet.orientation == group) == pytest.approx(spec["share"], abs=0.04)
    assert fleet.roofs.is_micro.mean() == pytest.approx(config["microinverter_share"], abs=0.04)


def test_same_town_every_run():
    a = RooftopSolarFleet.from_city(load_city())
    b = RooftopSolarFleet.from_city(load_city())
    assert np.array_equal(a.roofs.azimuth, b.roofs.azimuth)
    assert np.array_equal(a.panel_key, b.panel_key)


# ---------------------------------------------------------------
# Power
# ---------------------------------------------------------------

def test_datasheet_power_at_nmot_is_reproduced():
    # REC Alpha Pure-R 430 datasheet: 327 W at NMOT (800 W/m2, cell 44 C).
    panel = default_catalog().panels["rec_alpha_pure_r_430"]
    power = pvsystem.pvwatts_dc(800, panel.noct_c, panel.pmax_w, panel.gamma_pmax)
    assert power == pytest.approx(327, rel=0.01)


def test_no_power_at_night(fleet, weather):
    out = fleet.update(weather.now(local("2026-06-21 02:00")))
    assert out.total_ac_kw == 0.0


def test_clear_june_noon_power(fleet, weather):
    out = fleet.update(weather.now(local("2026-06-21 13:23")))      # solar noon in Houston, CDT
    assert 8000 < out.total_ac_kw < 10000                         # of 12 MW of panels


def test_overcast_cuts_power_to_about_a_quarter(fleet, weather):
    clear = fleet.update(weather.now(local("2026-06-21 13:00"))).total_ac_kw
    overcast = fleet.update(weather.now(local("2026-06-21 13:00"), 100)).total_ac_kw
    assert 0.15 < overcast / clear < 0.35


@pytest.mark.parametrize("day, low, high", [("2026-06-21", 30, 42), ("2026-12-21", 14, 24)])
def test_clear_day_energy_per_home(fleet, weather, day, low, high):
    energy_kwh = sum(
        fleet.update(weather.now(local(f"{day} 00:00") + timedelta(minutes=m))).total_ac_kw * 10 / 60
        for m in range(0, 24 * 60, 10)
    )
    assert low < energy_kwh / fleet.homes < high


def test_inverters_never_exceed_their_rating(fleet, weather):
    for hour in range(6, 21):
        out = fleet.update(weather.now(local(f"2026-03-15 {hour:02d}:00")), air_temperature_c=-5)
        assert np.all(out.home_ac_kw * 1000 <= fleet.roofs.ac_limit_w + 1e-6)


def test_heat_lowers_output(fleet, weather):
    now = weather.now(local("2026-06-21 13:00"))
    cool = fleet.update(now, air_temperature_c=15).total_ac_kw
    hot = fleet.update(now, air_temperature_c=38).total_ac_kw
    assert hot < cool * 0.96


def test_east_roofs_win_mornings_and_west_roofs_win_evenings(fleet, weather):
    east = fleet.orientation == "east"
    west = fleet.orientation == "west"

    morning = fleet.update(weather.now(local("2026-06-21 09:00"))).home_ac_kw
    evening = fleet.update(weather.now(local("2026-06-21 18:00"))).home_ac_kw

    assert morning[east].mean() > 2 * morning[west].mean()
    assert evening[west].mean() > 2 * evening[east].mean()


def test_tile_totals_add_up(fleet, weather):
    out = fleet.update(weather.now(local("2026-06-21 12:00")))
    assert sum(out.tile_ac_kw.values()) == pytest.approx(out.total_ac_kw)
    assert set(out.tile_ac_kw) == set(fleet.tile_ids)
