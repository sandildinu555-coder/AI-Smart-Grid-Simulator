"""The sky over Dream City: clear-sky sunlight, clouds and the beam/diffuse split."""

import math
from datetime import datetime

import pytest

from dream_city.time_and_sky.town_location import load_site
from dream_city.time_and_sky.sunlight import SkyModel, cloudy_sky, split_ghi

SITE = load_site()


@pytest.fixture(scope="module")
def sky():
    return SkyModel(SITE)


def local(text):
    return datetime.fromisoformat(text).replace(tzinfo=SITE.zone)


def test_the_town_is_in_houston():
    assert SITE.latitude == pytest.approx(29.76)
    assert SITE.longitude == pytest.approx(-95.37)
    assert SITE.timezone == "America/Chicago"


# ---------------------------------------------------------------
# Sunlight
# ---------------------------------------------------------------

def test_clear_summer_noon_sunlight_is_realistic(sky):
    now = sky.now(local("2026-06-21 13:23"))          # solar noon in Houston, CDT (USNO)
    assert 900 < now.ghi < 1100                        # W/m2, sun 84 degrees high
    assert now.ghi == pytest.approx(now.dni * math.cos(math.radians(now.sun.apparent_zenith)) + now.dhi, abs=1)


def test_no_sunlight_at_night(sky):
    now = sky.now(local("2026-06-21 23:30"))
    assert now.ghi == now.dni == now.dhi == 0.0


@pytest.mark.parametrize("cloud, factor", [(0, 1.0), (50, 1 - 0.75 * 0.5 ** 3.4), (100, 0.25)])
def test_kasten_czeplak_cloud_factor(cloud, factor):
    ghi, dni, dhi = cloudy_sky(900.0, 800.0, 20.0, 172, cloud / 100, 97000.0)
    assert ghi == pytest.approx(900.0 * factor)
    assert ghi == pytest.approx(dni * math.cos(math.radians(20.0)) + dhi, abs=1e-6)


def test_overcast_light_is_almost_all_diffuse(sky):
    now = sky.now(local("2026-06-21 13:00"), cloud_cover_percent=100)
    assert now.dhi > 0.9 * now.ghi


def test_air_and_wind_are_given_not_invented(sky):
    # The sky has no climate of its own any more: the engine supplies the weather.
    now = sky.now(local("2026-06-21 13:00"), air_temperature_c=31.5, wind_speed_m_s=4.0)
    assert now.air_temperature_c == 31.5 and now.wind_speed_m_s == 4.0


def test_measured_sunlight_splits_into_beam_and_diffuse():
    dni, dhi = split_ghi(700.0, 30.0, 172, 101325.0)
    assert dni > 0 and dhi > 0
    assert dni * math.cos(math.radians(30.0)) + dhi == pytest.approx(700.0)    # nothing lost or made


def test_no_split_when_the_sun_is_down():
    assert split_ghi(0.0, 95.0, 172, 101325.0) == (0.0, 0.0)


def test_the_sky_needs_a_timezone(sky):
    with pytest.raises(ValueError):
        sky.now(datetime(2026, 6, 21, 12, 0))
