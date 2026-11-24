"""Weather: NOAA normals, the daily temperature curve, clear sky and clouds."""

import math
from datetime import date, datetime, timedelta, timezone

import pytest

from smart_grid.site import load_site
from smart_grid.weather import Climate, WeatherModel, cloudy_sky, f_to_c

SITE = load_site()


@pytest.fixture(scope="module")
def weather():
    return WeatherModel(SITE)


def local(text):
    return datetime.fromisoformat(text).replace(tzinfo=SITE.zone)


# ---------------------------------------------------------------
# Climate normals (config/climate.yaml)
# ---------------------------------------------------------------

def test_normals_loaded_from_noaa_table():
    climate = Climate.from_config()

    # NOAA 1991-2020, Berea College: July high 86.8 F, January low 28.7 F.
    assert climate.tmax_c[6] == pytest.approx(float(f_to_c(86.8)))
    assert climate.tmin_c[0] == pytest.approx(float(f_to_c(28.7)))
    # Lexington wind: January 9.5 mph = 4.25 m/s.
    assert climate.wind_m_s[0] == pytest.approx(9.5 * 0.44704)


def test_mid_july_uses_the_july_normal():
    low, high = Climate.from_config().daily_extremes(date(2026, 7, 16))
    assert high == pytest.approx(float(f_to_c(86.8)), abs=0.1)
    assert low == pytest.approx(float(f_to_c(67.3)), abs=0.1)


def test_winter_is_colder_and_windier_than_summer():
    climate = Climate.from_config()
    assert climate.daily_extremes(date(2026, 1, 15))[1] < climate.daily_extremes(date(2026, 7, 15))[1]
    assert climate.wind_speed(date(2026, 1, 15)) > climate.wind_speed(date(2026, 7, 15))


def test_bad_normals_are_rejected():
    with pytest.raises(ValueError):
        Climate(tmax_c=[10] * 11, tmin_c=[0] * 12, wind_m_s=[3] * 12)
    with pytest.raises(ValueError):
        Climate(tmax_c=[0] * 12, tmin_c=[10] * 12, wind_m_s=[3] * 12)


# ---------------------------------------------------------------
# Temperature through the day (Parton & Logan)
# ---------------------------------------------------------------

def day_of_temperatures(weather, day):
    start = local(f"{day} 00:00")
    return [(start + timedelta(minutes=m), weather.now(start + timedelta(minutes=m)).air_temperature_c)
            for m in range(0, 24 * 60, 5)]


def test_temperature_peaks_mid_afternoon_and_bottoms_out_at_dawn(weather):
    temps = day_of_temperatures(weather, "2026-06-21")
    hottest = max(temps, key=lambda item: item[1])
    coldest = min(temps, key=lambda item: item[1])
    low, high = weather.climate.daily_extremes(date(2026, 6, 21))

    assert hottest[1] == pytest.approx(high, abs=0.05)
    assert 14.5 <= hottest[0].hour + hottest[0].minute / 60 <= 16.5      # ~15:20 EDT
    assert coldest[1] == pytest.approx(low, abs=0.05)
    sunrise = weather.day(date(2026, 6, 21))[0].events.sunrise
    assert abs((coldest[0] - sunrise).total_seconds()) <= 30 * 60       # just before sunrise


def test_temperature_curve_has_no_jumps(weather):
    for day in ("2026-06-21", "2026-12-21"):
        temps = [t for _, t in day_of_temperatures(weather, day)]
        assert max(abs(b - a) for a, b in zip(temps, temps[1:])) < 0.3


# ---------------------------------------------------------------
# Sunlight
# ---------------------------------------------------------------

def test_clear_summer_noon_sunlight_is_realistic(weather):
    now = weather.now(local("2026-06-21 13:39"))
    assert 850 < now.ghi < 1050          # W/m2, clear sky near the solstice
    assert now.ghi == pytest.approx(now.dni * math.cos(math.radians(now.sun.apparent_zenith)) + now.dhi, abs=1)


def test_no_sunlight_at_night(weather):
    now = weather.now(local("2026-06-21 23:30"))
    assert now.ghi == now.dni == now.dhi == 0.0


@pytest.mark.parametrize("cloud, factor", [(0, 1.0), (50, 1 - 0.75 * 0.5 ** 3.4), (100, 0.25)])
def test_kasten_czeplak_cloud_factor(cloud, factor):
    ghi, dni, dhi = cloudy_sky(900.0, 800.0, 20.0, 172, cloud / 100, 97000.0)
    assert ghi == pytest.approx(900.0 * factor)
    assert ghi == pytest.approx(dni * math.cos(math.radians(20.0)) + dhi, abs=1e-6)


def test_overcast_light_is_almost_all_diffuse(weather):
    now = weather.now(local("2026-06-21 13:00"), cloud_cover_percent=100)
    assert now.dhi > 0.9 * now.ghi


def test_weather_needs_a_timezone(weather):
    with pytest.raises(ValueError):
        weather.now(datetime(2026, 6, 21, 12, 0))
