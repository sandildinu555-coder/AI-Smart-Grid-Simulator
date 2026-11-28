"""Live weather: the engine's base weather, slider overrides, rain/snow, clouds, panels."""

import math
from datetime import datetime, timedelta

import numpy as np
import pytest

from dream_city.time_and_sky.moving_clouds import CloudField, _hash01, value_noise
from dream_city.weather.live_weather import (
    BaseWeather,
    LiveWeather,
    beaufort,
    cloud_name,
    precipitation_name,
    rain_mm_h,
    slider_for,
    temperature_c,
    wind_m_s,
)
from dream_city.time_and_sky.town_location import load_site
from dream_city.time_and_sky.sunlight import SkyModel

SITE = load_site()


@pytest.fixture(scope="module")
def weather():
    return SkyModel(SITE)


class FixedWeather:
    """A stand-in for the engine: the same base weather at every moment."""

    def __init__(self, **values):
        self.weather = BaseWeather(**values)

    def at(self, when_utc):
        return self.weather


def temperature_slider(celsius):
    return slider_for("temperature", celsius)


def local(text):
    return datetime.fromisoformat(text).replace(tzinfo=SITE.zone)


def run(live, start, hours, step_minutes=10):
    """Step the live weather forward and return the last conditions."""
    conditions = None
    for k in range(int(hours * 60 / step_minutes) + 1):
        conditions = live.step(start + timedelta(minutes=k * step_minutes))
    return conditions


# ---------------------------------------------------------------
# Sliders <-> real units
# ---------------------------------------------------------------

def test_slider_ranges():
    assert rain_mm_h(0) == 0 and rain_mm_h(100) == 50          # violent rain at the top
    assert wind_m_s(100) == pytest.approx(35.0)                  # hurricane force
    assert temperature_c(0) == -10 and temperature_c(100) == 45       # Houston's range


@pytest.mark.parametrize("name, value", [("cloud", 40), ("rain", 7.6), ("wind", 12.0), ("temperature", 27.5)])
def test_slider_round_trip(name, value):
    convert = {"cloud": lambda s: s, "rain": rain_mm_h, "wind": wind_m_s, "temperature": temperature_c}[name]
    assert convert(slider_for(name, value)) == pytest.approx(value)


@pytest.mark.parametrize("speed, number, name", [
    (0.1, 0, "Calm"), (5.0, 3, "Gentle breeze"), (6.0, 4, "Moderate breeze"),
    (18.0, 8, "Gale"), (33.0, 12, "Hurricane force"),
])
def test_beaufort_scale(speed, number, name):
    assert beaufort(speed) == (number, name)


def test_plain_names():
    assert cloud_name(0) == "Clear"
    assert cloud_name(0.5) == "Partly cloudy"
    assert cloud_name(1.0) == "Overcast"
    assert precipitation_name(1.0) == "Light rain"
    assert precipitation_name(5.0) == "Moderate rain"
    assert precipitation_name(10.0, snow_share=1.0) == "Heavy snow"


# ---------------------------------------------------------------
# Rain, snow and clouds
# ---------------------------------------------------------------

def test_rain_brings_clouds(weather):
    live = LiveWeather(weather)
    live.controls.set("rain", 20)                  # 2 mm/h, light rain
    c = live.step(local("2026-06-21 13:00"))
    assert c.cloud_fraction >= 0.8
    assert c.precip_name == "Light rain"


@pytest.mark.parametrize("air, share", [(-3.0, 1.0), (1.0, 0.5), (4.0, 0.0)])
def test_the_snow_slider_falls_as_snow_only_when_cold(weather, air, share):
    live = LiveWeather(weather)
    live.controls.set("temperature", temperature_slider(air))
    live.controls.set("snow", slider_for("snow", 3.0))           # 3 cm/h of snow = 3 mm/h of water
    c = live.step(local("2026-01-15 09:00"))
    assert c.snow_share == pytest.approx(share)
    assert c.precip_mm_h == pytest.approx(3.0)
    assert c.rain_mm_h == pytest.approx(3.0 * (1 - share))      # too warm: the same water falls as rain


def test_rain_and_snow_are_separate_sliders(weather):
    """Stage 7B: a hand-set rain stays rain, even below freezing (freezing rain);
    snow comes only from the snow slider."""
    live = LiveWeather(weather)
    live.controls.set("temperature", temperature_slider(-3))
    live.controls.set("rain", 30)
    c = live.step(local("2026-01-15 09:00"))
    assert c.snowfall_cm_h == 0.0 and c.rain_mm_h == pytest.approx(rain_mm_h(30))
    live.controls.set("snow", slider_for("snow", 2.0))
    both = live.step(local("2026-01-15 09:01"))
    assert both.rain_mm_h == pytest.approx(rain_mm_h(30)) and both.snowfall_cm_h == pytest.approx(2.0)


def test_snow_piles_up_and_melts(weather):
    live = LiveWeather(weather)
    live.controls.set("temperature", temperature_slider(-5))
    live.controls.set("snow", slider_for("snow", 2.0))     # 2 cm/h of snow = 2 mm/h of water
    c = run(live, local("2026-01-15 06:00"), hours=3)
    # 3 h x 2 mm/h x 10 (snow-to-liquid ratio) = 60 mm = 6.0 cm
    assert c.ground_snow_cm == pytest.approx(6.0, abs=0.1)
    assert c.ground_snow_cover == 1.0 and c.albedo == pytest.approx(0.65)

    live.controls.set("snow", 0)
    live.controls.set("temperature", temperature_slider(5))   # +5 C
    later = run(live, local("2026-01-15 09:10"), hours=2)
    # 3 mm per C per day x 5 C x 2 h / 24 h = 1.25 mm of water = 1.25 cm of snow
    assert later.ground_snow_cm == pytest.approx(6.0 - 1.25 * 1.0, abs=0.15)


def test_heavy_snow_buries_panels_and_sun_slides_it_off(weather):
    live = LiveWeather(weather)
    live.controls.set("temperature", temperature_slider(-2))
    live.controls.set("snow", slider_for("snow", 8.0))     # 8 cm/h of snow
    stormy = run(live, local("2026-01-15 06:00"), hours=2)
    assert stormy.panel_snow == 1.0

    # Straight after the storm (08:00): clear and +1 C, so the snow can slide.
    live.controls.set("snow", 0)
    live.controls.set("cloud", 0)
    live.controls.set("temperature", temperature_slider(1))
    sunny = run(live, local("2026-01-15 08:05"), hours=55 / 60, step_minutes=5)
    # NREL: 0.197 x sin(26.6 deg) = 8.8 % of the panel per hour slides off.
    assert sunny.panel_snow == pytest.approx(1 - 0.197 * math.sin(math.radians(26.6)), abs=0.01)


def test_a_wet_day_washes_the_panels(weather):
    live = LiveWeather(weather)
    assert live.step(local("2026-06-21 08:00")).soiling == pytest.approx(0.02)
    live.controls.set("rain", 40)                  # 8 mm/h: more than 6 mm in a day
    c = run(live, local("2026-06-21 08:10"), hours=1)
    assert c.soiling == 0.0
    assert c.wetness == 1.0


# ---------------------------------------------------------------
# AUTO follows the engine; a slider overrides it
# ---------------------------------------------------------------

def test_auto_follows_the_engines_weather(weather):
    base = FixedWeather(temp_c=31.0, humidity_pct=70.0, precip_mm_h=1.5, cloud_fraction=0.6,
                        wind_m_s=5.0, clear_sky_index=0.5)
    c = LiveWeather(weather, base=base).step(local("2026-06-21 13:00"))
    assert c.air_temperature_c == 31.0 and c.humidity_pct == 70.0 and c.wind_speed_m_s == 5.0
    assert c.precip_mm_h == 1.5
    assert c.cloud_fraction == pytest.approx(0.6)      # a real rainy hour keeps its own clouds


def test_a_slider_overrides_the_engines_weather(weather):
    base = FixedWeather(temp_c=31.0, humidity_pct=70.0, precip_mm_h=0.0, cloud_fraction=0.1,
                        wind_m_s=5.0, clear_sky_index=0.9)
    live = LiveWeather(weather, base=base)
    live.controls.set("temperature", temperature_slider(40.0))
    live.controls.set("rain", 20)                      # 2 mm/h by hand: needs clouds
    c = live.step(local("2026-06-21 13:00"))
    assert c.air_temperature_c == pytest.approx(40.0)
    assert c.cloud_fraction >= 0.8


def test_real_hours_keep_their_measured_sunlight(weather):
    # No cloud or rain slider: the town average is clear sky x the hour's clear-sky index.
    base = FixedWeather(temp_c=30.0, humidity_pct=60.0, precip_mm_h=0.0, cloud_fraction=0.3,
                        wind_m_s=3.0, clear_sky_index=0.5)
    c = LiveWeather(weather, base=base).step(local("2026-06-21 13:00"))
    assert c.ghi == pytest.approx(0.5 * c.ghi_clear, rel=0.02)


def test_time_jump_forgets_built_up_snow(weather):
    live = LiveWeather(weather)
    live.controls.set("temperature", temperature_slider(-14))
    live.controls.set("snow", slider_for("snow", 8.0))
    snowy = run(live, local("2026-01-15 06:00"), hours=2)
    assert snowy.ground_snow_cm > 10
    assert live.step(local("2026-07-01 12:00")).ground_snow_cm == 0.0


# ---------------------------------------------------------------
# Broken clouds
# ---------------------------------------------------------------

@pytest.mark.parametrize("cover", [0.2, 0.5, 0.8])
def test_cloud_shadows_cover_the_requested_share(cover):
    field = CloudField(seed=5)
    rng = np.random.default_rng(1)
    cols, rows = rng.uniform(-500, 500, 40000), rng.uniform(-500, 500, 40000)
    assert field.shade(cols, rows, (0, 0), cover).mean() == pytest.approx(cover, abs=0.03)


def test_fast_noise_lookup_matches_direct_hashing():
    # A dense screen-like grid uses the corner lookup table; it must give the
    # same numbers as hashing every corner directly.
    x, y = np.meshgrid(np.linspace(-3.7, 6.2, 80), np.linspace(1.1, 9.4, 50))
    x0, y0 = np.floor(x), np.floor(y)
    fx, fy = x - x0, y - y0
    ix, iy = x0.astype(np.int64), y0.astype(np.int64)
    ux, uy = fx * fx * (3 - 2 * fx), fy * fy * (3 - 2 * fy)
    direct = ((_hash01(ix, iy, 7) * (1 - ux) + _hash01(ix + 1, iy, 7) * ux) * (1 - uy)
              + (_hash01(ix, iy + 1, 7) * (1 - ux) + _hash01(ix + 1, iy + 1, 7) * ux) * uy)
    assert np.array_equal(value_noise(x, y, 7), direct)


def test_clouds_drift_downwind(weather):
    live = LiveWeather(weather)
    live.controls.set("cloud", 50)
    live.step(local("2026-06-21 12:00"))
    c = live.step(local("2026-06-21 12:10"))
    # In June Houston's wind blows from the south (dream_city/settings/city.yaml, NASA POWER),
    # so the clouds move north: north = -row, and no east-west drift.
    assert c.cloud_offset[1] < 0 and abs(c.cloud_offset[0]) < 1e-9


def test_broken_cloud_sunlight_averages_to_kasten_czeplak(weather):
    live = LiveWeather(weather)
    live.controls.set("cloud", 50)
    c = live.step(local("2026-06-21 13:00"))
    cos_z = math.cos(math.radians(c.sun.apparent_zenith))
    sunny = c.dhi + c.dni_sun * cos_z
    shaded = c.dhi
    assert 0.5 * sunny + 0.5 * shaded == pytest.approx(c.ghi_clear * (1 - 0.75 * 0.5 ** 3.4), rel=0.01)
    assert sunny > c.ghi_clear                      # "cloud enhancement" in the gaps


def test_reset_puts_every_slider_back_to_auto():
    from dream_city.weather.live_weather import SLIDERS, WeatherControls
    controls = WeatherControls()
    for name in SLIDERS:
        controls.set(name, 70)
    assert not controls.all_auto
    controls.reset()
    assert controls.all_auto and all(controls.is_auto(name) for name in SLIDERS)
