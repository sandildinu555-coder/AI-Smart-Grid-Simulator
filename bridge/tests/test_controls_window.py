"""The CONTROLS window: only moved sliders become the what-if; RESET goes back to the real values.

No data files: the preview runs on a calm made-up base weather. Pygame's dummy video driver.
"""

import os
from datetime import datetime, timezone

import pytest

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
import pygame  # noqa: E402

from dream_city.time_and_sky.sun_and_moon import moon_state  # noqa: E402
from dream_city.town_map.city_layout import load_city  # noqa: E402
from dream_city.weather.live_weather import CalmWeather, LiveWeather  # noqa: E402
from dream_city.time_and_sky.town_location import load_site  # noqa: E402
from dream_city.time_and_sky.sunlight import SkyModel  # noqa: E402
from dream_city.city_drawing.city_view import CityView  # noqa: E402
from bridge.screens.controls_window import ControlsWindow  # noqa: E402

SITE = load_site()
NOON = datetime(2026, 7, 1, 18, 0, tzinfo=timezone.utc)          # 13:00 in Houston


@pytest.fixture(scope="module")
def window():
    pygame.init()
    pygame.display.set_mode((1280, 800))
    tiny = pygame.font.Font(None, 18)
    sky = SkyModel(SITE)
    yield ControlsWindow(pygame.font.Font(None, 28), pygame.font.Font(None, 22), tiny, CityView(load_city(), tiny), sky)
    pygame.quit()


def open_on_a_calm_day(window):
    base = CalmWeather(temp_c=30.0)
    real = LiveWeather(window.sky, base=base).step(NOON)
    window.open(real, base, NOON)
    return real


def click(pos):
    return pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=pos)


def test_it_opens_on_the_real_values_and_nothing_is_changed(window):
    open_on_a_calm_day(window)
    assert window.is_open and not window.chosen().changed


def test_only_the_moved_sliders_become_the_what_if(window):
    open_on_a_calm_day(window)
    track = window.track("cloud")
    window.handle_event(click((track.x + int(track.width * 0.8), track.centery)))
    window.handle_event(pygame.event.Event(pygame.MOUSEBUTTONUP, button=1, pos=(0, 0)))
    chosen = window.chosen()
    assert chosen.cloud_pct == pytest.approx(80.0, abs=1.0)
    assert chosen.temperature_c is None and chosen.rain_mm_h is None and chosen.snow_cm_h is None
    action = window.handle_event(click(window.apply_button.center))
    assert action[0] == "apply" and action[1] == chosen


def test_reset_to_real_values_puts_every_slider_back(window):
    open_on_a_calm_day(window)
    window.set_value("temperature", 38.0)
    window.set_value("snow", 2.0)
    assert window.handle_event(click(window.reset_button.center)) == "reset"
    assert not window.chosen().changed and window.positions == window.real


def test_the_temperature_carries_the_real_value_it_replaces(window):
    real = open_on_a_calm_day(window)
    window.set_value("temperature", real.air_temperature_c + 8.0)
    assert window.chosen().describe() == "temp +8.0 °C"


def test_sunlight_follows_the_clouds_in_the_preview(window):
    open_on_a_calm_day(window)
    clear = window.live.step(NOON).ghi
    window.set_value("cloud", 100.0)
    overcast = window.live.step(NOON).ghi
    assert clear > 800 and overcast < 0.3 * clear


def test_snow_on_a_hot_day_shows_a_warning_and_snow_in_the_cold_shows_white_ground(window):
    screen = pygame.display.get_surface()
    open_on_a_calm_day(window)
    window.set_value("snow", 3.0)                                 # at 30 C
    moon = moon_state(NOON, SITE)
    window.draw(screen, NOON, moon, 13.0, 0.016, False)
    assert window._snow_warning(window.conditions) == "At 30 °C, 100% of this snow falls as RAIN (snow needs ≤ 0 °C)"
    window.set_value("temperature", -3.0)
    window.draw(screen, NOON, moon, 13.0, 0.016, False)
    assert window._snow_warning(window.conditions) is None
    assert window.conditions.ground_snow_cover == 1.0 and window.conditions.snowfall_cm_h == pytest.approx(3.0)


def test_cancel_and_escape_close_without_a_what_if(window):
    open_on_a_calm_day(window)
    assert window.handle_event(click(window.cancel_button.center)) == "cancel"
    assert window.handle_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_ESCAPE)) == "cancel"
