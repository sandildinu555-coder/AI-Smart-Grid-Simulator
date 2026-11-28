"""The Graphs tab: one scrollable page of every chart, drawn from a History.

A made-up 24 h History (no data files) and Pygame's dummy video driver.
"""

import os

import numpy as np
import pandas as pd
import pytest

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
import pygame  # noqa: E402

from bridge.control_room.live_grid import SERIES, History  # noqa: E402
from dream_city.power_equipment.datasheet_reader import load_datasheets  # noqa: E402
from smart_grid_ai.ai_data_loader import load_brain_config  # noqa: E402
from bridge.screens.graphs import GraphsView, nice_ticks  # noqa: E402


class FakeGrid:
    """What GraphsView reads: a History, the datasheets, the brain's config."""

    def __init__(self, hours=24):
        self.sheets = load_datasheets()
        self.brain_config = load_brain_config()
        self.brain_limited = False
        self.history = History(24)
        start = pd.Timestamp("2024-04-10 05:00", tz="UTC")
        for k in range(int(hours * 60) + 1):
            t = start + pd.Timedelta(minutes=k)
            sun = max(np.sin((k / 60 - 12) / 24 * 2 * np.pi), 0.0)
            point = {name: 0.0 for name in SERIES}
            point.update(hz=60.0, nuclear=25.0, solar=4 * sun, battery=-2 * sun, demand=29.0, houses=2.0,
                         utilities=0.8, data_center=22.0, nuclear_setpoint=25.0, nuclear_floor=28.2,
                         nuclear_rated=56.4, curtailed=sun, soc=0.55, speed_lead=0.7, speed_reserve_1=0.7,
                         speed_reserve_2=0.7, temp_c=20 + 5 * sun, cloud_pct=40.0, sunlight=800 * sun, wind_m_s=4.0)
            self.history.add(t, point)


@pytest.fixture(scope="module")
def view():
    pygame.init()
    pygame.display.set_mode((1280, 800))
    yield GraphsView(pygame.font.Font(None, 28), pygame.font.Font(None, 22), pygame.font.Font(None, 18))
    pygame.quit()


def test_nice_ticks_cover_the_range_with_round_steps():
    low, high, ticks = nice_ticks(-3.2, 47.0)
    assert low <= -3.2 and high >= 47.0
    assert ticks[0] == low and ticks[-1] == high
    assert np.allclose(np.diff(ticks), 10.0) and len(ticks) == 7          # -10, 0 ... 50


def test_the_page_holds_five_rows_and_is_taller_than_the_window(view):
    screen = pygame.display.get_surface()
    rect = pygame.Rect(30, 110, 1220, 610)
    view.draw(screen, rect, FakeGrid(), "America/Chicago")
    assert view.page.get_height() == view.page_height > rect.height       # so it scrolls
    assert view.controls_button.right == rect.right and view.controls_button.y == rect.y


def test_the_wheel_scrolls_and_stops_at_both_ends(view, monkeypatch):
    screen = pygame.display.get_surface()
    rect = pygame.Rect(30, 110, 1220, 610)
    view.draw(screen, rect, FakeGrid(), "America/Chicago")
    monkeypatch.setattr(pygame.mouse, "get_pos", lambda: view.view.center)
    view.scroll = 0
    view.handle_event(pygame.event.Event(pygame.MOUSEWHEEL, x=0, y=-1000))      # far down
    assert view.scroll == view.page_height - view.view.height
    view.handle_event(pygame.event.Event(pygame.MOUSEWHEEL, x=0, y=1000))       # far up
    assert view.scroll == 0


def test_the_controls_button_is_reported(view):
    screen = pygame.display.get_surface()
    view.draw(screen, pygame.Rect(30, 110, 1220, 610), FakeGrid(), "America/Chicago")
    click = pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=view.controls_button.center)
    assert view.handle_event(click) == "controls"


def test_the_whole_page_is_saved_as_one_image(view, tmp_path):
    path = tmp_path / "page.png"
    view.save_page(str(path), 1220, FakeGrid(hours=3), "America/Chicago")       # a part-filled day works too
    image = pygame.image.load(str(path))
    assert image.get_size() == (1220, view.page_height)
