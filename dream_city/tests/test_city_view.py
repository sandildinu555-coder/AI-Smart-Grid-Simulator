"""Tests for dream_city/city_drawing/city_view.py: clicks find the right building (no window needed)."""

import pytest

from dream_city.town_map.city_layout import load_city
from dream_city.city_drawing.city_view import CityView


@pytest.fixture(scope="module")
def view():
    # The label font is only used when drawing, so None is fine here.
    return CityView(load_city(), label_font=None)


def test_clicking_the_middle_of_each_building_selects_it(view):
    for building in view.city.buildings:
        world_point = view.tile_to_world(*building.center)
        assert view.building_at(world_point) is building, building.id


def test_clicking_a_road_selects_nothing(view):
    assert view.building_at(view.tile_to_world(7.5, 0.5)) is None


def test_clicking_outside_the_map_selects_nothing(view):
    # Just above the map's top corner, and far off in the corner of the world.
    assert view.building_at(view.tile_to_world(-0.01, -0.01)) is None
    assert view.building_at((0, 0)) is None


def test_whole_map_fits_inside_the_world(view):
    cols, rows = view.city.cols, view.city.rows

    for corner in [(0, 0), (cols, 0), (cols, rows), (0, rows)]:
        x, y = view.tile_to_world(*corner)
        assert 0 <= x <= view.world_width
        assert 0 <= y <= view.world_height


def test_city_draws_by_day_and_by_night(view):
    import os
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    import pygame
    from dream_city.city_drawing.camera import Camera
    from dream_city.city_drawing.day_night_lighting import Lighting

    pygame.init()
    view.label_font = pygame.font.Font(None, 18)
    screen = pygame.Surface((800, 600))
    camera = Camera(pygame.Rect(0, 0, 800, 600), view.world_width, view.world_height)

    def mean_brightness(light):
        view._cache_key = None
        view.draw(screen, camera, light)
        return float(pygame.surfarray.array3d(screen).mean())

    day = mean_brightness(Lighting(55, 200, ghi=850, dni=780, dhi=140, local_hour=14))
    night = mean_brightness(Lighting(-25, 330, ghi=0, dni=0, dhi=0, local_hour=22))
    assert night < day / 2


def test_trees_never_stand_on_roads_buildings_or_lines(view):
    blocked = set(view.city.road_tiles) | view._power_line_tiles()
    for building in view.city.buildings:
        blocked.update(building.tiles)

    for col, row in view.trees:
        assert (int(col), int(row)) not in blocked
