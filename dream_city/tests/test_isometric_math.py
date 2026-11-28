"""Tests for dream_city/city_drawing/isometric_math.py: the isometric projection and its inverse."""

import pytest

from dream_city.city_drawing.isometric_math import (
    HALF_HEIGHT,
    HALF_WIDTH,
    TILE_HEIGHT,
    grid_to_screen,
    is_on_map,
    screen_to_grid,
    tile_corners,
)

MAP_COLS = 30   # same size as dream_city/settings/city.yaml
MAP_ROWS = 30

# Includes negative tiles: they are off the map, but the maths must still be
# right there, and that is exactly where int() and math.floor() disagree.
SAMPLE_TILES = [(0, 0), (1, 0), (0, 1), (3, 2), (7, 7), (29, 29), (-1, 2), (-3, -2)]


# ---------------------------------------------------------------
# grid_to_screen: tile -> top corner of its diamond
# ---------------------------------------------------------------

def test_origin_tile_top_corner_is_at_zero():
    assert grid_to_screen(0, 0) == (0, 0)


def test_one_column_steps_down_right():
    assert grid_to_screen(1, 0) == (HALF_WIDTH, HALF_HEIGHT)


def test_one_row_steps_down_left():
    assert grid_to_screen(0, 1) == (-HALF_WIDTH, HALF_HEIGHT)


def test_known_tile():
    # Tile (3, 2): x = (3 - 2) * 32 = 32, y = (3 + 2) * 24 = 120.
    assert grid_to_screen(3, 2) == (32, 120)


# ---------------------------------------------------------------
# screen_to_grid: iso point -> the tile whose diamond contains it
# ---------------------------------------------------------------

@pytest.mark.parametrize("col, row", SAMPLE_TILES)
def test_round_trip_from_top_corner(col, row):
    assert screen_to_grid(*grid_to_screen(col, row)) == (col, row)


@pytest.mark.parametrize("col, row", SAMPLE_TILES)
def test_points_inside_the_diamond_belong_to_its_tile(col, row):
    x, y = grid_to_screen(col, row)

    inside_points = {
        "center": (x, y + HALF_HEIGHT),
        "just below top": (x, y + 1),
        "just left of right": (x + HALF_WIDTH - 1, y + HALF_HEIGHT),
        "just above bottom": (x, y + TILE_HEIGHT - 1),
        "just right of left": (x - HALF_WIDTH + 1, y + HALF_HEIGHT),
    }

    for name, point in inside_points.items():
        assert screen_to_grid(*point) == (col, row), name


def test_returns_ints_even_for_float_input():
    # The camera hands us floats, but tile indices must be ints.
    col, row = screen_to_grid(10.7, 50.2)

    assert isinstance(col, int)
    assert isinstance(row, int)


# ---------------------------------------------------------------
# Clicks just outside the map (the reason we use math.floor)
# ---------------------------------------------------------------

def test_click_just_above_the_map_is_off_the_map():
    # One pixel above the top corner of tile (0, 0).
    # Fractional col and row are both slightly negative (-1/48).
    # int() would truncate to (0, 0) and select a tile; floor gives (-1, -1).
    col, row = screen_to_grid(0, -1)

    assert (col, row) == (-1, -1)
    assert not is_on_map(col, row, MAP_COLS, MAP_ROWS)


def test_click_just_left_of_the_map_is_off_the_map():
    # One pixel left of tile (0, 2)'s left corner, which is on the map's left edge.
    # Fractional col is slightly negative: int() would give 0 (on the map), floor gives -1.
    x, y = tile_corners(0, 2)[3]
    col, row = screen_to_grid(x - 1, y)

    assert col == -1
    assert not is_on_map(col, row, MAP_COLS, MAP_ROWS)


def test_click_just_past_the_far_edge_is_off_the_map():
    # One pixel right of the last column's right corner.
    x, y = tile_corners(MAP_COLS - 1, 0)[1]
    col, row = screen_to_grid(x + 1, y)

    assert not is_on_map(col, row, MAP_COLS, MAP_ROWS)


# ---------------------------------------------------------------
# Drawing convention: the formula's point is the diamond's TOP corner
# ---------------------------------------------------------------

def test_formula_point_is_the_top_corner_not_the_center():
    corners = tile_corners(3, 2)
    top = corners[0]

    assert top == grid_to_screen(3, 2)
    assert top[1] == min(y for _, y in corners)  # nothing is higher on screen


def test_tile_corners_make_a_64_by_48_diamond():
    top, right, bottom, left = tile_corners(0, 0)

    assert (top, right, bottom, left) == ((0, 0), (32, 24), (0, 48), (-32, 24))


# ---------------------------------------------------------------
# is_on_map
# ---------------------------------------------------------------

@pytest.mark.parametrize(
    "col, row, expected",
    [
        (0, 0, True),
        (MAP_COLS - 1, MAP_ROWS - 1, True),   # last tile
        (-1, 0, False),
        (0, -1, False),
        (MAP_COLS, 0, False),                 # one past the last col
        (0, MAP_ROWS, False),                 # one past the last row
    ],
)
def test_is_on_map(col, row, expected):
    assert is_on_map(col, row, MAP_COLS, MAP_ROWS) is expected
