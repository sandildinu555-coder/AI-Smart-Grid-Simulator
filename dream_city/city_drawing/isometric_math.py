"""Isometric projection maths: tile grid <-> isometric pixels.

"Screen" here means isometric pixel space BEFORE the camera.
The full path from a tile to the window is:

    tile (col, row) --grid_to_screen--> iso pixels --camera.world_to_screen--> window

Conventions (see docs/decisions.md):
- Tiles are TILE_WIDTH x TILE_HEIGHT diamonds. 64 x 48 tilts the map's
  edges to about 37 degrees, like dream_city/city_drawing/reference_city.png (classic 2:1
  tiles, 64 x 32, give 27 degrees). Change the angle here, nowhere else.
- grid_to_screen returns the diamond's TOP corner, not its center.
- screen_to_grid uses math.floor, so points off the map give negative or
  too-large tiles instead of snapping onto tile 0.

No Pygame in this file: it is pure maths, so it is easy to test.
"""

import math

TILE_WIDTH = 64
TILE_HEIGHT = 48

HALF_WIDTH = TILE_WIDTH // 2    # 32: x step for +1 col (right) or +1 row (left)
HALF_HEIGHT = TILE_HEIGHT // 2  # 24: y step for +1 col or +1 row (both go down)

# How squashed a ground circle looks: its on-screen height / width.
ELLIPSE_RATIO = HALF_HEIGHT / HALF_WIDTH


def grid_to_screen(col, row):
    """Return (x, y): the TOP corner of tile (col, row) in iso pixels.

    Fractional tiles are allowed: (2.5, 3.5) is the center of tile (2, 3).
    """
    screen_x = (col - row) * HALF_WIDTH
    screen_y = (col + row) * HALF_HEIGHT
    return screen_x, screen_y


def screen_to_grid(x, y):
    """Return (col, row) of the tile whose diamond contains iso point (x, y).

    The result may be off the map (negative, or >= map size);
    deciding that is is_on_map's job, not this function's.
    """
    # Undo the projection. From the two formulas above:
    #   x / HALF_WIDTH  = col - row
    #   y / HALF_HEIGHT = col + row
    # Adding them gives 2*col, subtracting gives 2*row.
    a = x / HALF_WIDTH
    b = y / HALF_HEIGHT

    col = (b + a) / 2
    row = (b - a) / 2

    # Round DOWN, not toward zero: int(-0.3) == 0 would put a click
    # just off the map onto tile 0; math.floor(-0.3) == -1 keeps it off.
    return math.floor(col), math.floor(row)


def tile_corners(col, row):
    """Return the diamond's 4 corners in iso pixels: top, right, bottom, left.

    The drawing code passes these straight to pygame.draw.polygon.
    The top corner IS grid_to_screen(col, row): that is the convention.
    """
    top_x, top_y = grid_to_screen(col, row)

    return [
        (top_x, top_y),                                # top
        (top_x + HALF_WIDTH, top_y + HALF_HEIGHT),     # right
        (top_x, top_y + TILE_HEIGHT),                  # bottom
        (top_x - HALF_WIDTH, top_y + HALF_HEIGHT),     # left
    ]


def is_on_map(col, row, cols, rows):
    """True if tile (col, row) lies inside a map of cols x rows tiles."""
    return 0 <= col < cols and 0 <= row < rows
