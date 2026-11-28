"""Shared colours for the city view.

The look of each building type lives in dream_city/city_drawing/building_art.py.
"""

from functools import lru_cache


# Ground and scenery
GRASS = (104, 172, 100)
GRASS_EDGE = (88, 150, 86)
ROAD = (74, 70, 104)
BASE_LEFT = (82, 62, 140)      # the map's slab, left face
BASE_RIGHT = (62, 46, 112)     # the map's slab, right face
TREE_CROWN = (60, 150, 70)
TREE_TRUNK = (110, 80, 60)

# Power lines
LINE_GLOW = (0, 150, 200)
LINE_CORE = (150, 240, 255)

# Labels and selection
LABEL_BG = (30, 22, 60)
LABEL_BORDER = (190, 150, 255)
LABEL_TEXT = (240, 240, 255)
SELECTION = (255, 220, 90)


@lru_cache(maxsize=4096)
def shade(colour, factor):
    """Darker (factor < 1) or lighter (factor > 1) version of a colour.

    Cached: the same few colours are shaded thousands of times per frame.
    """
    return tuple(max(0, min(255, round(channel * factor))) for channel in colour)
