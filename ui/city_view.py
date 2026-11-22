"""Draws a City in isometric view with Pygame.

Three coordinate spaces, converted in this order:

    tile (col, row)  --iso.grid_to_screen + offset-->  world pixels  --camera-->  window pixels

"World pixels" are iso pixels shifted so the whole map sits at positive
coordinates, because the Camera expects a world from (0, 0) to (width, height).

Draw order (painter's algorithm: back to front, later things cover earlier):
    1. ground slab and grass      4. buildings and trees, sorted by depth
    2. roads                      5. labels
    3. power lines (on the ground) 6. selection outline
"""

import math
import random

import pygame

from ui import styles
from ui.building_art import ART, TOP_HEIGHT
from ui.iso import HALF_HEIGHT, HALF_WIDTH, grid_to_screen, screen_to_grid, tile_corners
from ui.painter import Painter
from ui.styles import shade

PADDING = 40          # empty world pixels around the map
HEADROOM = 60         # space above the map's top corner for tall buildings and labels
BASE_THICKNESS = 24   # the slab under the map, px at zoom 1

FALLBACK_COLOUR = (180, 180, 180)   # building types with no design yet
FALLBACK_HEIGHT = 48


class CityView:
    def __init__(self, city, label_font):
        self.city = city
        self.label_font = label_font

        # In iso pixels the map spans x from -rows*HALF_WIDTH (left corner)
        # to +cols*HALF_WIDTH (right corner), and y from 0 to (cols+rows)*HALF_HEIGHT.
        self.offset_x = city.rows * HALF_WIDTH + PADDING
        self.offset_y = HEADROOM + PADDING

        self.world_width = (city.cols + city.rows) * HALF_WIDTH + 2 * PADDING
        self.world_height = (
            (city.cols + city.rows) * HALF_HEIGHT
            + BASE_THICKNESS + HEADROOM + 2 * PADDING
        )

        self.trees = self._place_trees()

        # Last drawn picture of the city and the camera it was drawn for.
        self._cache = None
        self._cache_key = None

    # ==================================================================
    # Coordinates
    # ==================================================================

    def tile_to_world(self, col, row):
        x, y = grid_to_screen(col, row)
        return x + self.offset_x, y + self.offset_y

    def world_to_tile(self, world_position):
        x, y = world_position
        return screen_to_grid(x - self.offset_x, y - self.offset_y)

    def building_at(self, world_position):
        """The building whose footprint is under a world point, or None."""
        col, row = self.world_to_tile(world_position)

        if not self.city.is_on_map(col, row):
            return None

        return self.city.building_at(col, row)

    def _point(self, camera, col, row, lift=0.0):
        """Tile point -> window pixel, raised `lift` px (at zoom 1) off the ground.

        Same maths as camera.world_to_screen(self.tile_to_world(col, row)),
        written out in one line because it runs ~100,000 times per frame.
        """
        zoom = camera.zoom
        x = camera.viewport.x + ((col - row) * HALF_WIDTH + self.offset_x - camera.x) * zoom
        y = camera.viewport.y + ((col + row) * HALF_HEIGHT + self.offset_y - camera.y - lift) * zoom
        return x, y

    # ==================================================================
    # Scenery
    # ==================================================================

    def _place_trees(self):
        """Scatter trees on free grass. Same seed -> same trees every run."""
        decor = self.city.decor
        density = decor.get("tree_density", 0.0)
        rng = random.Random(decor.get("tree_seed", 0))

        taken = set(self.city.road_tiles) | self._power_line_tiles()
        for building in self.city.buildings:
            taken.update(building.tiles)

        trees = []
        for col in range(self.city.cols):
            for row in range(self.city.rows):
                if (col, row) in taken:
                    continue

                if rng.random() < density:
                    trees.append(
                        (col + rng.uniform(0.3, 0.7), row + rng.uniform(0.3, 0.7))
                    )

        return trees

    def _power_line_tiles(self):
        """Tiles that power lines cross, so trees don't hide the lines."""
        tiles = set()

        for path in self._line_paths():
            for (c0, r0), (c1, r1) in zip(path, path[1:]):
                steps = max(1, math.ceil(max(abs(c1 - c0), abs(r1 - r0)) * 4))

                for step in range(steps + 1):
                    t = step / steps
                    tiles.add(
                        (math.floor(c0 + (c1 - c0) * t), math.floor(r0 + (r1 - r0) * t))
                    )

        return tiles

    def _line_paths(self):
        """Each power line as an L in tile coordinates: col direction first, then row."""
        positions = self.city.network.positions
        paths = []

        for a, b in self.city.network.lines:
            (ca, ra), (cb, rb) = positions[a], positions[b]
            paths.append([(ca, ra), (cb, ra), (cb, rb)])

        return paths

    # ==================================================================
    # Drawing
    # ==================================================================

    def draw(self, screen, camera, selected=None):
        previous_clip = screen.get_clip()
        screen.set_clip(camera.viewport)

        # Nothing in the city moves yet, so if the camera hasn't moved since
        # last frame, reuse last frame's picture instead of redrawing ~40,000
        # shapes. (When the engine starts animating things, add its state to
        # this key so the picture refreshes.)
        key = (camera.zoom, camera.x, camera.y, tuple(camera.viewport))

        if key == self._cache_key:
            screen.blit(self._cache, camera.viewport)
        else:
            self._draw_city(screen, camera)
            self._cache = screen.subsurface(camera.viewport).copy()
            self._cache_key = key

        if selected is not None:
            self._draw_selection(screen, camera, selected)

        screen.set_clip(previous_clip)

    def _draw_city(self, screen, camera):
        self._draw_ground(screen, camera)
        self._draw_roads(screen, camera)
        self._draw_power_lines(screen, camera)

        # Buildings and trees, back to front. The depth of a thing is
        # col + row of its front-most point: bigger = closer to the viewer.
        things = []

        for building in self.city.buildings:
            depth = (building.col + building.width) + (building.row + building.depth)
            things.append((depth, 0, building))

        for tree in self.trees:
            things.append((tree[0] + tree[1] + 0.3, 1, tree))

        things.sort(key=lambda item: (item[0], item[1]))

        painter = Painter(screen, self, camera)

        for _, kind, thing in things:
            if kind == 0:
                if self._on_screen(camera, thing):
                    self._draw_building(painter, thing)
            else:
                self._draw_tree(screen, camera, *thing)

        self._draw_labels(screen, camera)

    # ------------------------------------------------------------------
    # Ground, roads, lines
    # ------------------------------------------------------------------

    def _draw_ground(self, screen, camera):
        cols, rows = self.city.cols, self.city.rows

        top = self._point(camera, 0, 0)
        right = self._point(camera, cols, 0)
        bottom = self._point(camera, cols, rows)
        left = self._point(camera, 0, rows)

        # The slab the city sits on: two visible side faces below the grass.
        drop = BASE_THICKNESS * camera.zoom

        def down(p):
            return p[0], p[1] + drop

        pygame.draw.polygon(screen, styles.BASE_LEFT, [left, bottom, down(bottom), down(left)])
        pygame.draw.polygon(screen, styles.BASE_RIGHT, [bottom, right, down(right), down(bottom)])

        pygame.draw.polygon(screen, styles.GRASS, [top, right, bottom, left])
        pygame.draw.polygon(screen, styles.GRASS_EDGE, [top, right, bottom, left], 2)

    def _tile_polygon(self, camera, col, row):
        """The 4 window-pixel corners of a tile. Corner 0 is the formula's top corner."""
        return [
            camera.world_to_screen((x + self.offset_x, y + self.offset_y))
            for x, y in tile_corners(col, row)
        ]

    def _draw_roads(self, screen, camera):
        for col, row in self.city.road_tiles:
            pygame.draw.polygon(screen, styles.ROAD, self._tile_polygon(camera, col, row))

    def _draw_power_lines(self, screen, camera):
        glow_width = max(3, round(7 * camera.zoom))
        core_width = max(1, round(2 * camera.zoom))

        for path in self._line_paths():
            points = [self._point(camera, col, row) for col, row in path]

            # A wide dim line under a thin bright one looks like a glow.
            pygame.draw.lines(screen, styles.LINE_GLOW, False, points, glow_width)
            for point in points:
                pygame.draw.circle(screen, styles.LINE_GLOW, point, glow_width / 2)

            pygame.draw.lines(screen, styles.LINE_CORE, False, points, core_width)

    # ------------------------------------------------------------------
    # Buildings
    # ------------------------------------------------------------------

    def _draw_building(self, painter, building):
        """Draw one building with its design from ui/building_art.py."""
        draw = ART.get(building.type_name)

        if draw is not None:
            draw(painter, building)
        else:
            # No design yet: a plain grey box, so new types still show up.
            c, r = building.col, building.row
            painter.flat(styles.GRASS_EDGE, c, r, c + building.width, r + building.depth)
            painter.box(c + 0.15, r + 0.15, c + building.width - 0.15, r + building.depth - 0.15,
                        0, FALLBACK_HEIGHT, FALLBACK_COLOUR)

    def _screen_box(self, camera, building):
        """Window-pixel rectangle that holds the whole building (ground to top)."""
        c0, r0 = building.col, building.row
        c1, r1 = c0 + building.width, r0 + building.depth
        top = self._top_height(building)

        points = [self._point(camera, c, r, h)
                  for c, r in ((c0, r0), (c1, r0), (c1, r1), (c0, r1))
                  for h in (0, top)]
        xs = [x for x, _ in points]
        ys = [y for _, y in points]
        return pygame.Rect(min(xs), min(ys), max(xs) - min(xs) + 1, max(ys) - min(ys) + 1)

    def _on_screen(self, camera, building):
        """Skip drawing buildings that are completely outside the map window."""
        return self._screen_box(camera, building).colliderect(camera.viewport)

    def _draw_tree(self, screen, camera, col, row):
        z = camera.zoom * 1.6   # trees scale with the taller buildings
        x, y = self._point(camera, col, row)

        pygame.draw.ellipse(screen, shade(styles.GRASS, 0.8), pygame.Rect(x - 7 * z, y - 4 * z, 14 * z, 8 * z))
        pygame.draw.line(screen, styles.TREE_TRUNK, (x, y), (x, y - 8 * z), max(1, round(3 * z)))
        pygame.draw.circle(screen, styles.TREE_CROWN, (x, y - 14 * z), 8 * z)
        pygame.draw.circle(screen, shade(styles.TREE_CROWN, 1.25), (x - 2.5 * z, y - 16.5 * z), 4 * z)

    # ------------------------------------------------------------------
    # Labels and selection
    # ------------------------------------------------------------------

    def _top_height(self, building):
        """Height of the highest part of a building, px at zoom 1."""
        return TOP_HEIGHT.get(building.type_name, FALLBACK_HEIGHT)

    def _draw_labels(self, screen, camera):
        show_homes = camera.zoom >= 1.2

        for building in self.city.buildings:
            if building.type_name == "house_tile" and not show_homes:
                continue

            if not self._on_screen(camera, building):
                continue

            col, row = building.center
            anchor_x, anchor_y = self._point(camera, col, row, self._top_height(building))

            text = self.label_font.render(building.name, True, styles.LABEL_TEXT)
            box = text.get_rect(midbottom=(anchor_x, anchor_y - 18)).inflate(12, 6)

            pygame.draw.line(screen, styles.LABEL_BORDER, (anchor_x, box.bottom), (anchor_x, anchor_y), 1)
            pygame.draw.rect(screen, styles.LABEL_BG, box, border_radius=6)
            pygame.draw.rect(screen, styles.LABEL_BORDER, box, 1, border_radius=6)
            screen.blit(text, text.get_rect(center=box.center))

    def _draw_selection(self, screen, camera, building):
        """A yellow wireframe box around the selected building."""
        c0, r0 = building.col, building.row
        c1, r1 = c0 + building.width, r0 + building.depth
        h = self._top_height(building)

        ground = [self._point(camera, c, r) for c, r in ((c0, r0), (c1, r0), (c1, r1), (c0, r1))]
        roof = [self._point(camera, c, r, h) for c, r in ((c0, r0), (c1, r0), (c1, r1), (c0, r1))]

        pygame.draw.polygon(screen, styles.SELECTION, ground, 3)
        pygame.draw.polygon(screen, styles.SELECTION, roof, 2)

        for index in (1, 2, 3):   # the three vertical edges the viewer can see
            pygame.draw.line(screen, styles.SELECTION, ground[index], roof[index], 2)
