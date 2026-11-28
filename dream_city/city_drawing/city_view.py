"""Draws a City in isometric view with Pygame, lit for the time of day.

Three coordinate spaces, converted in this order:

    tile (col, row)  --iso.grid_to_screen + offset-->  world pixels  --camera-->  window pixels

"World pixels" are iso pixels shifted so the whole map sits at positive
coordinates, because the Camera expects a world from (0, 0) to (width, height).

Compass: +col = east, +row = south, so north is up-right on screen.

Draw order (painter's algorithm: back to front, later things cover earlier):
    1. sky behind the map (day blue, sunset orange, night with stars)
    2. ground slab, grass, building lots, roads
    3. shadows of buildings and trees, on the ground
    4. power lines, street-lamp glow
    5. buildings, trees and lamp posts, sorted by depth
    6. labels, then the selection outline
"""

import math
import random

import pygame

from dream_city.city_drawing import colours
from dream_city.city_drawing.building_art import ART, LIGHT_KIND, PAD, TOP_HEIGHT
from dream_city.city_drawing.isometric_math import ELLIPSE_RATIO, HALF_HEIGHT, HALF_WIDTH, grid_to_screen, screen_to_grid, tile_corners
from dream_city.city_drawing.day_night_lighting import daylight
from dream_city.city_drawing.painter import Painter
from dream_city.city_drawing.colours import shade

PADDING = 40          # empty world pixels around the map
HEADROOM = 60         # space above the map's top corner for tall buildings and labels
BASE_THICKNESS = 24   # the slab under the map, px at zoom 1

FALLBACK_COLOUR = (180, 180, 180)   # building types with no design yet
FALLBACK_HEIGHT = 48

SHADOW_COLOUR = (18, 22, 44)
SHADOW_KEY = (255, 0, 255)          # "transparent" colour for the shadow layer

TREE_SCALE = 1.6                    # trees are drawn 1.6x the zoom
TREE_CROWN_HEIGHT = 14 * TREE_SCALE # px at zoom 1
TREE_CROWN_RADIUS = 8 * TREE_SCALE

LAMP_HEIGHT = 18                    # px at zoom 1
LAMP_LIGHT = (255, 232, 170)


def convex_hull(points):
    """Smallest convex polygon around the points (Andrew's monotone chain)."""
    pts = sorted(set(points))
    if len(pts) <= 2:
        return pts

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower, upper = [], []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return lower[:-1] + upper[:-1]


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
        self.lamps = self._place_lamps()
        self.stars = self._place_stars()

        # Last drawn picture of the city, and the camera + light it was drawn for.
        self._cache = None
        self._cache_key = None
        self._glow_cache = {}
        self._sky_cache = {}
        self._casters = None      # solid shapes for shadows, collected once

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
    # Scenery (placed once, the same every run)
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

    def _place_lamps(self):
        """A street lamp on every third road tile, at the tile's corner."""
        return [(col + 0.18, row + 0.18)
                for col, row in sorted(self.city.road_tiles) if (col + row) % 3 == 0]

    @staticmethod
    def _place_stars(count=160):
        rng = random.Random(42)
        return [(rng.random(), rng.random(), rng.uniform(0.35, 1.0)) for _ in range(count)]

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

    def draw(self, screen, camera, lighting=None, selected=None):
        lighting = lighting or daylight()
        previous_clip = screen.get_clip()
        screen.set_clip(camera.viewport)

        # Redrawing every shape takes ~20 ms, so reuse the last picture until
        # the camera moves or the light changes visibly (lighting.key).
        key = (camera.zoom, camera.x, camera.y, tuple(camera.viewport), lighting.key)

        if key == self._cache_key:
            screen.blit(self._cache, camera.viewport)
        else:
            self._draw_city(screen, camera, lighting)
            self._cache = screen.subsurface(camera.viewport).copy()
            self._cache_key = key

        if selected is not None:
            self._draw_selection(screen, camera, selected)

        screen.set_clip(previous_clip)

    def _draw_city(self, screen, camera, lighting):
        painter = Painter(screen, self, camera, lighting)

        self._draw_sky(screen, camera, lighting)
        self._draw_ground(screen, camera, painter)
        self._draw_pads(camera, painter)
        self._draw_roads(screen, camera, painter)
        self._draw_shadows(screen, camera, lighting)
        self._draw_power_lines(screen, camera)
        if lighting.street_lights_on:
            self._draw_lamp_glow(screen, camera)

        # Buildings, trees and lamp posts, back to front. The depth of a thing
        # is col + row of its front-most point: bigger = closer to the viewer.
        things = []
        for building in self.city.buildings:
            depth = (building.col + building.width) + (building.row + building.depth)
            things.append((depth, 0, building))
        for tree in self.trees:
            things.append((tree[0] + tree[1] + 0.3, 1, tree))
        for lamp in self.lamps:
            things.append((lamp[0] + lamp[1] + 0.1, 2, lamp))
        things.sort(key=lambda item: (item[0], item[1]))

        for _, kind, thing in things:
            if kind == 0:
                if self._on_screen(camera, thing):
                    painter.begin(thing, LIGHT_KIND.get(thing.type_name))
                    self._draw_building(painter, thing)
            elif kind == 1:
                self._draw_tree(screen, camera, painter, *thing)
            else:
                self._draw_lamp(screen, camera, painter, lighting, *thing)

        self._draw_labels(screen, camera)

    # ------------------------------------------------------------------
    # Sky, ground, roads, lines
    # ------------------------------------------------------------------

    def _draw_sky(self, screen, camera, lighting):
        """Vertical colour gradient behind the map, plus stars at night."""
        view = camera.viewport
        top = tuple(int(c) for c in lighting.sky_top)
        bottom = tuple(int(c) for c in lighting.sky_bottom)
        key = (top, bottom, view.size)

        gradient = self._sky_cache.get(key)
        if gradient is None:
            strip = pygame.Surface((1, 64))
            for y in range(64):
                t = y / 63
                strip.set_at((0, y), [int(a + (b - a) * t) for a, b in zip(top, bottom)])
            gradient = pygame.transform.smoothscale(strip, view.size)
            self._sky_cache = {key: gradient}
        screen.blit(gradient, view)

        if lighting.star_alpha > 0.02:
            for fx, fy, brightness in self.stars:
                level = int(255 * brightness * lighting.star_alpha)
                screen.set_at((int(view.x + fx * view.width), int(view.y + fy * view.height)),
                              (level, level, min(255, level + 20)))

    def _draw_ground(self, screen, camera, painter):
        cols, rows = self.city.cols, self.city.rows

        top = self._point(camera, 0, 0)
        right = self._point(camera, cols, 0)
        bottom = self._point(camera, cols, rows)
        left = self._point(camera, 0, rows)

        # The slab the city sits on: two visible side faces below the grass.
        drop = BASE_THICKNESS * camera.zoom

        def down(p):
            return p[0], p[1] + drop

        pygame.draw.polygon(screen, painter.lit(colours.BASE_LEFT, "left"), [left, bottom, down(bottom), down(left)])
        pygame.draw.polygon(screen, painter.lit(colours.BASE_RIGHT, "right"), [bottom, right, down(right), down(bottom)])

        pygame.draw.polygon(screen, painter.lit(colours.GRASS, "roof"), [top, right, bottom, left])
        pygame.draw.polygon(screen, painter.lit(colours.GRASS_EDGE, "roof"), [top, right, bottom, left], 2)

    def _draw_pads(self, camera, painter):
        """The lot under each building (drawn before shadows, so shadows fall on it)."""
        for building in self.city.buildings:
            colour = PAD.get(building.type_name, colours.GRASS_EDGE)
            c, r = building.col, building.row
            painter.flat(colour, c, r, c + building.width, r + building.depth)

    def _tile_polygon(self, camera, col, row):
        """The 4 window-pixel corners of a tile. Corner 0 is the formula's top corner."""
        return [
            camera.world_to_screen((x + self.offset_x, y + self.offset_y))
            for x, y in tile_corners(col, row)
        ]

    def _draw_roads(self, screen, camera, painter):
        colour = painter.lit(colours.ROAD, "road")
        for col, row in self.city.road_tiles:
            pygame.draw.polygon(screen, colour, self._tile_polygon(camera, col, row))

    def _draw_power_lines(self, screen, camera):
        glow_width = max(3, round(7 * camera.zoom))
        core_width = max(1, round(2 * camera.zoom))

        for path in self._line_paths():
            points = [self._point(camera, col, row) for col, row in path]

            # A wide dim line under a thin bright one looks like a glow.
            pygame.draw.lines(screen, colours.LINE_GLOW, False, points, glow_width)
            for point in points:
                pygame.draw.circle(screen, colours.LINE_GLOW, point, glow_width / 2)

            pygame.draw.lines(screen, colours.LINE_CORE, False, points, core_width)

    # ------------------------------------------------------------------
    # Shadows
    # ------------------------------------------------------------------

    def _draw_shadows(self, screen, camera, lighting):
        """Every building and tree throws a shadow away from the sun.

        A point at height h (px) lands on the ground at
            (col, row) + h * lighting.shadow_per_px
        so a box's shadow is the outline (convex hull) of its footprint and
        its roof corners pushed along that direction.
        """
        if lighting.shadow_alpha <= 0:
            return

        view = camera.viewport
        layer = pygame.Surface(view.size)
        layer.fill(SHADOW_KEY)
        dc, dr = lighting.shadow_per_px
        ox, oy = view.x, view.y

        def ground(c, r, h):
            x, y = self._point(camera, c + dc * h, r + dr * h)
            return x - ox, y - oy

        reach = max(TOP_HEIGHT.values()) * math.hypot(dc, dr) + 1
        for building, casters in self._shadow_casters(screen, camera, lighting):
            if not self._on_screen(camera, building, margin_tiles=reach):
                continue
            for caster in casters:
                points = self._caster_points(caster, ground)
                if len(points) >= 3:
                    pygame.draw.polygon(layer, SHADOW_COLOUR, convex_hull(points))

        # Trees: a round crown shadow at the end of a trunk shadow.
        z = camera.zoom * TREE_SCALE
        for col, row in self.trees:
            base = ground(col, row, 0)
            crown = ground(col, row, TREE_CROWN_HEIGHT)
            pygame.draw.line(layer, SHADOW_COLOUR, base, crown, max(1, round(2 * z)))
            rx = 8 * z
            pygame.draw.ellipse(layer, SHADOW_COLOUR,
                                pygame.Rect(crown[0] - rx, crown[1] - rx * ELLIPSE_RATIO,
                                            2 * rx, 2 * rx * ELLIPSE_RATIO))

        # Shadows only fall on the ground: erase everything outside the map's
        # diamond (four big polygons, one beyond each edge of the diamond).
        cols, rows = self.city.cols, self.city.rows
        top, right = self._point(camera, 0, 0), self._point(camera, cols, 0)
        bottom, left = self._point(camera, cols, rows), self._point(camera, 0, rows)
        top, right, bottom, left = [(x - ox, y - oy) for x, y in (top, right, bottom, left)]
        # Keep the corner points near the layer: pygame fills every scan line
        # of a polygon, so huge coordinates would cost tens of milliseconds.
        lo_x, lo_y = min(-2, left[0]), min(-2, top[1])
        hi_x, hi_y = max(view.width + 2, right[0]), max(view.height + 2, bottom[1])
        for region in (
            [left, top, (top[0], lo_y), (lo_x, lo_y), (lo_x, left[1])],
            [top, right, (hi_x, right[1]), (hi_x, lo_y), (top[0], lo_y)],
            [right, bottom, (bottom[0], hi_y), (hi_x, hi_y), (hi_x, right[1])],
            [bottom, left, (lo_x, left[1]), (lo_x, hi_y), (bottom[0], hi_y)],
        ):
            pygame.draw.polygon(layer, SHADOW_KEY, region)

        layer.set_colorkey(SHADOW_KEY)
        layer.set_alpha(lighting.shadow_alpha)
        screen.blit(layer, view)

    def _shadow_casters(self, screen, camera, lighting):
        """The solid shapes of every building, collected once.

        Buildings never change shape, so we run each design in "shadow mode"
        a single time and keep the boxes / cylinders / roofs it reports.
        """
        if self._casters is None:
            self._casters = []
            for building in self.city.buildings:
                draw = ART.get(building.type_name)
                if draw is None:
                    continue
                recorder = Painter(screen, self, camera, lighting, shadow_mode=True)
                draw(recorder, building)
                self._casters.append((building, recorder.casters))
        return self._casters

    @staticmethod
    def _caster_points(caster, ground):
        kind = caster[0]

        if kind == "box":
            _, c0, r0, c1, r1, h0, h1 = caster
            corners = ((c0, r0), (c1, r0), (c1, r1), (c0, r1))
            return [ground(c, r, h) for c, r in corners for h in (h0, h1)]

        if kind == "cyl":
            _, cc, cr, radius, h0, h1 = caster
            ring = [(cc + radius * math.cos(a), cr + radius * math.sin(a))
                    for a in (i * math.pi / 6 for i in range(12))]
            return [ground(c, r, h) for c, r in ring for h in (h0, h1)]

        if kind == "gable":
            _, c0, r0, c1, r1, eave, ridge, along = caster
            points = [ground(c, r, eave) for c, r in ((c0, r0), (c1, r0), (c1, r1), (c0, r1))]
            if along == "col":
                mid = (r0 + r1) / 2
                points += [ground(c0, mid, ridge), ground(c1, mid, ridge)]
            else:
                mid = (c0 + c1) / 2
                points += [ground(mid, r0, ridge), ground(mid, r1, ridge)]
            return points

        return []

    # ------------------------------------------------------------------
    # Street lamps
    # ------------------------------------------------------------------

    def _glow_sprite(self, radius):
        """A soft round glow (bright centre, dark edge) for additive blending."""
        radius = max(2, int(radius))
        sprite = self._glow_cache.get(radius)
        if sprite is None:
            height = max(2, int(radius * ELLIPSE_RATIO))
            sprite = pygame.Surface((2 * radius, 2 * height))
            for step in range(12, 0, -1):
                t = step / 12
                level = (1 - t) ** 1.5
                colour = tuple(int(c * 0.55 * level) for c in LAMP_LIGHT)
                pygame.draw.ellipse(sprite, colour,
                                    pygame.Rect(radius * (1 - t), height * (1 - t), 2 * radius * t, 2 * height * t))
            self._glow_cache[radius] = sprite
        return sprite

    def _draw_lamp_glow(self, screen, camera):
        sprite = self._glow_sprite(0.9 * HALF_WIDTH * camera.zoom)
        w, h = sprite.get_size()
        for col, row in self.lamps:
            x, y = self._point(camera, col, row)
            if camera.viewport.collidepoint(x, y):
                screen.blit(sprite, (x - w / 2, y - h / 2), special_flags=pygame.BLEND_ADD)

    def _draw_lamp(self, screen, camera, painter, lighting, col, row):
        base = self._point(camera, col, row)
        if not camera.viewport.inflate(40, 80).collidepoint(base):
            return
        head = self._point(camera, col, row, LAMP_HEIGHT)
        pygame.draw.line(screen, painter.lit((70, 72, 86), "left"), base, head, max(1, round(2 * camera.zoom)))
        colour = LAMP_LIGHT if lighting.street_lights_on else painter.lit((200, 200, 210), "roof")
        pygame.draw.circle(screen, colour, head, max(1.5, 2.5 * camera.zoom))

    # ------------------------------------------------------------------
    # Buildings and trees
    # ------------------------------------------------------------------

    def _draw_building(self, painter, building):
        """Draw one building with its design from dream_city/city_drawing/building_art.py."""
        draw = ART.get(building.type_name)

        if draw is not None:
            draw(painter, building)
        else:
            # No design yet: a plain grey box, so new types still show up.
            c, r = building.col, building.row
            painter.box(c + 0.15, r + 0.15, c + building.width - 0.15, r + building.depth - 0.15,
                        0, FALLBACK_HEIGHT, FALLBACK_COLOUR)

    def _screen_box(self, camera, building, margin_tiles=0.0):
        """Window-pixel rectangle that holds the whole building (ground to top)."""
        c0, r0 = building.col - margin_tiles, building.row - margin_tiles
        c1, r1 = building.col + building.width + margin_tiles, building.row + building.depth + margin_tiles
        top = self._top_height(building)

        points = [self._point(camera, c, r, h)
                  for c, r in ((c0, r0), (c1, r0), (c1, r1), (c0, r1))
                  for h in (0, top)]
        xs = [x for x, _ in points]
        ys = [y for _, y in points]
        return pygame.Rect(min(xs), min(ys), max(xs) - min(xs) + 1, max(ys) - min(ys) + 1)

    def _on_screen(self, camera, building, margin_tiles=0.0):
        """Skip drawing buildings that are completely outside the map window."""
        return self._screen_box(camera, building, margin_tiles).colliderect(camera.viewport)

    def _draw_tree(self, screen, camera, painter, col, row):
        z = camera.zoom * TREE_SCALE
        x, y = self._point(camera, col, row)

        pygame.draw.line(screen, painter.lit(colours.TREE_TRUNK, "left"), (x, y), (x, y - 8 * z), max(1, round(3 * z)))
        pygame.draw.circle(screen, painter.lit(colours.TREE_CROWN, "left"), (x, y - 14 * z), 8 * z)
        pygame.draw.circle(screen, painter.lit(shade(colours.TREE_CROWN, 1.25), "roof"),
                           (x - 2.5 * z, y - 16.5 * z), 4 * z)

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

            text = self.label_font.render(building.name, True, colours.LABEL_TEXT)
            box = text.get_rect(midbottom=(anchor_x, anchor_y - 18)).inflate(12, 6)

            pygame.draw.line(screen, colours.LABEL_BORDER, (anchor_x, box.bottom), (anchor_x, anchor_y), 1)
            pygame.draw.rect(screen, colours.LABEL_BG, box, border_radius=6)
            pygame.draw.rect(screen, colours.LABEL_BORDER, box, 1, border_radius=6)
            screen.blit(text, text.get_rect(center=box.center))

    def _draw_selection(self, screen, camera, building):
        """A yellow wireframe box around the selected building."""
        c0, r0 = building.col, building.row
        c1, r1 = c0 + building.width, r0 + building.depth
        h = self._top_height(building)

        ground = [self._point(camera, c, r) for c, r in ((c0, r0), (c1, r0), (c1, r1), (c0, r1))]
        roof = [self._point(camera, c, r, h) for c, r in ((c0, r0), (c1, r0), (c1, r1), (c0, r1))]

        pygame.draw.polygon(screen, colours.SELECTION, ground, 3)
        pygame.draw.polygon(screen, colours.SELECTION, roof, 2)

        for index in (1, 2, 3):   # the three vertical edges the viewer can see
            pygame.draw.line(screen, colours.SELECTION, ground[index], roof[index], 2)
