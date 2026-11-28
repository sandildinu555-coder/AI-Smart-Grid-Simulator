"""A small 3D drawing kit for the isometric city, lit by the sun and moon.

Every shape is described in TILE coordinates (col, row) plus a HEIGHT in
pixels at zoom 1. The Painter turns those into window pixels using the city
view and the camera, and colours them with the current Lighting, so building
designs never deal with the camera or the time of day.

Which sides of a building can you see? The viewer looks from the bottom of
the screen, so for a footprint from (c0, r0) to (c1, r1):
    - the LEFT wall is the face at row = r1 (it faces south, down-left),
    - the RIGHT wall is the face at col = c1 (it faces east, down-right),
    - the ROOF is the top, at the building's height.

Shapes like a lightning bolt are drawn in a "unit square" (u, v from 0 to 1,
u to the right, v up) and then mapped onto a wall or roof, so they tilt
correctly with the wall.

Two modes:
    draw    paint everything with light and shade
    shadow  draw nothing; just record the solid shapes ("casters") so the
            city view can work out the shadows they throw on the ground
"""

import math
import zlib

import pygame

from dream_city.city_drawing.isometric_math import ELLIPSE_RATIO, HALF_WIDTH

WARM_HOME = (255, 204, 118)      # lit window in a house
WARM_OFFICE = (246, 236, 188)    # lit window in an office, hospital, plant
DARK_FRAME = 0.55                # roof outline brightness


def window_is_lit(seed, call, i, j, share):
    """Same window, same answer every frame: a cheap repeatable 'random' number."""
    h = (seed * 73856093) ^ (call * 19349663) ^ (i * 83492791) ^ (j * 2654435761)
    h &= 0xFFFFFFFF
    h ^= h >> 13
    h = (h * 0x5BD1E995) & 0xFFFFFFFF
    h ^= h >> 15
    return h / 4294967296.0 < share


class Painter:
    def __init__(self, screen, view, camera, lighting, shadow_mode=False):
        self.screen = screen
        self.view = view
        self.camera = camera
        self.light = lighting
        self.zoom = camera.zoom
        self.shadow_mode = shadow_mode
        self.casters = []

        # Small details (windows, panels) are skipped when they would be specks.
        self.detail = camera.zoom >= 0.28

        self._lit = {}            # (colour, face) -> lit colour, for this frame
        self._seed = 0
        self._share = 0.0
        self._calls = 0
        self._window_glow = WARM_OFFICE

    # ------------------------------------------------------------------
    # Per building: which windows are lit
    # ------------------------------------------------------------------

    def begin(self, building, light_kind):
        self._seed = zlib.crc32(building.id.encode())
        self._share = self.light.lights_share(light_kind)
        self._calls = 0
        self._window_glow = WARM_HOME if light_kind == "home" else WARM_OFFICE

    # ------------------------------------------------------------------
    # Points, colours and plain polygons
    # ------------------------------------------------------------------

    def p(self, col, row, height=0.0):
        """Tile point at a height -> window pixel."""
        return self.view._point(self.camera, col, row, height)

    def px(self, value):
        """A size in pixels at zoom 1 -> pixels on screen now."""
        return value * self.zoom

    def lit(self, colour, face, snowy=True):
        """A colour as it looks on a surface facing `face` under the current
        light and weather (snow on upward faces, wet roads)."""
        key = (colour, face, snowy)
        result = self._lit.get(key)
        if result is None:
            base = self.light.surface_colour(colour, face, snowy)
            mult = self.light.face_mult[face]
            result = tuple(max(0, min(255, int(c * m))) for c, m in zip(base, mult))
            self._lit[key] = result
        return result

    def fill(self, colour, points, face="roof", width=0):
        """A painted surface, lit like the face it is on."""
        if not self.shadow_mode:
            pygame.draw.polygon(self.screen, self.lit(colour, face), points, width)

    def glow(self, colour, points):
        """Something that makes its own light (LEDs, lit windows): not darkened at night."""
        if not self.shadow_mode:
            pygame.draw.polygon(self.screen, colour, points)

    def sign(self, colour, points, face):
        """A sign: lit by the sun by day, glowing (backlit) after dark."""
        if self.light.darkness > 0.5:
            self.glow(colour, points)
        else:
            self.fill(colour, points, face)

    def line(self, colour, start, end, width=1, face="right"):
        if not self.shadow_mode:
            pygame.draw.line(self.screen, self.lit(colour, face), start, end,
                             max(1, round(width * self.zoom)))

    # ------------------------------------------------------------------
    # Flat things and walls
    # ------------------------------------------------------------------

    def flat(self, colour, c0, r0, c1, r1, height=0.0, outline=None, face="roof"):
        """A flat rectangle (pad, roof patch) at a height."""
        points = [self.p(c0, r0, height), self.p(c1, r0, height),
                  self.p(c1, r1, height), self.p(c0, r1, height)]
        self.fill(colour, points, face)
        if outline:
            self.fill(outline, points, face, width=1)
        return points

    def left_wall(self, c0, c1, row, h0, h1):
        return [self.p(c0, row, h0), self.p(c1, row, h0), self.p(c1, row, h1), self.p(c0, row, h1)]

    def right_wall(self, col, r0, r1, h0, h1):
        return [self.p(col, r0, h0), self.p(col, r1, h0), self.p(col, r1, h1), self.p(col, r0, h1)]

    def box(self, c0, r0, c1, r1, h0, h1, colour, roof=None, outline=True):
        """A solid block from height h0 to h1."""
        if self.shadow_mode:
            self.casters.append(("box", c0, r0, c1, r1, h0, h1))
            return None

        self.fill(colour, self.left_wall(c0, c1, r1, h0, h1), "left")
        self.fill(colour, self.right_wall(c1, r0, r1, h0, h1), "right")
        top = self.flat(roof or colour, c0, r0, c1, r1, h1)
        if outline:
            dark = tuple(int(c * DARK_FRAME) for c in (roof or colour))
            self.fill(dark, top, "roof", width=1)
        return top

    # ------------------------------------------------------------------
    # Windows (lit at night) and shapes on walls / roofs
    # ------------------------------------------------------------------

    def _windows(self, quad, across, floors, colour, frame, face):
        if self.shadow_mode or not self.detail:
            return
        self._calls += 1
        glass = self.lit(colour, face)

        for i in range(across):
            for j in range(floors):
                points = quad(i, j, frame)
                if self._share > 0 and window_is_lit(self._seed, self._calls, i, j, self._share):
                    pygame.draw.polygon(self.screen, self._window_glow, points)
                else:
                    pygame.draw.polygon(self.screen, glass, points)

    def windows_left(self, c0, c1, row, h0, h1, across, floors, colour, frame=0.22):
        """A grid of windows on a left (south) wall."""
        width, floor = (c1 - c0) / across, (h1 - h0) / floors

        def quad(i, j, f):
            return self.left_wall(c0 + width * (i + f), c0 + width * (i + 1 - f), row,
                                  h0 + floor * (j + f), h0 + floor * (j + 1 - f))

        self._windows(quad, across, floors, colour, frame, "left")

    def windows_right(self, col, r0, r1, h0, h1, across, floors, colour, frame=0.22):
        """A grid of windows on a right (east) wall."""
        width, floor = (r1 - r0) / across, (h1 - h0) / floors

        def quad(i, j, f):
            return self.right_wall(col, r0 + width * (i + f), r0 + width * (i + 1 - f),
                                   h0 + floor * (j + f), h0 + floor * (j + 1 - f))

        self._windows(quad, across, floors, colour, frame, "right")

    def on_left_wall(self, c0, c1, row, h0, h1, unit_points):
        """Map unit-square points onto a patch of a left wall."""
        return [self.p(c0 + u * (c1 - c0), row, h0 + v * (h1 - h0)) for u, v in unit_points]

    def on_right_wall(self, col, r0, r1, h0, h1, unit_points):
        return [self.p(col, r0 + u * (r1 - r0), h0 + v * (h1 - h0)) for u, v in unit_points]

    def on_roof(self, c0, r0, c1, r1, height, unit_points):
        """Map unit-square points onto a roof patch (u along cols, v along rows)."""
        return [self.p(c0 + u * (c1 - c0), r0 + v * (r1 - r0), height) for u, v in unit_points]

    # ------------------------------------------------------------------
    # Pitched roofs with solar panels
    # ------------------------------------------------------------------

    def gable_roof(self, c0, r0, c1, r1, eave, ridge, roof_colour, wall_colour,
                   along="col", panels=None):
        """A two-sided sloping roof.

        along="col": the ridge runs east-west; the slopes face north (back) and
        south (front); the triangle (gable) shows on the right (east) wall.
        along="row": the ridge runs north-south; the slopes face west (back) and
        east (front); the gable shows on the left (south) wall.
        panels=(colour, across, up) puts solar panels on the slopes that face
        the sun's side of the sky (not the north slope: US installers avoid it).
        """
        if self.shadow_mode:
            self.casters.append(("gable", c0, r0, c1, r1, eave, ridge, along))
            return

        if along == "col":
            mid = (r0 + r1) / 2
            back = lambda u, v: (c0 + u * (c1 - c0), r0 + v * (mid - r0), eave + v * (ridge - eave))
            front = lambda u, v: (c0 + u * (c1 - c0), r1 + v * (mid - r1), eave + v * (ridge - eave))
            gable = [self.p(c1, r0, eave), self.p(c1, r1, eave), self.p(c1, mid, ridge)]
            slopes = ((back, "slope_n", False), (front, "slope_s", True))
            gable_face = "right"
        else:
            mid = (c0 + c1) / 2
            back = lambda u, v: (c0 + v * (mid - c0), r0 + u * (r1 - r0), eave + v * (ridge - eave))
            front = lambda u, v: (c1 + v * (mid - c1), r0 + u * (r1 - r0), eave + v * (ridge - eave))
            gable = [self.p(c0, r1, eave), self.p(c1, r1, eave), self.p(mid, r1, ridge)]
            slopes = ((back, "slope_w", True), (front, "slope_e", True))
            gable_face = "left"

        for slope, face, gets_panels in slopes:
            corners = [self.p(*slope(u, v)) for u, v in ((0, 0), (1, 0), (1, 1), (0, 1))]
            self.fill(roof_colour, corners, face)

            if panels and gets_panels and self.detail:
                colour, across, up = panels
                self._panels(slope, colour, across, up, face)

        self.fill(wall_colour, gable, gable_face)

    def _panels(self, slope, colour, across, up, face, gap=0.12):
        # Snow on the panels follows the NREL panel model (it slides off faster
        # than snow on the roof around it), so use panel_snow, not ground snow.
        snow = self.light.panel_snow
        if snow > 0:
            colour = tuple(int(c + (s - c) * snow) for c, s in zip(colour, (244, 246, 252)))
        shade = self.lit(colour, face, snowy=False)

        for i in range(across):
            for j in range(up):
                u0, u1 = (i + gap) / across, (i + 1 - gap) / across
                v0, v1 = 0.12 + 0.8 * (j + gap) / up, 0.12 + 0.8 * (j + 1 - gap) / up
                pygame.draw.polygon(self.screen, shade,
                                    [self.p(*slope(u, v)) for u, v in ((u0, v0), (u1, v0), (u1, v1), (u0, v1))])

    # ------------------------------------------------------------------
    # Round things
    # ------------------------------------------------------------------

    def radius_px(self, radius_tiles):
        """Half-width on screen of a ground circle with this radius in tiles."""
        return radius_tiles * HALF_WIDTH * math.sqrt(2) * self.zoom

    def ellipse(self, colour, center, half_width, width=0, face=None):
        """An ellipse lying flat (a circle on the ground or on a roof)."""
        if self.shadow_mode:
            return
        x, y = center
        half_height = half_width * ELLIPSE_RATIO
        rect = pygame.Rect(x - half_width, y - half_height, 2 * half_width, 2 * half_height)
        pygame.draw.ellipse(self.screen, self.lit(colour, face) if face else colour, rect, width)

    def cylinder(self, col, row, radius, h0, h1, colour, top=None):
        """An upright cylinder standing on tile point (col, row)."""
        if self.shadow_mode:
            self.casters.append(("cyl", col, row, radius, h0, h1))
            return

        w = self.radius_px(radius)
        bx, by = self.p(col, row, h0)
        tx, ty = self.p(col, row, h1)

        self.ellipse(colour, (bx, by), w, face="right")
        pygame.draw.rect(self.screen, self.lit(colour, "right"), pygame.Rect(bx - w, ty, 2 * w, by - ty))
        pygame.draw.rect(self.screen, self.lit(colour, "left"), pygame.Rect(bx - w, ty, w * 0.85, by - ty))
        self.ellipse(top or colour, (tx, ty), w, face="roof")

    def cooling_tower(self, col, row, radius, height, colour):
        """A cooling tower: wide base, narrow waist near the top, slight flare.

        Radius profile r(t) = waist * sqrt(1 + ((t - 0.75) / 0.59)^2),
        where t goes 0 (ground) to 1 (top): a hyperbola, like real towers.
        """
        if self.shadow_mode:
            self.casters.append(("cyl", col, row, radius * 0.8, 0, height))
            return None

        waist = 0.62 * radius
        bx, by = self.p(col, row)
        h = self.px(height)

        def half_width(t):
            return self.radius_px(waist * math.sqrt(1 + ((t - 0.75) / 0.59) ** 2))

        steps = [i / 16 for i in range(17)]
        left = [(bx - half_width(t), by - t * h) for t in steps]
        right = [(bx + half_width(t), by - t * h) for t in reversed(steps)]

        self.ellipse(colour, (bx, by), half_width(0), face="right")
        pygame.draw.polygon(self.screen, self.lit(colour, "right"), left + right)

        # The lit left part of the shell.
        lit_edge = [(bx - half_width(t) * 0.15, by - t * h) for t in reversed(steps)]
        pygame.draw.polygon(self.screen, self.lit(colour, "left"), left + lit_edge)

        # Rim and the dark opening at the top.
        top_y = by - h
        self.ellipse(colour, (bx, top_y), half_width(1), face="roof")
        self.ellipse(tuple(int(c * 0.42) for c in colour), (bx, top_y), half_width(1) * 0.8, face="roof")

        return bx, by, h, half_width

    # ------------------------------------------------------------------
    # Little symbols drawn flat on the screen
    # ------------------------------------------------------------------

    def trefoil(self, center, size, colour, background):
        """The radiation symbol: three blades around a dot (painted on a wall)."""
        if self.shadow_mode:
            return
        x, y = center
        pygame.draw.circle(self.screen, self.lit(background, "left"), (x, y), size)
        blade = self.lit(colour, "left")
        for start in (90, 210, 330):
            points = [(x, y)]
            for step in range(9):
                angle = math.radians(start - 30 + step * 60 / 8)
                points.append((x + math.cos(angle) * size * 0.88, y - math.sin(angle) * size * 0.88))
            pygame.draw.polygon(self.screen, blade, points)
        pygame.draw.circle(self.screen, self.lit(background, "left"), (x, y), size * 0.28)
        pygame.draw.circle(self.screen, blade, (x, y), size * 0.18)

    def flag(self, col, row, height, pole_height, colour):
        if self.shadow_mode:
            return
        base = self.p(col, row, height)
        top = self.p(col, row, height + pole_height)
        self.line((90, 90, 110), base, top, 2)
        size = self.px(12)
        self.fill(colour, [top, (top[0] + size * 1.4, top[1] + size * 0.35), (top[0], top[1] + size * 0.8)], "left")
