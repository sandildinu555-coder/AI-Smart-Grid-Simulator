"""A small 3D drawing kit for the isometric city.

Every shape is described in TILE coordinates (col, row) plus a HEIGHT in
pixels at zoom 1. The Painter turns those into window pixels using the
city view and the camera, so building designs never deal with the camera.

Which sides of a building can you see? The viewer looks from the bottom of
the screen, so for a footprint from (c0, r0) to (c1, r1):
    - the LEFT wall is the face at row = r1 (it faces down-left, lit),
    - the RIGHT wall is the face at col = c1 (it faces down-right, in shade),
    - the ROOF is the top, at the building's height.

Shapes like a lightning bolt are drawn in a "unit square" (u, v from 0 to 1,
u to the right, v up) and then mapped onto a wall or roof, so they tilt
correctly with the wall.
"""

import math

import pygame

from ui.iso import ELLIPSE_RATIO, HALF_WIDTH
from ui.styles import shade

LIT = 0.84      # brightness of left walls
SHADED = 0.64   # brightness of right walls


class Painter:
    def __init__(self, screen, view, camera):
        self.screen = screen
        self.view = view
        self.camera = camera
        self.zoom = camera.zoom

        # Small details (windows, panels) are skipped when they would be specks.
        self.detail = camera.zoom >= 0.28

    # ------------------------------------------------------------------
    # Points and plain polygons
    # ------------------------------------------------------------------

    def p(self, col, row, height=0.0):
        """Tile point at a height -> window pixel."""
        return self.view._point(self.camera, col, row, height)

    def poly(self, colour, points, width=0):
        pygame.draw.polygon(self.screen, colour, points, width)

    def line(self, colour, start, end, width=1):
        pygame.draw.line(self.screen, colour, start, end, max(1, round(width * self.zoom)))

    def px(self, value):
        """A size in pixels at zoom 1 -> pixels on screen now."""
        return value * self.zoom

    # ------------------------------------------------------------------
    # Flat things and walls
    # ------------------------------------------------------------------

    def flat(self, colour, c0, r0, c1, r1, height=0.0, outline=None):
        """A flat rectangle (ground pad, roof patch) at a height."""
        points = [self.p(c0, r0, height), self.p(c1, r0, height),
                  self.p(c1, r1, height), self.p(c0, r1, height)]
        self.poly(colour, points)
        if outline:
            self.poly(outline, points, 1)
        return points

    def left_wall(self, c0, c1, row, h0, h1):
        return [self.p(c0, row, h0), self.p(c1, row, h0), self.p(c1, row, h1), self.p(c0, row, h1)]

    def right_wall(self, col, r0, r1, h0, h1):
        return [self.p(col, r0, h0), self.p(col, r1, h0), self.p(col, r1, h1), self.p(col, r0, h1)]

    def box(self, c0, r0, c1, r1, h0, h1, colour, roof=None, outline=True):
        """A solid block from height h0 to h1. Returns its roof polygon."""
        self.poly(shade(colour, LIT), self.left_wall(c0, c1, r1, h0, h1))
        self.poly(shade(colour, SHADED), self.right_wall(c1, r0, r1, h0, h1))
        top = self.flat(roof or colour, c0, r0, c1, r1, h1)
        if outline:
            self.poly(shade(colour, 0.5), top, 1)
        return top

    # ------------------------------------------------------------------
    # Windows and shapes on walls / roofs
    # ------------------------------------------------------------------

    def windows_left(self, c0, c1, row, h0, h1, across, floors, colour, frame=0.22):
        """A grid of windows on a left wall."""
        if not self.detail:
            return
        width, floor = (c1 - c0) / across, (h1 - h0) / floors
        for i in range(across):
            for j in range(floors):
                self.poly(colour, self.left_wall(
                    c0 + width * (i + frame), c0 + width * (i + 1 - frame), row,
                    h0 + floor * (j + frame), h0 + floor * (j + 1 - frame),
                ))

    def windows_right(self, col, r0, r1, h0, h1, across, floors, colour, frame=0.22):
        """A grid of windows on a right wall."""
        if not self.detail:
            return
        width, floor = (r1 - r0) / across, (h1 - h0) / floors
        for i in range(across):
            for j in range(floors):
                self.poly(colour, self.right_wall(
                    col, r0 + width * (i + frame), r0 + width * (i + 1 - frame),
                    h0 + floor * (j + frame), h0 + floor * (j + 1 - frame),
                ))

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

        along="col": the ridge runs along the col direction, the triangle
        (gable) shows on the right wall. along="row": ridge along rows, gable
        on the left wall. panels=(colour, across, up) puts solar panels on
        both slopes.
        """
        if along == "col":
            mid = (r0 + r1) / 2
            back = lambda u, v: (c0 + u * (c1 - c0), r0 + v * (mid - r0), eave + v * (ridge - eave))
            front = lambda u, v: (c0 + u * (c1 - c0), r1 + v * (mid - r1), eave + v * (ridge - eave))
            gable = [self.p(c1, r0, eave), self.p(c1, r1, eave), self.p(c1, mid, ridge)]
            gable_colour, back_shade, front_shade = shade(wall_colour, SHADED), 1.05, 0.86
        else:
            mid = (c0 + c1) / 2
            back = lambda u, v: (c0 + v * (mid - c0), r0 + u * (r1 - r0), eave + v * (ridge - eave))
            front = lambda u, v: (c1 + v * (mid - c1), r0 + u * (r1 - r0), eave + v * (ridge - eave))
            gable = [self.p(c0, r1, eave), self.p(c1, r1, eave), self.p(mid, r1, ridge)]
            gable_colour, back_shade, front_shade = shade(wall_colour, LIT), 1.05, 0.72

        for slope, brightness in ((back, back_shade), (front, front_shade)):
            corners = [self.p(*slope(u, v)) for u, v in ((0, 0), (1, 0), (1, 1), (0, 1))]
            self.poly(shade(roof_colour, brightness), corners)

            if panels and self.detail:
                colour, across, up = panels
                self._panels(slope, shade(colour, brightness), across, up)

        self.poly(gable_colour, gable)

    def _panels(self, slope, colour, across, up, gap=0.12):
        for i in range(across):
            for j in range(up):
                u0, u1 = (i + gap) / across, (i + 1 - gap) / across
                v0, v1 = 0.12 + 0.8 * (j + gap) / up, 0.12 + 0.8 * (j + 1 - gap) / up
                self.poly(colour, [self.p(*slope(u, v)) for u, v in ((u0, v0), (u1, v0), (u1, v1), (u0, v1))])

    # ------------------------------------------------------------------
    # Round things
    # ------------------------------------------------------------------

    def radius_px(self, radius_tiles):
        """Half-width on screen of a ground circle with this radius in tiles."""
        return radius_tiles * HALF_WIDTH * math.sqrt(2) * self.zoom

    def ellipse(self, colour, center, half_width, width=0):
        x, y = center
        half_height = half_width * ELLIPSE_RATIO
        rect = pygame.Rect(x - half_width, y - half_height, 2 * half_width, 2 * half_height)
        pygame.draw.ellipse(self.screen, colour, rect, width)

    def cylinder(self, col, row, radius, h0, h1, colour, top=None):
        """An upright cylinder standing on tile point (col, row)."""
        w = self.radius_px(radius)
        bx, by = self.p(col, row, h0)
        tx, ty = self.p(col, row, h1)

        self.ellipse(shade(colour, SHADED), (bx, by), w)
        pygame.draw.rect(self.screen, shade(colour, 0.72), pygame.Rect(bx - w, ty, 2 * w, by - ty))
        pygame.draw.rect(self.screen, shade(colour, 0.9), pygame.Rect(bx - w, ty, w * 0.75, by - ty))
        self.ellipse(top or colour, (tx, ty), w)

    def cooling_tower(self, col, row, radius, height, colour):
        """A cooling tower: wide base, narrow waist near the top, slight flare.

        Radius profile r(t) = waist * sqrt(1 + ((t - 0.75) / 0.59)^2),
        where t goes 0 (ground) to 1 (top): a hyperbola, like real towers.
        """
        waist = 0.62 * radius
        bx, by = self.p(col, row)
        h = self.px(height)

        def half_width(t):
            return self.radius_px(waist * math.sqrt(1 + ((t - 0.75) / 0.59) ** 2))

        steps = [i / 16 for i in range(17)]
        left = [(bx - half_width(t), by - t * h) for t in steps]
        right = [(bx + half_width(t), by - t * h) for t in reversed(steps)]

        self.ellipse(shade(colour, 0.6), (bx, by), half_width(0))
        self.poly(shade(colour, 0.74), left + right)

        # Lit left part of the shell.
        lit_edge = [(bx - half_width(t) * 0.2, by - t * h) for t in reversed(steps)]
        self.poly(shade(colour, 0.92), left + lit_edge)

        # Rim and the dark opening at the top.
        top_y = by - h
        self.ellipse(shade(colour, 1.05), (bx, top_y), half_width(1))
        self.ellipse(shade(colour, 0.42), (bx, top_y), half_width(1) * 0.8)

        return bx, by, h, half_width

    # ------------------------------------------------------------------
    # Little symbols drawn flat on the screen
    # ------------------------------------------------------------------

    def trefoil(self, center, size, colour, background):
        """The radiation symbol: three blades around a dot."""
        x, y = center
        pygame.draw.circle(self.screen, background, (x, y), size)
        for start in (90, 210, 330):
            points = [(x, y)]
            for step in range(9):
                angle = math.radians(start - 30 + step * 60 / 8)
                points.append((x + math.cos(angle) * size * 0.88, y - math.sin(angle) * size * 0.88))
            self.poly(colour, points)
        pygame.draw.circle(self.screen, background, (x, y), size * 0.28)
        pygame.draw.circle(self.screen, colour, (x, y), size * 0.18)

    def flag(self, col, row, height, pole_height, colour):
        base = self.p(col, row, height)
        top = self.p(col, row, height + pole_height)
        self.line((90, 90, 110), base, top, 2)
        size = self.px(12)
        self.poly(colour, [top, (top[0] + size * 1.4, top[1] + size * 0.35), (top[0], top[1] + size * 0.8)])
