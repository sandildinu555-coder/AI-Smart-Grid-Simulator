"""Moving weather drawn on top of the city every frame: cloud shadows, rain, snow,
and (in the CONTROLS window) the cloud layer itself and haze / fog.

These change every frame, so they are NOT part of the cached city picture;
they are drawn over it (a few milliseconds per frame).

Cloud shadows come from the engine's cloud field (dream_city.time_and_sky.moving_clouds), the
same one that dims the house tiles' solar panels, so what you see is what
the panels get.
"""

import math
import random

import numpy as np
import pygame

from dream_city.city_drawing.isometric_math import HALF_HEIGHT, HALF_WIDTH
from dream_city.city_drawing.day_night_lighting import smoothstep, tone

SHADOW_RGB = (10, 14, 32)
RAIN_RGB = (186, 202, 226)
SNOW_RGB = (246, 248, 255)
SAMPLE_STEP = 12          # screen pixels between cloud-shadow samples


def wind_screen_x(wind_from_deg):
    """Which way the wind pushes things across the screen: -1 (left) .. +1 (right).

    Map compass: +col = east (down-right), +row = south (down-left).
    """
    toward = math.radians(wind_from_deg + 180.0)
    d_col, d_row = math.sin(toward), -math.cos(toward)     # east, then south
    return (d_col - d_row) / 2.0


def sample_shade(camera, view, live, conditions, shift=(0.0, 0.0)):
    """The cloud field on a coarse screen grid: (xs, ys, shade 0..1 x on-map). shift: tiles."""
    v = camera.viewport
    xs = np.arange(v.x, v.right + SAMPLE_STEP, SAMPLE_STEP, dtype=float)
    ys = np.arange(v.y, v.bottom + SAMPLE_STEP, SAMPLE_STEP, dtype=float)
    sx, sy = np.meshgrid(xs, ys, indexing="xy")
    world_x = camera.x + (sx - v.x) / camera.zoom - view.offset_x
    world_y = camera.y + (sy - v.y) / camera.zoom - view.offset_y
    a, b = world_x / HALF_WIDTH, world_y / HALF_HEIGHT
    cols, rows = (b + a) / 2.0 + shift[0], (b - a) / 2.0 + shift[1]
    return xs, ys, live.shade(cols, rows, conditions)


def blit_alpha(screen, viewport, xs, ys, alpha, rgb):
    """Blow a coarse alpha grid up to the viewport and draw it in one colour."""
    small = pygame.Surface((len(xs), len(ys)), pygame.SRCALPHA)
    small.fill((*rgb, 0))
    pixels = pygame.surfarray.pixels_alpha(small)
    pixels[:, :] = np.clip(alpha, 0, 255).astype(np.uint8).T
    del pixels
    big = pygame.transform.smoothscale(small, (len(xs) * SAMPLE_STEP, len(ys) * SAMPLE_STEP))
    previous = screen.get_clip()
    screen.set_clip(viewport)
    screen.blit(big, (viewport.x - SAMPLE_STEP // 2, viewport.y - SAMPLE_STEP // 2))
    screen.set_clip(previous)


class CloudShadows:
    def draw(self, screen, camera, view, live, conditions):
        cover = conditions.cloud_fraction
        sun_up = smoothstep(0.5, 6.0, conditions.sun.elevation)
        if cover <= 0.001 or cover >= 0.999 or sun_up <= 0 or conditions.dni_sun <= 0:
            return

        # The city is drawn as lit by the sun (a gap in the clouds). Under a
        # cloud a roof gets only sky light, so darken it to exactly that
        # brightness on the same curve the lighting uses.
        cos_z = max(math.cos(math.radians(conditions.sun.apparent_zenith)), 0.0)
        sunny = tone(conditions.dhi + conditions.dni_sun * cos_z)
        shaded = tone(conditions.dhi)
        darkness = (1.0 - shaded / sunny) if sunny > 0 else 0.0
        alpha_max = 255.0 * darkness * sun_up
        if alpha_max < 2:
            return

        # Sample the shadow field on a coarse screen grid (ground level).
        v = camera.viewport
        xs = np.arange(v.x, v.right + SAMPLE_STEP, SAMPLE_STEP, dtype=float)
        ys = np.arange(v.y, v.bottom + SAMPLE_STEP, SAMPLE_STEP, dtype=float)
        sx, sy = np.meshgrid(xs, ys, indexing="xy")

        world_x = camera.x + (sx - v.x) / camera.zoom - view.offset_x
        world_y = camera.y + (sy - v.y) / camera.zoom - view.offset_y
        a, b = world_x / HALF_WIDTH, world_y / HALF_HEIGHT
        cols, rows = (b + a) / 2.0, (b - a) / 2.0

        shade = live.shade(cols, rows, conditions)
        on_map = (cols >= 0) & (cols <= view.city.cols) & (rows >= 0) & (rows <= view.city.rows)
        alpha = (shade * on_map * alpha_max).astype(np.uint8)

        small = pygame.Surface((len(xs), len(ys)), pygame.SRCALPHA)
        small.fill((*SHADOW_RGB, 0))
        pixels = pygame.surfarray.pixels_alpha(small)
        pixels[:, :] = alpha.T
        del pixels

        big = pygame.transform.smoothscale(small, (len(xs) * SAMPLE_STEP, len(ys) * SAMPLE_STEP))
        previous = screen.get_clip()
        screen.set_clip(v)
        screen.blit(big, (v.x - SAMPLE_STEP // 2, v.y - SAMPLE_STEP // 2))
        screen.set_clip(previous)


class Precipitation:
    """Falling rain streaks and snowflakes, pushed sideways by the wind."""

    MAX = 1400

    def __init__(self, seed=3):
        rng = random.Random(seed)
        # Each particle: x, y as fractions of the view, plus its own speed and size.
        self.particles = [[rng.random(), rng.random(), rng.uniform(0.75, 1.25), rng.random()]
                          for _ in range(self.MAX)]
        self.time = 0.0

    def draw(self, screen, camera, conditions, real_seconds, paused):
        rain, snow_water = conditions.rain_mm_h, conditions.precip_mm_h * conditions.snow_share
        if rain < 0.05 and snow_water < 0.05:
            return

        v = camera.viewport
        dt = 0.0 if paused else min(real_seconds, 0.1)
        self.time += dt
        push = wind_screen_x(conditions.wind_from_deg)
        wind = conditions.wind_speed_m_s

        # How many of each: more for heavier falls (rain up to ~15 mm/h, snow ~3 mm/h of water).
        n_rain = int(self.MAX * min(1.0, 0.06 + rain / 15.0)) if rain >= 0.05 else 0
        n_snow = int(self.MAX * 0.7 * min(1.0, 0.08 + snow_water / 3.0)) if snow_water >= 0.05 else 0

        previous = screen.get_clip()
        screen.set_clip(v)

        # Rain: falls fast (drops reach ~8 m/s), slants with the wind.
        fall = 900.0
        slant = push * min(2.0, wind / 8.0)
        length = 16.0
        for p in self.particles[:n_rain]:
            p[1] += dt * fall * p[2] / v.height
            p[0] += dt * fall * slant * p[2] / v.width
            if p[1] > 1.0:
                p[1] -= 1.0
                p[0] = random.random()
            p[0] %= 1.0
            x, y = v.x + p[0] * v.width, v.y + p[1] * v.height
            pygame.draw.line(screen, RAIN_RGB, (x, y), (x - slant * length, y - length), 1)

        # Snow: drifts down slowly (~1 m/s) so the wind carries it a long way.
        fall = 70.0
        drift = push * min(5.0, wind / 1.5)
        for p in self.particles[self.MAX - n_snow:]:
            sway = 0.4 * math.sin(self.time * 1.7 + p[3] * 6.28)
            p[1] += dt * fall * p[2] / v.height
            p[0] += dt * fall * (drift + sway) / v.width
            if p[1] > 1.0:
                p[1] -= 1.0
                p[0] = random.random()
            p[0] %= 1.0
            pygame.draw.circle(screen, SNOW_RGB, (v.x + p[0] * v.width, v.y + p[1] * v.height),
                               1.2 + 1.4 * p[3])

        screen.set_clip(previous)


class CloudLayer:
    """The clouds themselves, seen from above (the CONTROLS window): the same cloud
    field that casts the shadows, drawn as white-grey puffs a little up-sun of their
    shadows. More cloud = more puffs, thicker and darker; fully overcast = one grey
    veil. At night they are dark grey."""

    SHIFT = (-1.5, -1.5)          # ASSUMPTION: the cloud sits ~150 m from its shadow (a drawing choice)

    def draw(self, screen, camera, view, live, conditions):
        cover = conditions.cloud_fraction
        if cover <= 0.001:
            return
        xs, ys, shade = sample_shade(camera, view, live, conditions, self.SHIFT)
        day = smoothstep(-6.0, 8.0, conditions.sun.elevation)
        # Thicker and darker with more cover: a thin fair-weather cloud is bright white,
        # an overcast deck is a grey, heavy layer.
        white = (int(244 - 100 * cover), int(246 - 96 * cover), int(250 - 88 * cover))
        night = (38, 42, 54)
        rgb = tuple(int(n + (w - n) * day) for w, n in zip(white, night))
        alpha = shade * (70.0 + 100.0 * cover)
        blit_alpha(screen, camera.viewport, xs, ys, alpha, rgb)


class Haze:
    """Haze, mist and fog: the farther away, the more of the view is hidden.

    The fraction hidden at distance d is 1 - exp(-3.912 d / V) (Koschmieder), V the
    visibility (core.conditions.visibility_km). In this view the top of the screen
    is the far side of town, so the veil thickens upward. It is drawn as one smooth
    gradient (a 1-pixel-wide column of alphas, stretched), so there are no bands."""

    NEAR_KM, FAR_KM = 0.05, 0.4   # ASSUMPTION (drawing): the air the bottom and the top of the view look through.
                                  # WHY so short: we look DOWN on the town, through ~100 m of air near the
                                  # bottom and a few hundred metres to the far side
    STEPS = 64

    def draw(self, screen, viewport, conditions, visibility_km):
        far = np.linspace(1.0, 0.0, self.STEPS)                       # 1 at the top, 0 at the bottom
        distance = self.NEAR_KM + (self.FAR_KM - self.NEAR_KM) * far
        hidden = 1.0 - np.exp(-3.912 * distance / max(visibility_km, 0.05))
        if hidden.max() < 0.01:
            return
        day = smoothstep(-6.0, 8.0, conditions.sun.elevation)
        rgb = tuple(int(n + (d - n) * day) for d, n in zip((206, 212, 220), (34, 38, 48)))
        column = pygame.Surface((1, self.STEPS), pygame.SRCALPHA)
        column.fill((*rgb, 0))
        alpha = pygame.surfarray.pixels_alpha(column)
        alpha[0, :] = (235 * hidden).astype(np.uint8)
        del alpha
        screen.blit(pygame.transform.smoothscale(column, viewport.size), viewport.topleft)
