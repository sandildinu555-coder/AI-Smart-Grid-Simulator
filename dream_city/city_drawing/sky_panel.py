"""The SKY panel in the top-left corner of the map, plus a compass.

Shows where the Sun and Moon are right now on a strip of sky that runs all
the way round the horizon:

    N ---- E ---- S ---- W ---- N      (left to right)

so you can watch the Sun rise in the east, cross the south (it is always in
the southern half of the sky at Houston's latitude) and set in the west.
Below the strip: sunrise / solar noon / sunset, sun height and direction,
the Moon's phase, and the weather.
"""

import math

import pygame

from dream_city.time_and_sky.sun_and_moon import compass_point, sky_phase

PANEL_SIZE = (318, 208)
BACKGROUND = (14, 18, 40, 215)
BORDER = (110, 120, 190)
TEXT = (230, 234, 250)
MUTED = (150, 160, 190)
SUN = (255, 214, 90)
MOON_LIT = (236, 236, 226)
MOON_DARK = (60, 64, 86)
HORIZON = (120, 130, 170)

CHART_ABOVE = 64    # px for 0..90 degrees above the horizon
CHART_BELOW = 22    # px for 0..-30 degrees below it


def _hhmm(moment):
    return moment.strftime("%H:%M") if moment else "--:--"


class SkyPanel:
    def __init__(self, font, small_font):
        self.font = font
        self.small_font = small_font
        self._text_cache = {}

    def _text(self, message, font, colour):
        key = (message, id(font), colour)
        surface = self._text_cache.get(key)
        if surface is None:
            if len(self._text_cache) > 200:
                self._text_cache.clear()
            surface = font.render(message, True, colour)
            self._text_cache[key] = surface
        return surface

    @staticmethod
    def _fit(message, font, room):
        """The message, cut short with '...' until it fits in `room` pixels."""
        if font.size(message)[0] <= room:
            return message
        while len(message) > 1 and font.size(message + "...")[0] > room:
            message = message[:-1]
        return message.rstrip(" ,") + "..."

    # ------------------------------------------------------------------

    def draw(self, screen, top_left, weather, moon, sun_path, place):
        x0, y0 = top_left
        width, height = PANEL_SIZE

        panel = pygame.Surface(PANEL_SIZE, pygame.SRCALPHA)
        pygame.draw.rect(panel, BACKGROUND, panel.get_rect(), border_radius=10)
        pygame.draw.rect(panel, BORDER, panel.get_rect(), 1, border_radius=10)
        screen.blit(panel, top_left)

        sun = weather.sun
        phase = sky_phase(sun.elevation)
        title = self._text("SKY", self.font, TEXT)
        screen.blit(title, (x0 + 12, y0 + 8))
        label = self._text(phase, self.small_font, SUN if sun.elevation > -0.833 else MUTED)
        screen.blit(label, (x0 + width - 12 - label.get_width(), y0 + 10))
        # The place between them, in the small font, shortened if it would touch the phase label.
        place_x = x0 + 12 + title.get_width() + 8
        room = (x0 + width - 12 - label.get_width() - 10) - place_x
        screen.blit(self._text(self._fit(place, self.small_font, room), self.small_font, MUTED), (place_x, y0 + 12))

        # --- The sky strip -------------------------------------------------
        chart = pygame.Rect(x0 + 14, y0 + 32, width - 28, CHART_ABOVE + CHART_BELOW)
        horizon_y = chart.y + CHART_ABOVE

        def to_xy(azimuth, elevation):
            px = chart.x + (azimuth % 360.0) / 360.0 * chart.width
            if elevation >= 0:
                py = horizon_y - elevation / 90.0 * CHART_ABOVE
            else:
                py = horizon_y - max(elevation, -30.0) / 30.0 * CHART_BELOW
            return px, py

        # Ground below the horizon, the horizon line, compass ticks.
        pygame.draw.rect(screen, (26, 32, 52), pygame.Rect(chart.x, horizon_y, chart.width, CHART_BELOW))
        pygame.draw.line(screen, HORIZON, (chart.x, horizon_y), (chart.right, horizon_y), 1)
        for azimuth, name in ((0, "N"), (90, "E"), (180, "S"), (270, "W"), (360, "N")):
            tick_x = chart.x + azimuth / 360.0 * chart.width
            pygame.draw.line(screen, HORIZON, (tick_x, horizon_y - 3), (tick_x, horizon_y + 3), 1)
            text = self._text(name, self.small_font, MUTED)
            screen.blit(text, (tick_x - text.get_width() / 2, chart.bottom + 2))

        # Today's path of the Sun (dotted), split where it wraps past north.
        segment = []
        for azimuth, elevation in sun_path:
            point = to_xy(azimuth, elevation)
            if segment and abs(point[0] - segment[-1][0]) > chart.width / 2:
                self._dotted(screen, segment)
                segment = []
            segment.append(point)
        self._dotted(screen, segment)

        # The Moon, drawn with its real phase.
        if moon.elevation > -30:
            self._moon(screen, to_xy(moon.azimuth, moon.elevation), 7, moon)

        # The Sun.
        sx, sy = to_xy(sun.azimuth, sun.elevation)
        if sun.elevation > -0.833:
            pygame.draw.circle(screen, (255, 236, 160), (sx, sy), 11, 1)
            pygame.draw.circle(screen, SUN, (sx, sy), 7)
        else:
            pygame.draw.circle(screen, (150, 120, 60), (sx, sy), 5)

        # --- Text lines -----------------------------------------------------
        events = weather.events
        lines = [
            (f"Sunrise {_hhmm(events.sunrise)}   Noon {_hhmm(events.solar_noon)}   "
             f"Sunset {_hhmm(events.sunset)}", TEXT),
            (self._sun_line(sun), SUN if sun.elevation > 0 else MUTED),
            (self._moon_line(moon), MOON_LIT),
            (f"Air {weather.air_temperature_c:.1f} C   Wind {weather.wind_speed_m_s:.1f} m/s   "
             f"Cloud {weather.cloud_fraction * 100:.0f}%", MUTED),
        ]
        y = chart.bottom + 18
        for message, colour in lines:
            screen.blit(self._text(message, self.small_font, colour), (x0 + 12, y))
            y += 16

    # ------------------------------------------------------------------

    @staticmethod
    def _sun_line(sun):
        if sun.elevation > -0.833:
            return f"Sun {sun.elevation:.1f} deg up, {sun.azimuth:.0f} deg ({compass_point(sun.azimuth)})"
        return f"Sun {-sun.elevation:.1f} deg below the horizon"

    @staticmethod
    def _moon_line(moon):
        where = (f"{moon.elevation:.0f} deg up ({compass_point(moon.azimuth)})"
                 if moon.elevation > 0 else "below the horizon")
        return f"Moon {moon.phase_name}, {moon.illumination * 100:.0f}% lit, {where}"

    @staticmethod
    def _dotted(screen, points):
        for x, y in points[::2]:
            pygame.draw.circle(screen, (200, 170, 90), (x, y), 1)

    @staticmethod
    def _moon(screen, center, radius, moon):
        """A disc with its lit part: the bright limb faces the Sun.

        From the Northern Hemisphere a waxing Moon is lit on the right,
        a waning Moon on the left. The terminator is half an ellipse.
        """
        cx, cy = center
        pygame.draw.circle(screen, MOON_DARK, (cx, cy), radius)

        k = moon.illumination
        side = 1 if moon.waxing else -1
        points = []
        for i in range(17):                                   # lit limb, top to bottom
            angle = math.pi / 2 - i * math.pi / 16
            points.append((cx + side * radius * math.cos(angle), cy - radius * math.sin(angle)))
        for i in range(17):                                   # terminator, bottom to top
            angle = -math.pi / 2 + i * math.pi / 16
            points.append((cx + side * radius * math.cos(angle) * (1 - 2 * k), cy - radius * math.sin(angle)))
        if k > 0.01:
            pygame.draw.polygon(screen, MOON_LIT, points)
        pygame.draw.circle(screen, (180, 180, 170), (cx, cy), radius, 1)


def draw_compass(screen, center, font):
    """A small N/E/S/W rose matching the map: +col = east, +row = south."""
    cx, cy = center
    arms = {"N": (32, -24), "E": (32, 24), "S": (-32, 24), "W": (-32, -24)}

    backdrop = pygame.Surface((96, 96), pygame.SRCALPHA)
    pygame.draw.circle(backdrop, (14, 18, 40, 190), (48, 48), 46)
    screen.blit(backdrop, (cx - 48, cy - 48))

    for name, (dx, dy) in arms.items():
        length = math.hypot(dx, dy)
        end = (cx + dx / length * 22, cy + dy / length * 22)
        colour = (255, 120, 110) if name == "N" else (190, 200, 230)
        pygame.draw.line(screen, colour, (cx, cy), end, 3 if name == "N" else 2)
        text = font.render(name, True, colour)
        lx = cx + dx / length * 33 - text.get_width() / 2
        ly = cy + dy / length * 33 - text.get_height() / 2
        screen.blit(text, (lx, ly))
    pygame.draw.circle(screen, (230, 230, 240), (cx, cy), 3)
