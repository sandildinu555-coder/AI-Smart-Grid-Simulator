"""The GRAPHS tab: the last 24 simulated hours of the grid, one point a minute.

Four charts, stacked, one shared time axis (each chart has ONE y-axis):
  1. Frequency: the minute's average, with its lowest-highest band; the normal
     band shaded, the safe band's edges dashed (a safety limit)
  2. Sources against demand: nuclear, rooftop solar, battery, flywheels and
     backup generators stacked (charging and absorbing go below zero), the
     demand as a line on top
  3. The three flywheel banks' speeds (% of max): 50 % floor, 70 % normal, 95 % warning
  4. Battery charge (%): the rest band shaded, the 30 % reserve line, the 10/90 % limits

The numbers come from the live grid's History (smart_grid.control_room.live_grid).
This file only draws them.
"""

from __future__ import annotations

import numpy as np
import pygame

from ui.grid_panels import BAD, GOOD, SOURCE_COLOURS, WARN

TEXT = (225, 235, 245)
MUTED = (150, 170, 190)
GRID_LINE = (44, 60, 82)
AXIS = (80, 100, 125)
SURFACE = (28, 42, 60)
BAND = (40, 58, 82)
BANK_COLOURS = [(0x39, 0x87, 0xE5), (0xD9, 0x59, 0x26), (0x19, 0x9E, 0x70)]   # dataviz slots 1-3, validated
STACK = ("nuclear", "solar", "battery", "flywheels", "backup")
STACK_NAMES = {"nuclear": "Nuclear", "solar": "Rooftop solar", "battery": "Battery", "flywheels": "Flywheels",
               "backup": "Backup generators"}


class GraphsView:
    """Draws the four charts inside `rect`."""

    def __init__(self, font, small_font):
        self.font, self.small = font, small_font

    # ------------------------------------------------------------------ helpers

    def _text(self, screen, text, pos, colour=MUTED, font=None, right=False):
        surface = (font or self.small).render(text, True, colour)
        rect = surface.get_rect()
        if right:
            rect.topright = pos
        else:
            rect.topleft = pos
        screen.blit(surface, rect)
        return rect

    @staticmethod
    def _dashed(screen, colour, y, x0, x1, dash=6):
        for x in range(int(x0), int(x1), dash * 2):
            pygame.draw.line(screen, colour, (x, y), (min(x + dash, x1), y), 1)

    def _frame(self, screen, area, title, low, high, ticks, fmt):
        """A chart's frame: title, recessive grid lines and labels. Returns y(value)."""
        self._text(screen, title, (area.x, area.y - 18), TEXT)
        y = lambda v: area.bottom - (v - low) / (high - low) * area.height
        for tick in ticks:
            pygame.draw.line(screen, GRID_LINE, (area.x, y(tick)), (area.right, y(tick)), 1)
            self._text(screen, fmt(tick), (area.x - 6, y(tick) - 7), MUTED, right=True)
        return y

    def _legend(self, screen, x, y, entries):
        for name, colour in entries:
            pygame.draw.rect(screen, colour, (x, y + 4, 10, 10), border_radius=2)
            rect = self._text(screen, name, (x + 14, y), MUTED)
            x = rect.right + 14

    # ------------------------------------------------------------------ the tab

    def draw(self, screen, rect: pygame.Rect, grid, zone):
        if grid is None or len(grid.history) < 2:
            self._text(screen, "The graphs fill as simulated minutes pass (one point a minute, the last 24 hours).",
                       (rect.x + 20, rect.y + 20), TEXT, self.font)
            return
        h = grid.history
        times = list(h.times)
        s = {name: np.array(values, dtype=float) for name, values in h.series.items()}
        left, right = rect.x + 70, rect.right - 20
        end = times[-1]
        start = end - np.timedelta64(24, "h")
        span = (end - start).total_seconds()
        xs = np.array([left + (t - start).total_seconds() / span * (right - left) for t in times])
        gap, top = 40, rect.y + 40
        height = (rect.height - 40 - 3 * gap - 26) / 4
        areas = [pygame.Rect(left, top + i * (height + gap), right - left, height) for i in range(4)]

        for hours_back in range(24, -1, -3):                     # the hour lines, behind every chart
            x = left + (end - np.timedelta64(hours_back, "h") - start).total_seconds() / span * (right - left)
            for area in areas:
                pygame.draw.line(screen, GRID_LINE, (x, area.y), (x, area.bottom), 1)

        # ═══ 1. Frequency ═══
        bands = grid.sheets["grid"]["frequency_hz"]
        a = areas[0]
        y = self._frame(screen, a, "Frequency (Hz): minute average, with its lowest-highest band", 59.4, 60.6,
                        [59.5, 59.75, 60.0, 60.25, 60.5], lambda v: f"{v:.2f}")
        normal = bands["normal_band"]
        pygame.draw.rect(screen, BAND, (a.x, y(normal[1]), a.width, y(normal[0]) - y(normal[1])))
        for edge in bands["safe_band"]:
            self._dashed(screen, BAD, y(edge), a.x, a.right)
        band = [(x, y(np.clip(v, 59.4, 60.6))) for x, v in zip(xs, s["hz_high"])] + \
               [(x, y(np.clip(v, 59.4, 60.6))) for x, v in zip(xs[::-1], s["hz_low"][::-1])]
        if len(band) >= 3:
            pygame.draw.polygon(screen, (40, 90, 140), band)
        pygame.draw.lines(screen, SOURCE_COLOURS["nuclear"], False,
                          [(x, y(np.clip(v, 59.4, 60.6))) for x, v in zip(xs, s["hz"])], 2)
        self._text(screen, "shaded: normal band  ·  red dashes: the safe band (a safety limit)", (a.right, a.y - 18),
                   MUTED, right=True)

        # ═══ 2. Sources stacked against demand ═══
        a = areas[1]
        pos = {n: np.clip(s[n], 0, None) for n in STACK}
        neg = {n: np.clip(s[n], None, 0) for n in STACK}
        total_pos = sum(pos.values())
        total_neg = sum(neg.values())
        high = max(float(np.max(np.maximum(total_pos, s["demand"]))) * 1.1, 1.0)
        low = min(float(np.min(total_neg)) * 1.2, 0.0)
        step = 10 if high - low > 30 else 5
        ticks = list(range(int(np.floor(low / step) * step), int(high) + 1, step))
        y = self._frame(screen, a, "Sources (MW, stacked) and demand", low, high,
                        [t for t in ticks if low <= t <= high], lambda v: f"{v:.0f}")
        base_up, base_down = np.zeros(len(xs)), np.zeros(len(xs))
        for name in STACK:
            for values, base in ((pos[name], base_up), (neg[name], base_down)):
                if np.any(np.abs(values) > 1e-6):
                    upper = base + values
                    polygon = [(x, y(v)) for x, v in zip(xs, upper)] + [(x, y(v)) for x, v in zip(xs[::-1], base[::-1])]
                    pygame.draw.polygon(screen, SOURCE_COLOURS[name], polygon)
                    base[:] = upper
        pygame.draw.line(screen, AXIS, (a.x, y(0)), (a.right, y(0)), 1)
        pygame.draw.lines(screen, TEXT, False, [(x, y(v)) for x, v in zip(xs, s["demand"])], 2)
        self._legend(screen, a.x + 300, a.y - 18, [(STACK_NAMES[n], SOURCE_COLOURS[n]) for n in STACK]
                     + [("Demand (line)", TEXT)])

        # ═══ 3. Flywheel speeds ═══
        a = areas[2]
        y = self._frame(screen, a, "Flywheel speed (% of max = 16,000 rpm)", 45, 100, [50, 70, 95],
                        lambda v: f"{v:.0f} %")
        self._dashed(screen, WARN, y(95), a.x, a.right)
        self._dashed(screen, BAD, y(50), a.x, a.right)
        names = ["lead", "reserve_1", "reserve_2"]
        for name, colour in zip(names, BANK_COLOURS):
            pygame.draw.lines(screen, colour, False, [(x, y(np.clip(v * 100, 45, 100))) for x, v in
                                                      zip(xs, s[f"speed_{name}"])], 2)
        self._legend(screen, a.x + 330, a.y - 18, [("Flywheel 1 (lead)", BANK_COLOURS[0]),
                                                ("Flywheel 2 (reserve)", BANK_COLOURS[1]),
                                                ("Flywheel 3 (reserve)", BANK_COLOURS[2])])

        # ═══ 4. Battery charge ═══
        a = areas[3]
        rules = grid.brain_config["controller"]["battery"]
        y = self._frame(screen, a, "Battery charge (%)", 0, 100, [10, 30, 50, 90], lambda v: f"{v:.0f} %")
        rest = rules["rest_band"]
        pygame.draw.rect(screen, BAND, (a.x, y(rest[1] * 100), a.width, y(rest[0] * 100) - y(rest[1] * 100)))
        self._dashed(screen, WARN, y(rules["normal_floor"] * 100), a.x, a.right)
        for edge in grid.sheets["battery"]["soc_limits"]:
            self._dashed(screen, BAD, y(edge * 100), a.x, a.right)
        pygame.draw.lines(screen, SOURCE_COLOURS["battery"], False, [(x, y(v * 100)) for x, v in zip(xs, s["soc"])], 2)
        self._text(screen, "shaded: rest band 50-60 %  ·  yellow: 30 % reserve  ·  red: 10/90 % hard limits",
                   (a.right, a.y - 18), MUTED, right=True)

        # ═══ The shared time axis ═══
        for hours_back in range(24, -1, -3):
            t = end - np.timedelta64(hours_back, "h")
            x = left + (t - start).total_seconds() / span * (right - left)
            label = t.tz_convert(zone).strftime("%H:%M")
            self._text(screen, label, (x - 16, areas[3].bottom + 6), MUTED)
        good = GOOD if not grid.brain_limited else WARN
        self._text(screen, f"the last 24 simulated hours, one point a minute  ·  {len(times)} minutes so far"
                   + ("  ·  brain-limited speed" if grid.brain_limited else ""), (right, rect.y + 4), good, right=True)
