"""The GRAPHS tab: the last 24 simulated hours of the grid, one point a minute, as a scrollable page.

Five rows, every chart on the SAME time axis (the last 24 h, hour lines every 3 h):

  Row 1  SUPPLY       nuclear, rooftop solar, battery, flywheels, backup generators,
                      stacked (charging and absorbing go below zero)
         DEMAND       houses, data center, utilities (hospital + police + school +
                      town hall + mall) as lines, the total dashed
  Row 2  NUCLEAR      output against the brain's setpoint, with the floor and rated lines
         ROOFTOP SOLAR   produced (fed in) and curtailed (switched off), stacked
         FLYWHEELS    the three banks' speeds, 50 / 70 / 95 / 100 % guide lines
  Row 3  BATTERY CHARGE   % with the 10 / 30 / 50-60 / 80 / 90 % guide lines
         BATTERY CURRENT  kA (+ charging, - discharging) and MW on a second axis
  Row 4  GRID FREQUENCY   minute average with its lowest-highest band, the safe band
  Row 5  WEATHER      temperature | clouds + sunlight | rain + snow | wind

The page is drawn on one tall surface (self.page) and the visible part is copied
to the screen, so the whole page can also be saved as one image (save_page).
The CONTROLS button (top right) opens the what-if window (Stage 7B). While a
what-if is active the page shows ONLY the what-if's numbers, under a banner
("WHAT-IF ACTIVE: ... the real city is unchanged") with a bright RESET TO REAL
VALUES button.

The numbers come from a History (bridge.control_room.live_grid): the live
grid's, or later a what-if copy's. This file only draws them.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pygame

from bridge.screens.grid_panels import BAD, GOOD, SOURCE_COLOURS, WARN

TEXT = (225, 235, 245)
MUTED = (150, 170, 190)
ACCENT = (0, 180, 220)
GRID_LINE = (44, 60, 82)
AXIS = (80, 100, 125)
PAGE = (28, 42, 60)
BAND = (40, 58, 82)
BUTTON = (35, 50, 70)
BRIGHT = (255, 200, 60)
DARK = (12, 20, 32)
BANK_COLOURS = [(0x39, 0x87, 0xE5), (0xD9, 0x59, 0x26), (0x19, 0x9E, 0x70)]   # dataviz slots 1-3, validated
STACK = ("nuclear", "solar", "battery", "flywheels", "backup")
STACK_NAMES = {"nuclear": "Nuclear", "solar": "Rooftop solar", "battery": "Battery", "flywheels": "Flywheels",
               "backup": "Backup gen."}
DEMAND_COLOURS = {"houses": (0x9B, 0x7B, 0xE8), "data_center": (0x2C, 0xB5, 0xC9), "utilities": (0xB5, 0xCC, 0x4C)}
WEATHER_COLOURS = {"temp_c": (0xE8, 0x72, 0x4C), "cloud_pct": (0xA8, 0xB8, 0xCC), "sunlight": (255, 210, 100),
                   "rain_mm_h": (0x4C, 0x9A, 0xE6), "snow_cm_h": (0xF2, 0xF4, 0xFF), "wind_m_s": (0x7C, 0xC6, 0xA4)}
CURTAILED = (0x8A, 0x4A, 0x30)                    # a darker solar: energy that was there but switched off

HEADER_H = 34              # the strip above the scrolling page (title line + CONTROLS button)
ROW_H = 222                # one row: title, chart, its time labels and a gap
CHART_H = 150
TOP_PAD = 30               # room for the first row's titles
SCROLLBAR_W = 10
WHEEL_PIXELS = 60          # one scroll-wheel notch moves the page 60 px


def nice_ticks(low: float, high: float, count: int = 5) -> tuple[float, float, list[float]]:
    """A round step that gives about `count` ticks covering [low, high]."""
    span = max(high - low, 1e-6)
    magnitude = 10 ** np.floor(np.log10(span / count))
    # WHY pick by the number of gaps: the closest to `count` wastes the least room above and below.
    step = min((m * magnitude for m in (1, 2, 2.5, 5, 10)),
               key=lambda st: abs(np.ceil(high / st) - np.floor(low / st) - count))
    low, high = np.floor(low / step) * step, np.ceil(high / step) * step
    return float(low), float(high), [float(v) for v in np.arange(low, high + step / 2, step)]


class Chart:
    """One chart's drawing area and its value -> pixel mapping."""

    def __init__(self, area: pygame.Rect, low: float, high: float):
        self.area, self.low, self.high = area, low, high

    def y(self, value):
        v = np.clip(value, self.low, self.high)
        return self.area.bottom - (v - self.low) / (self.high - self.low) * self.area.height


class GraphsView:
    """Draws the Graphs tab inside `rect`, scrollable, with the CONTROLS button."""

    def __init__(self, font, small_font, tiny_font=None):
        self.font, self.small = font, small_font
        self.tiny = tiny_font or small_font
        self.scroll = 0
        self.page = None
        self.view = None                     # the scrolling viewport on screen (set by draw)
        self.controls_button = None          # the CONTROLS button on screen (set by draw)
        self.reset_button = None             # RESET TO REAL VALUES, only while a what-if is active
        self._dragging_bar = None            # (mouse y, scroll) when a scrollbar drag started

    # ═══════════════════════════════════════════════════════════════════
    # Input: scrolling and the CONTROLS button
    # ═══════════════════════════════════════════════════════════════════

    @property
    def page_height(self) -> int:
        return TOP_PAD + 5 * ROW_H

    def _clamp_scroll(self):
        visible = self.view.height if self.view is not None else 0
        self.scroll = int(max(0, min(self.scroll, self.page_height - visible)))

    def handle_event(self, event) -> str | None:
        """Returns "controls" when the CONTROLS button is clicked, "reset" for RESET TO
        REAL VALUES, "used" when the event scrolled the page, else None."""
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            if self.controls_button is not None and self.controls_button.collidepoint(event.pos):
                return "controls"
            if self.reset_button is not None and self.reset_button.collidepoint(event.pos):
                return "reset"
            bar = self._scrollbar()
            if bar is not None and bar[0].collidepoint(event.pos):
                self._dragging_bar = (event.pos[1], self.scroll)
                return "used"
        elif event.type == pygame.MOUSEBUTTONUP and self._dragging_bar is not None:
            self._dragging_bar = None
            return "used"
        elif event.type == pygame.MOUSEMOTION and self._dragging_bar is not None:
            start_y, start_scroll = self._dragging_bar
            track, _ = self._scrollbar()
            pixels_per_page = self.page_height / track.height
            self.scroll = start_scroll + (event.pos[1] - start_y) * pixels_per_page
            self._clamp_scroll()
            return "used"
        elif event.type == pygame.MOUSEWHEEL and self.view is not None:
            if self.view.collidepoint(pygame.mouse.get_pos()):
                self.scroll -= event.y * WHEEL_PIXELS
                self._clamp_scroll()
                return "used"
        elif event.type == pygame.KEYDOWN and event.key in (pygame.K_PAGEDOWN, pygame.K_PAGEUP):
            if self.view is not None:
                self.scroll += (1 if event.key == pygame.K_PAGEDOWN else -1) * self.view.height * 0.9
                self._clamp_scroll()
                return "used"
        return None

    def _scrollbar(self):
        """(track rect, thumb rect) on screen, or None before the first draw."""
        if self.view is None:
            return None
        track = pygame.Rect(self.view.right - SCROLLBAR_W, self.view.y, SCROLLBAR_W, self.view.height)
        share = min(1.0, self.view.height / self.page_height)
        thumb_h = max(30, int(track.height * share))
        room = self.page_height - self.view.height
        top = track.y + (track.height - thumb_h) * (self.scroll / room if room > 0 else 0.0)
        return track, pygame.Rect(track.x, int(top), SCROLLBAR_W, thumb_h)

    # ═══════════════════════════════════════════════════════════════════
    # Drawing helpers (all on the page surface)
    # ═══════════════════════════════════════════════════════════════════

    def _text(self, surface, text, pos, colour=MUTED, font=None, right=False, centre=False):
        rendered = (font or self.small).render(text, True, colour)
        rect = rendered.get_rect()
        if right:
            rect.topright = pos
        elif centre:
            rect.midtop = pos
        else:
            rect.topleft = pos
        surface.blit(rendered, rect)
        return rect

    @staticmethod
    def _dashed(surface, colour, y, x0, x1, dash=6, width=1):
        for x in range(int(x0), int(x1), dash * 2):
            pygame.draw.line(surface, colour, (x, y), (min(x + dash, x1), y), width)

    @staticmethod
    def _line(surface, colour, xs, ys, width=2, dashed=False):
        points = list(zip(xs, ys))
        if len(points) < 2:
            return
        if not dashed:
            pygame.draw.lines(surface, colour, False, points, width)
            return
        # A dashed line: draw ~6 px, skip ~6 px, measured along x.
        on, start = True, points[0][0]
        segment = [points[0]]
        for point in points[1:]:
            segment.append(point)
            if point[0] - start >= 6:
                if on and len(segment) >= 2:
                    pygame.draw.lines(surface, colour, False, segment, width)
                on, start, segment = not on, point[0], [point]
        if on and len(segment) >= 2:
            pygame.draw.lines(surface, colour, False, segment, width)

    @staticmethod
    def _fill(surface, colour, xs, upper, lower):
        polygon = list(zip(xs, upper)) + list(zip(xs[::-1], lower[::-1]))
        if len(polygon) >= 3:
            pygame.draw.polygon(surface, colour, polygon)

    def _frame(self, surface, area, title, low, high, ticks, fmt, right=None):
        """Title, grid lines, y labels; right = (low, high, fmt) for a second axis on the right
        that shares the same grid lines. Returns the Chart."""
        self._text(surface, title, (area.x, area.y - 20), TEXT)
        chart = Chart(area, low, high)
        for tick in ticks:
            y = chart.y(tick)
            pygame.draw.line(surface, GRID_LINE, (area.x, y), (area.right, y), 1)
            self._text(surface, fmt(tick), (area.x - 5, y - 7), MUTED, self.tiny, right=True)
            if right is not None:
                r_low, r_high, r_fmt = right
                value = r_low + (tick - low) / (high - low) * (r_high - r_low)
                self._text(surface, r_fmt(value), (area.right + 5, y - 7), MUTED, self.tiny)
        pygame.draw.rect(surface, AXIS, area, 1)
        return chart

    def _time_axis(self, surface, area, end, zone):
        """Lines on the whole local hours 00, 03, 06 ... and their labels under the chart:
        the same 24 h on every chart. A narrow chart labels every 6 h (else they overlap)."""
        start = end - pd.Timedelta(hours=24)
        every = 3 if area.width >= 400 else 6
        hour = start.tz_convert(zone).ceil("h")
        while hour <= end:
            if hour.hour % 3 == 0:
                x = area.x + (hour - start).total_seconds() / 86400.0 * area.width
                pygame.draw.line(surface, GRID_LINE, (x, area.y + 1), (x, area.bottom - 1), 1)
                if hour.hour % every == 0:
                    self._text(surface, hour.strftime("%H:%M"), (x, area.bottom + 3), MUTED, self.tiny, centre=True)
            hour += pd.Timedelta(hours=1)

    def _guide(self, surface, chart, value, colour, label, left=False):
        """A dashed guide line with its meaning written at its right end (or left), inside the chart.
        WHY left sometimes: two guides close together would write over each other."""
        y = chart.y(value)
        self._dashed(surface, colour, y, chart.area.x, chart.area.right)
        rendered = self.tiny.render(label, True, colour)
        above = y - rendered.get_height() - 1
        x = chart.area.x + 6 if left else chart.area.right - rendered.get_width() - 4
        # WHY below the line near the top: above it the label would sit outside the chart.
        surface.blit(rendered, (x, above if above > chart.area.y else y + 2))

    def _legend(self, surface, x, y, entries, dashed=()):
        for name, colour in entries:
            if name in dashed:
                self._dashed(surface, colour, y + 8, x, x + 12, dash=3, width=2)
            else:
                pygame.draw.rect(surface, colour, (x, y + 3, 11, 11), border_radius=2)
            rect = self._text(surface, name, (x + 15, y), MUTED, self.tiny)
            x = rect.right + 10

    @staticmethod
    def _row_areas(width, row, count, right_axis=()):
        """`count` chart areas side by side in row `row` (0-based). right_axis: which charts
        need room for a right-hand axis."""
        top = TOP_PAD + row * ROW_H + 24
        left_pad, right_pad = 48, 22              # room for the y labels; the gap to the next chart
        slot = (width - SCROLLBAR_W - 10) / count
        areas = []
        for i in range(count):
            extra = 44 if i in right_axis else 0  # room for a right-hand axis' labels
            areas.append(pygame.Rect(int(10 + i * slot + left_pad), top, int(slot - left_pad - right_pad - extra),
                                     CHART_H))
        return areas

    # ═══════════════════════════════════════════════════════════════════
    # The tab
    # ═══════════════════════════════════════════════════════════════════

    def draw(self, screen, rect: pygame.Rect, grid, zone, banner=None):
        """Draw the header strip, then the visible part of the page inside rect.
        grid: the live grid, or a what-if copy; banner: the what-if's text (None = real)."""
        # --- The header: what this is, the CONTROLS button (and RESET while a what-if runs) ---
        self.controls_button = pygame.Rect(rect.right - 150, rect.y, 150, 28)
        pygame.draw.rect(screen, ACCENT if banner else BUTTON, self.controls_button, border_radius=7)
        self._text(screen, "CONTROLS", (self.controls_button.centerx, self.controls_button.y + 6), TEXT, centre=True)
        self.reset_button = None
        if banner:
            self.reset_button = pygame.Rect(self.controls_button.x - 240, rect.y, 230, 28)
            pygame.draw.rect(screen, BRIGHT, self.reset_button, border_radius=7)
            self._text(screen, "RESET TO REAL VALUES", (self.reset_button.centerx, rect.y + 6), DARK, centre=True)
            strip = pygame.Rect(rect.x, rect.y, self.reset_button.x - rect.x - 10, 28)
            pygame.draw.rect(screen, (70, 52, 14), strip, border_radius=7)
            text = banner
            while self.small.size(text)[0] > strip.width - 16 and len(text) > 10:
                text = text[:-2]
            self._text(screen, text if text == banner else text + "…", (strip.x + 8, strip.y + 6), BRIGHT)
        self.view = pygame.Rect(rect.x, rect.y + HEADER_H, rect.width, rect.height - HEADER_H)
        history = grid.history if grid is not None else None
        if history is None or len(history) < 2:
            self._text(screen, "The graphs fill as simulated minutes pass (one point a minute, the last 24 hours).",
                       (rect.x + 10, rect.y + 4), TEXT, self.font)
            return
        minutes = len(history)
        note = (f"the last 24 simulated hours, one point a minute  ·  {minutes} minutes so far  ·  "
                f"scroll for more (wheel, PgUp / PgDn)" + ("  ·  brain-limited speed" if grid.brain_limited else ""))
        if not banner:
            self._text(screen, note, (rect.x + 10, rect.y + 6), WARN if grid.brain_limited else GOOD)

        # --- The page, then its visible part ------------------------------------------------
        self.render_page(rect.width, grid, zone)
        self._clamp_scroll()
        screen.blit(self.page, self.view.topleft, pygame.Rect(0, self.scroll, self.view.width, self.view.height))
        track, thumb = self._scrollbar()
        pygame.draw.rect(screen, (22, 32, 46), track, border_radius=4)
        pygame.draw.rect(screen, (90, 110, 135), thumb, border_radius=4)

    def save_page(self, path, width, grid, zone):
        """The whole page as one image (docs and checks)."""
        self.render_page(width, grid, zone)
        pygame.image.save(self.page, path)

    def render_page(self, width, grid, zone):
        """Draw every row on the tall page surface."""
        if self.page is None or self.page.get_size() != (width, self.page_height):
            self.page = pygame.Surface((width, self.page_height))
        page = self.page
        page.fill(PAGE)
        h = grid.history
        times = list(h.times)
        s = {name: np.array(values, dtype=float) for name, values in h.series.items()}
        end = times[-1]
        start = end - np.timedelta64(24, "h")
        span = (end - start).total_seconds()
        fractions = np.array([(t - start).total_seconds() / span for t in times])

        def xs_for(area):
            return area.x + fractions * area.width

        def draw_axes(area):
            self._time_axis(page, area, end, zone)

        self._row_supply_demand(page, width, s, xs_for, draw_axes)
        self._row_nuclear_solar_flywheels(page, width, s, xs_for, draw_axes, grid)
        self._row_battery(page, width, s, xs_for, draw_axes, grid)
        self._row_frequency(page, width, s, xs_for, draw_axes, grid)
        self._row_weather(page, width, s, xs_for, draw_axes)

    # ------------------------------------------------------------------ row 1

    def _row_supply_demand(self, page, width, s, xs_for, draw_axes):
        supply, demand = self._row_areas(width, 0, 2)
        # SUPPLY: stacked, charging / absorbing below zero.
        pos = {n: np.clip(s[n], 0, None) for n in STACK}
        neg = {n: np.clip(s[n], None, 0) for n in STACK}
        top = max(float(np.max(sum(pos.values()))) * 1.08, float(np.max(s["demand"])) * 1.08, 1.0)
        bottom = min(float(np.min(sum(neg.values()))) * 1.1, 0.0)
        low, high, ticks = nice_ticks(bottom, top)
        chart = self._frame(page, supply, "SUPPLY (MW, stacked)", low, high, ticks, lambda v: f"{v:.0f}")
        draw_axes(supply)
        xs = xs_for(supply)
        for sign in (pos, neg):
            base = np.zeros(len(xs))
            for name in STACK:
                values = sign[name]
                if np.any(np.abs(values) > 1e-6):
                    self._fill(page, SOURCE_COLOURS[name], xs, chart.y(base + values), chart.y(base))
                    base = base + values
        pygame.draw.line(page, AXIS, (supply.x, chart.y(0)), (supply.right, chart.y(0)), 1)
        self._legend(page, supply.x, supply.bottom + 20, [(STACK_NAMES[n], SOURCE_COLOURS[n]) for n in STACK])

        # DEMAND: three lines and the dashed total.
        low, high, ticks = nice_ticks(0.0, float(np.max(s["demand"])) * 1.08)
        chart = self._frame(page, demand, "DEMAND (MW)", low, high, ticks, lambda v: f"{v:.0f}")
        draw_axes(demand)
        xs = xs_for(demand)
        for name in ("houses", "data_center", "utilities"):
            self._line(page, DEMAND_COLOURS[name], xs, chart.y(s[name]))
        self._line(page, TEXT, xs, chart.y(s["demand"]), dashed=True)
        self._legend(page, demand.x, demand.bottom + 20,
                     [("Houses", DEMAND_COLOURS["houses"]), ("Data center", DEMAND_COLOURS["data_center"]),
                      ("Utilities (hospital, police, school, town hall, mall)", DEMAND_COLOURS["utilities"]),
                      ("Total", TEXT)], dashed=("Total",))

    # ------------------------------------------------------------------ row 2

    def _row_nuclear_solar_flywheels(self, page, width, s, xs_for, draw_axes, grid):
        nuclear, solar, flywheels = self._row_areas(width, 1, 3)

        # NUCLEAR: output vs the brain's setpoint, the running modules' floor and rated lines.
        top = max(float(np.max(s["nuclear_rated"])), float(np.max(s["nuclear"]))) * 1.05
        low, high, ticks = nice_ticks(0.0, max(top, 1.0))
        chart = self._frame(page, nuclear, "NUCLEAR (MW)", low, high, ticks, lambda v: f"{v:.0f}")
        draw_axes(nuclear)
        xs = xs_for(nuclear)
        self._line(page, BAD, xs, chart.y(s["nuclear_rated"]), width=1, dashed=True)
        self._line(page, WARN, xs, chart.y(s["nuclear_floor"]), width=1, dashed=True)
        self._line(page, MUTED, xs, chart.y(s["nuclear_setpoint"]), width=1)
        self._line(page, SOURCE_COLOURS["nuclear"], xs, chart.y(s["nuclear"]), width=2)
        self._legend(page, nuclear.x, nuclear.bottom + 20,
                     [("Output", SOURCE_COLOURS["nuclear"]), ("Setpoint", MUTED), ("Floor", WARN),
                      ("Rated", BAD)], dashed=("Floor", "Rated"))
        # WHY say it: the floor is the REACTOR's; its steam bypass can take the electric output below it.
        self._text(page, "floor: the reactor's 50 %; steam bypass can take the output below it",
                   (nuclear.x + 6, nuclear.bottom - 17), MUTED, self.tiny)

        # ROOFTOP SOLAR: produced (fed in) with the curtailed part stacked on top.
        available = s["solar"] + s["curtailed"]
        low, high, ticks = nice_ticks(0.0, max(float(np.max(available)) * 1.1, 1.0))
        chart = self._frame(page, solar, "ROOFTOP SOLAR (MW)", low, high, ticks, lambda v: f"{v:.0f}")
        draw_axes(solar)
        xs = xs_for(solar)
        self._fill(page, SOURCE_COLOURS["solar"], xs, chart.y(s["solar"]), chart.y(np.zeros(len(xs))))
        self._fill(page, CURTAILED, xs, chart.y(available), chart.y(s["solar"]))
        self._legend(page, solar.x, solar.bottom + 20, [("Produced (fed in)", SOURCE_COLOURS["solar"]),
                                                        ("Curtailed (switched off)", CURTAILED)])

        # FLYWHEELS: the three banks' speeds, with the 50 / 70 / 95 / 100 % guides.
        chart = self._frame(page, flywheels, "FLYWHEEL SYSTEM (% of 16,000 rpm)", 45, 102, [50, 60, 70, 80, 90, 100],
                            lambda v: f"{v:.0f} %")
        draw_axes(flywheels)
        xs = xs_for(flywheels)
        for level, colour, label, left in ((50, BAD, "50 % floor", False), (70, MUTED, "70 % normal", False),
                                           (95, WARN, "95 % warning", False), (100, BAD, "100 % max", True)):
            self._guide(page, chart, level, colour, label, left)
        for name, colour in zip(("lead", "reserve_1", "reserve_2"), BANK_COLOURS):
            self._line(page, colour, xs, chart.y(s[f"speed_{name}"] * 100))
        self._legend(page, flywheels.x, flywheels.bottom + 20,
                     [("Lead", BANK_COLOURS[0]), ("Reserve 2", BANK_COLOURS[1]), ("Reserve 3", BANK_COLOURS[2])])

    # ------------------------------------------------------------------ row 3

    def _row_battery(self, page, width, s, xs_for, draw_axes, grid):
        charge, current = self._row_areas(width, 2, 2, right_axis=(1,))
        rules = grid.brain_config["controller"]["battery"]
        hard = grid.sheets["battery"]["soc_limits"]

        # BATTERY CHARGE %: rest band shaded, guide lines.
        chart = self._frame(page, charge, "BATTERY CHARGE (%)", 0, 100, [0, 10, 30, 50, 60, 80, 90, 100],
                            lambda v: f"{v:.0f} %")
        rest = rules["rest_band"]
        pygame.draw.rect(page, BAND, (charge.x + 1, chart.y(rest[1] * 100), charge.width - 2,
                                      chart.y(rest[0] * 100) - chart.y(rest[1] * 100)))
        draw_axes(charge)
        for level, colour, label, left in ((hard[0], BAD, "hard limit", False),
                                           (rules["normal_floor"], WARN, "reserve", False),
                                           (rules["before_peak"], MUTED, "before a peak", True),
                                           (hard[1], BAD, "hard limit", False)):
            self._guide(page, chart, level * 100, colour, f"{level:.0%} {label}", left)
        self._text(page, f"{rest[0]:.0%}-{rest[1]:.0%} rest band", (charge.x + 6, chart.y(rest[1] * 100) + 1),
                   MUTED, self.tiny)
        self._line(page, SOURCE_COLOURS["battery"], xs_for(charge), chart.y(s["soc"] * 100))

        # BATTERY CURRENT: I = P / V on the DC bus. + = charging (the opposite sign to battery_mw).
        volts = float(grid.sheets["battery"]["dc_bus_v"])
        rating = float(grid.sheets["battery"]["power_mw"])
        ka = -s["battery"] * 1000.0 / volts                     # MW x 1e6 / V = A; / 1000 = kA
        limit_ka = rating * 1000.0 / volts * 1.1
        low, high, ticks = nice_ticks(-limit_ka, limit_ka)
        chart = self._frame(page, current, "BATTERY CURRENT (kA)  and POWER (MW, right)", low, high, ticks,
                            lambda v: f"{v:+.0f}", right=(low * volts / 1000.0, high * volts / 1000.0,
                                                          lambda v: f"{v:+.0f} MW"))
        draw_axes(current)
        pygame.draw.line(page, AXIS, (current.x, chart.y(0)), (current.right, chart.y(0)), 1)
        self._line(page, SOURCE_COLOURS["battery"], xs_for(current), chart.y(ka))
        self._text(page, "+ charging  ·  − discharging", (current.x + 6, current.y + 4), MUTED, self.tiny)
        self._text(page, f"# ASSUMPTION: a {volts:,.0f} V DC battery bus, so I = P / V "
                         f"({rating:.0f} MW = {rating * 1000 / volts:.0f} kA)",
                   (current.x, current.bottom + 20), WARN, self.tiny)

    # ------------------------------------------------------------------ row 4

    def _row_frequency(self, page, width, s, xs_for, draw_axes, grid):
        (area,) = self._row_areas(width, 3, 1)
        bands = grid.sheets["grid"]["frequency_hz"]
        chart = self._frame(page, area, "GRID FREQUENCY (Hz): minute average, with its lowest-highest band",
                            59.4, 60.6, [59.5, 59.75, 60.0, 60.25, 60.5], lambda v: f"{v:.2f}")
        normal = bands["normal_band"]
        pygame.draw.rect(page, BAND, (area.x + 1, chart.y(normal[1]), area.width - 2, chart.y(normal[0]) - chart.y(normal[1])))
        draw_axes(area)
        for edge in bands["safe_band"]:
            self._dashed(page, BAD, chart.y(edge), area.x, area.right, width=2)
        xs = xs_for(area)
        self._fill(page, (40, 90, 140), xs, chart.y(s["hz_high"]), chart.y(s["hz_low"]))
        self._line(page, SOURCE_COLOURS["nuclear"], xs, chart.y(s["hz"]))
        low, high = bands["safe_band"]
        self._text(page, f"shaded: normal band {normal[0]}-{normal[1]} Hz  ·  red dashes: the safe band "
                         f"{low}-{high} Hz (a safety limit)", (area.right, area.y - 20), MUTED, self.tiny, right=True)

    # ------------------------------------------------------------------ row 5

    def _row_weather(self, page, width, s, xs_for, draw_axes):
        temp, sky, wet, wind = self._row_areas(width, 4, 4, right_axis=(1,))
        c = WEATHER_COLOURS

        low, high, ticks = nice_ticks(float(np.min(s["temp_c"])) - 1, float(np.max(s["temp_c"])) + 1, 4)
        chart = self._frame(page, temp, "TEMPERATURE (°C)", low, high, ticks, lambda v: f"{v:.0f}")
        draw_axes(temp)
        self._line(page, c["temp_c"], xs_for(temp), chart.y(s["temp_c"]))

        # Clouds (%) on the left axis, sunlight (W/m2) on the right: 100 % <-> 1,000 W/m2.
        chart = self._frame(page, sky, "CLOUDS (%) + SUNLIGHT (W/m², right)", 0, 100, [0, 25, 50, 75, 100],
                            lambda v: f"{v:.0f}", right=(0, 1000, lambda v: f"{v:.0f}"))
        draw_axes(sky)
        xs = xs_for(sky)
        self._fill(page, (60, 52, 34), xs, chart.y(s["sunlight"] / 10.0), chart.y(np.zeros(len(xs))))
        self._line(page, c["sunlight"], xs, chart.y(s["sunlight"] / 10.0))
        self._line(page, c["cloud_pct"], xs, chart.y(s["cloud_pct"]))
        self._legend(page, sky.x, sky.bottom + 20, [("Clouds", c["cloud_pct"]), ("Sunlight", c["sunlight"])])

        top = max(float(np.max(s["rain_mm_h"])), float(np.max(s["snow_cm_h"])), 1.0) * 1.1
        low, high, ticks = nice_ticks(0.0, top, 4)
        chart = self._frame(page, wet, "RAIN (mm/h) + SNOW (cm/h)", low, high, ticks, lambda v: f"{v:g}")
        draw_axes(wet)
        xs = xs_for(wet)
        self._fill(page, (34, 60, 96), xs, chart.y(s["rain_mm_h"]), chart.y(np.zeros(len(xs))))
        self._line(page, c["rain_mm_h"], xs, chart.y(s["rain_mm_h"]))
        self._line(page, c["snow_cm_h"], xs, chart.y(s["snow_cm_h"]), dashed=True)
        self._legend(page, wet.x, wet.bottom + 20, [("Rain", c["rain_mm_h"]), ("Snow", c["snow_cm_h"])],
                     dashed=("Snow",))

        low, high, ticks = nice_ticks(0.0, max(float(np.max(s["wind_m_s"])) * 1.15, 5.0), 4)
        chart = self._frame(page, wind, "WIND (m/s)", low, high, ticks, lambda v: f"{v:.0f}")
        draw_axes(wind)
        self._line(page, c["wind_m_s"], xs_for(wind), chart.y(s["wind_m_s"]))
