"""The CONTROL PANEL tab: change the weather, live or as a scenario.

LIVE      the clock keeps running; the sliders change the weather now.
SCENARIO  the clock pauses; pick a date and time (or a preset) and set the
          sliders, then study that moment.

Four sliders run 0..100 (the CLAUDE.md spec) and show real units. Each can be
AUTO (follow the engine's weather: the real Houston hour being replayed) or
set by hand; dragging a slider sets it, the AUTO button hands it back.
"""

from datetime import datetime, timedelta

import pygame

from smart_grid.core.astronomy import compass_point, sky_phase
from smart_grid.core.conditions import (
    SLIDERS,
    beaufort,
    cloud_name,
    precipitation_name,
    rain_mm_h,
    slider_for,
)

PANEL = pygame.Rect(735, 108, 515, 614)
X0 = 750

TEXT = (225, 235, 245)
MUTED = (150, 170, 190)
ACCENT = (0, 180, 220)
BUTTON = (35, 50, 70)
DARK = (12, 20, 32)
SOLAR = (255, 210, 100)
TRACK = (52, 70, 96)

SLIDER_TITLES = {
    "cloud": ("CLOUD COVER", "0 %", "100 %"),
    "rain": ("RAIN / SNOW", "0", "50 mm/h"),
    "wind": ("WIND", "0", "35 m/s"),
    "temperature": ("TEMPERATURE", "-10 °C", "45 °C"),
}

# Real moments in Houston's 2022-2024 data (local time). Every slider goes back
# to AUTO, so you see the hour exactly as it happened.
AUTO_ALL = {"cloud": None, "rain": None, "wind": None, "temperature": None}
PRESETS = [
    ("Clear summer noon", "2024-06-08 13:00", AUTO_ALL, None),      # 4 % cloud, 1,002 W/m2
    ("Passing clouds", "2024-04-10 14:00", AUTO_ALL, None),         # 60 % cloud
    ("Hurricane Beryl", "2024-07-08 08:00", AUTO_ALL, None),        # landfall morning
    ("Record heat", "2023-08-27 15:00", AUTO_ALL, None),            # 44.6 C in the grid cell
    ("Winter Storm Elliott", "2022-12-23 07:00", AUTO_ALL, None),   # -8.8 C two hours earlier
    ("January 2024 freeze", "2024-01-16 07:00", AUTO_ALL, None),
]


class ControlPanel:
    def __init__(self, font, small_font, tiny_font):
        self.font, self.small, self.tiny = font, small_font, tiny_font
        self.mode = "live"
        self.dragging = None       # name of the slider being dragged

        self.live_button = pygame.Rect(X0, 118, 110, 34)
        self.scenario_button = pygame.Rect(X0 + 118, 118, 140, 34)

        # LIVE time controls
        self.pause_button = pygame.Rect(X0, 186, 110, 32)
        self.slower_button = pygame.Rect(X0 + 118, 186, 36, 32)
        self.faster_button = pygame.Rect(X0 + 230, 186, 36, 32)
        self.reset_button = pygame.Rect(X0 + 276, 186, 110, 32)

        # SCENARIO pickers: month, day, hour, minute (each: minus, plus)
        self.pickers = []
        for i, unit in enumerate(("month", "day", "hour", "minute")):
            x = X0 + i * 122
            self.pickers.append((unit, pygame.Rect(x, 186, 30, 32), pygame.Rect(x + 74, 186, 30, 32)))

        self.preset_buttons = [
            pygame.Rect(X0 + (i % 3) * 164, 230 + (i // 3) * 36, 158, 30) for i in range(len(PRESETS))
        ]

        self.slider_top = {name: 308 + i * 62 for i, name in enumerate(SLIDERS)}
        self.auto_buttons = {name: pygame.Rect(1170, y - 4, 66, 24) for name, y in self.slider_top.items()}

    # ------------------------------------------------------------------

    def track(self, name):
        return pygame.Rect(X0, self.slider_top[name] + 30, 486, 8)

    def _value_from_x(self, name, x):
        t = self.track(name)
        return max(0.0, min(100.0, (x - t.x) / t.width * 100.0))

    def handle_event(self, event, clock, live):
        """Returns True if the event was used by the panel."""
        if event.type == pygame.MOUSEMOTION and self.dragging:
            live.controls.set(self.dragging, self._value_from_x(self.dragging, event.pos[0]))
            return True

        if event.type == pygame.MOUSEBUTTONUP and self.dragging:
            self.dragging = None
            return True

        if event.type != pygame.MOUSEBUTTONDOWN or event.button != 1 or not PANEL.collidepoint(event.pos):
            return False

        pos = event.pos

        if self.live_button.collidepoint(pos):
            self.mode = "live"
            clock.paused = False
        elif self.scenario_button.collidepoint(pos):
            self.mode = "scenario"
            clock.paused = True

        elif self.mode == "live" and self.pause_button.collidepoint(pos):
            clock.toggle_pause()
        elif self.mode == "live" and self.slower_button.collidepoint(pos):
            clock.slower()
        elif self.mode == "live" and self.faster_button.collidepoint(pos):
            clock.faster()
        elif self.mode == "live" and self.reset_button.collidepoint(pos):
            clock.reset()

        elif self.mode == "scenario" and self._pick(pos, clock):
            pass
        elif self.mode == "scenario" and self._preset(pos, clock, live):
            pass

        else:
            for name in SLIDERS:
                if self.auto_buttons[name].collidepoint(pos):
                    live.controls.set(name, None)
                    break
                if self.track(name).inflate(16, 28).collidepoint(pos):
                    live.controls.set(name, self._value_from_x(name, pos[0]))
                    self.dragging = name
                    break

        return True

    def _pick(self, pos, clock):
        for unit, minus, plus in self.pickers:
            step = -1 if minus.collidepoint(pos) else 1 if plus.collidepoint(pos) else 0
            if not step:
                continue
            if unit == "month":
                clock.shift_months(step)
            elif unit == "day":
                clock.shift_days(step)
            else:
                wall = clock.now.replace(tzinfo=None)
                change = timedelta(hours=step) if unit == "hour" else timedelta(minutes=15 * step)
                clock.jump_to(wall + change)
            return True
        return False

    def _preset(self, pos, clock, live):
        for rect, (_, when, weather, start) in zip(self.preset_buttons, PRESETS):
            if rect.collidepoint(pos):
                clock.jump_to(datetime.fromisoformat(when))
                clock.paused = True
                for name, value in weather.items():
                    live.controls.set(name, None if value is None else slider_for(name, value))
                if start:
                    live.prime(clock.now_utc, **start)
                return True
        return False

    # ------------------------------------------------------------------

    def _text(self, screen, message, pos, font=None, colour=TEXT, right=False, centre=False):
        surface = (font or self.small).render(message, True, colour)
        rect = surface.get_rect()
        if right:
            rect.topright = pos
        elif centre:
            rect.center = pos
        else:
            rect.topleft = pos
        screen.blit(surface, rect)

    def _button(self, screen, rect, label, active=False, font=None):
        pygame.draw.rect(screen, ACCENT if active else BUTTON, rect, border_radius=7)
        self._text(screen, label, rect.center, font or self.small, centre=True)

    def draw(self, screen, clock, live, conditions, state, fleet):
        """state: the Virtual City Engine's CityState for this hour."""
        pygame.draw.rect(screen, (24, 36, 54), PANEL, border_radius=12)

        # --- Mode -------------------------------------------------------------
        self._button(screen, self.live_button, "LIVE", self.mode == "live")
        self._button(screen, self.scenario_button, "SCENARIO", self.mode == "scenario")
        status = "clock paused" if clock.paused else f"clock running, {clock.speed}x"
        self._text(screen, status, (PANEL.right - 14, 127), self.tiny, MUTED, right=True)

        # --- Time ---------------------------------------------------------------
        self._text(screen, f"{clock.date_text}   {clock.time_text} {clock.zone_text}", (X0, 162))
        if self.mode == "live":
            self._button(screen, self.pause_button, "RESUME" if clock.paused else "PAUSE")
            self._button(screen, self.slower_button, "-")
            self._text(screen, f"{clock.speed}x", (X0 + 192, 202), centre=True)
            self._button(screen, self.faster_button, "+")
            self._button(screen, self.reset_button, "RESET")

            events = conditions.events
            lines = [
                f"{sky_phase(conditions.sun.elevation)}  ·  sunrise {events.sunrise:%H:%M}  ·  "
                f"sunset {events.sunset:%H:%M}",
                "Sliders change the weather now; time keeps running.",
                "SCENARIO: jump to any moment or a preset (time pauses).",
            ]
            for i, line in enumerate(lines):
                self._text(screen, line, (X0, 234 + i * 20), self.tiny, MUTED if i else TEXT)
        else:
            now = clock.now
            values = (now.strftime("%b"), now.strftime("%d"), now.strftime("%H h"), now.strftime(":%M"))
            for (unit, minus, plus), value in zip(self.pickers, values):
                self._button(screen, minus, "-")
                self._text(screen, value, (minus.right + 22, 202), centre=True)
                self._button(screen, plus, "+")
            for rect, (label, *_rest) in zip(self.preset_buttons, PRESETS):
                self._button(screen, rect, label, font=self.tiny)

        # --- Sliders --------------------------------------------------------------
        actual = {
            "cloud": conditions.cloud_fraction * 100.0,
            "rain": conditions.precip_mm_h,
            "wind": conditions.wind_speed_m_s,
            "temperature": conditions.air_temperature_c,
        }
        for name in SLIDERS:
            self._draw_slider(screen, name, live.controls, conditions, actual)

        # --- What the town feels ------------------------------------------------------
        self._draw_readout(screen, conditions, state, fleet)

    def _draw_slider(self, screen, name, controls, conditions, actual):
        y = self.slider_top[name]
        title, low, high = SLIDER_TITLES[name]
        auto = controls.is_auto(name)

        self._text(screen, title, (X0, y - 2), self.small, ACCENT)
        self._text(screen, self._value_text(name, conditions, controls), (1160, y - 1), self.tiny, TEXT, right=True)
        self._button(screen, self.auto_buttons[name], "AUTO", auto, self.tiny)

        track = self.track(name)
        pygame.draw.rect(screen, TRACK, track, border_radius=4)
        position = slider_for(name, actual[name]) if auto else getattr(controls, name)
        filled = pygame.Rect(track.x, track.y, track.width * position / 100.0, track.height)
        pygame.draw.rect(screen, (60, 120, 150) if auto else ACCENT, filled, border_radius=4)

        knob = (track.x + track.width * position / 100.0, track.centery)
        if auto:
            pygame.draw.circle(screen, (120, 140, 160), knob, 9, 2)
        else:
            pygame.draw.circle(screen, TEXT, knob, 10)
            pygame.draw.circle(screen, ACCENT, knob, 10, 2)

        self._text(screen, low, (X0, track.bottom + 6), self.tiny, MUTED)
        self._text(screen, high, (track.right, track.bottom + 6), self.tiny, MUTED, right=True)

    @staticmethod
    def _value_text(name, c, controls):
        if name == "cloud":
            note = "  (rain clouds)" if c.precip_mm_h > 0 and (controls.cloud or 0) < c.cloud_fraction * 100 else ""
            return f"{c.cloud_fraction * 100:.0f} %  {cloud_name(c.cloud_fraction)}{note}"
        if name == "rain":
            if c.precip_mm_h < 0.05:
                return "Dry"
            return f"{c.precip_mm_h:.1f} mm/h  {precipitation_name(c.precip_mm_h, c.snow_share)}"
        if name == "wind":
            number, label = beaufort(c.wind_speed_m_s)
            return (f"{c.wind_speed_m_s:.1f} m/s from {compass_point(c.wind_from_deg)}  ·  "
                    f"Beaufort {number} {label.lower()}")
        fahrenheit = c.air_temperature_c * 9 / 5 + 32
        return f"{c.air_temperature_c:.1f} °C  /  {fahrenheit:.0f} °F"

    def _draw_readout(self, screen, c, state, fleet):
        box = pygame.Rect(X0 - 5, 556, 498, 158)
        pygame.draw.rect(screen, DARK, box, border_radius=8)
        self._text(screen, "WHAT THE TOWN DOES THIS HOUR (ENGINE)", (X0 + 6, 564), self.tiny, ACCENT)

        temps = list(state.solar.tile_cell_temp_c.values())
        panel_temp = sum(temps) / len(temps) if temps else c.air_temperature_c
        solar = state.rooftop_solar_kw
        share = solar / fleet.dc_capacity_kw * 100 if fleet.dc_capacity_kw else 0
        source = {"dataset": "real 2022-2024 hour", "dataset x model ratio": "real hour x demand model (slider)",
                  "model": "demand model (generated weather)"}.get(state.demand_source, state.demand_source)

        lines = [
            (f"Rooftop solar: {solar / 1000:.2f} MW  ({share:.0f} % of {fleet.dc_capacity_kw / 1000:.1f} MW panels, "
             f"{panel_temp:.0f} °C)", SOLAR),
            (f"Demand: houses {state.houses_kw / 1000:.2f} MW  ·  facilities {state.business_kw / 1000:.2f} MW  ·  "
             f"data center {state.data_center_kw / 1000:.0f} MW", TEXT),
            (f"Supply {state.supply_kw / 1000:.2f} MW  ·  demand {state.total_demand_kw / 1000:.2f} MW  ·  "
             f"dP {state.delta_kw / 1000:+.2f} MW", TEXT),
            (f"Sunlight: {c.ghi:.0f} W/m²  (clear sky {c.ghi_clear:.0f})  ·  {c.cloud_name}  ·  "
             f"humidity {c.humidity_pct:.0f} %", TEXT),
            (f"Demand from: {source}", MUTED),
        ]
        for i, (line, colour) in enumerate(lines):
            self._text(screen, line, (X0 + 6, 586 + i * 24), self.tiny, colour)
