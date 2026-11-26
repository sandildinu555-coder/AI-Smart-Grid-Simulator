"""The CONTROL PANEL tab: pick the mode and run the clock; in LIVE, change the weather.

REPLAY    Recorded Houston data (2022-2024), from the first hour. No sliders:
          a recording can't be changed. Pauses at the end of the data.
LIVE      From the laptop's clock now, on generated (LSTM) weather. Four
          sliders override the weather; RESET TO REALISTIC clears them all.
SCENARIO  Coming soon: the button is drawn greyed out and ignores clicks. Its
          date pickers and presets are kept below for when it comes back.

The mode logic itself lives engine side (smart_grid.virtual_city_engine.modes.
ModeController); this file only draws it and forwards clicks.

The four sliders run 0..100 (the CLAUDE.md spec) and show real units. Each can
be AUTO (follow the generated weather) or set by hand; dragging a slider sets
it, its AUTO button hands it back.
"""

from datetime import datetime, timedelta

import pygame

from smart_grid.core.astronomy import compass_point, sky_phase
from smart_grid.core.conditions import (
    SLIDERS,
    beaufort,
    cloud_name,
    precipitation_name,
    slider_for,
)
from smart_grid.virtual_city_engine.modes import LIVE, REPLAY, SCENARIO
from ui.grid_panels import draw_brain_log

PANEL = pygame.Rect(735, 108, 515, 614)
X0 = 750

TEXT = (225, 235, 245)
MUTED = (150, 170, 190)
DISABLED = (90, 105, 120)
ACCENT = (0, 180, 220)
BUTTON = (35, 50, 70)
BUTTON_OFF = (28, 38, 52)
DARK = (12, 20, 32)
SOLAR = (255, 210, 100)
TRACK = (52, 70, 96)
WARNING = (240, 180, 90)

SCENARIO_ENABLED = False      # SCENARIO is "coming soon": shown, but not clickable

SLIDER_TITLES = {
    "cloud": ("CLOUD COVER", "0 %", "100 %"),
    "rain": ("RAIN / SNOW", "0", "50 mm/h"),
    "wind": ("WIND", "0", "35 m/s"),
    "temperature": ("TEMPERATURE", "-10 °C", "45 °C"),
}

# SCENARIO presets (kept for when SCENARIO returns): real moments in Houston's
# 2022-2024 data (local time). Every slider goes back to AUTO.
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
        self.dragging = None       # name of the slider being dragged

        # Mode buttons, in this order: REPLAY | LIVE | SCENARIO
        self.mode_buttons = {REPLAY: pygame.Rect(X0, 118, 110, 34),
                             LIVE: pygame.Rect(X0 + 118, 118, 100, 34),
                             SCENARIO: pygame.Rect(X0 + 226, 118, 130, 34)}

        # Time controls (REPLAY and LIVE)
        self.pause_button = pygame.Rect(X0, 186, 110, 32)
        self.slower_button = pygame.Rect(X0 + 118, 186, 36, 32)
        self.faster_button = pygame.Rect(X0 + 230, 186, 36, 32)
        self.reset_button = pygame.Rect(X0 + 276, 186, 90, 32)

        # LIVE: one button that hands every slider back to the generated weather
        self.realistic_button = pygame.Rect(X0, 274, 200, 26)

        # SCENARIO pickers: month, day, hour, minute (each: minus, plus). Kept, unused for now.
        self.pickers = []
        for i, unit in enumerate(("month", "day", "hour", "minute")):
            x = X0 + i * 122
            self.pickers.append((unit, pygame.Rect(x, 186, 30, 32), pygame.Rect(x + 74, 186, 30, 32)))
        self.preset_buttons = [
            pygame.Rect(X0 + (i % 3) * 164, 230 + (i // 3) * 36, 158, 30) for i in range(len(PRESETS))
        ]

        self.slider_top = {name: 312 + i * 60 for i, name in enumerate(SLIDERS)}
        self.auto_buttons = {name: pygame.Rect(1170, y - 4, 66, 24) for name, y in self.slider_top.items()}

    # ------------------------------------------------------------------

    def track(self, name):
        return pygame.Rect(X0, self.slider_top[name] + 24, 486, 8)

    def _value_from_x(self, name, x):
        t = self.track(name)
        return max(0.0, min(100.0, (x - t.x) / t.width * 100.0))

    def handle_event(self, event, modes):
        """modes: the ModeController. Returns True if the event was used by the panel."""
        controls = modes.live.controls
        if event.type == pygame.MOUSEMOTION and self.dragging:
            controls.set(self.dragging, self._value_from_x(self.dragging, event.pos[0]))
            return True

        if event.type == pygame.MOUSEBUTTONUP and self.dragging:
            self.dragging = None
            return True

        if event.type != pygame.MOUSEBUTTONDOWN or event.button != 1 or not PANEL.collidepoint(event.pos):
            return False

        pos, clock = event.pos, modes.clock

        if self.mode_buttons[REPLAY].collidepoint(pos):
            modes.start_replay()                 # always from the start of the recorded history
        elif self.mode_buttons[LIVE].collidepoint(pos):
            modes.start_live()
        elif self.mode_buttons[SCENARIO].collidepoint(pos):
            pass                                 # coming soon: SCENARIO_ENABLED is False

        elif self.pause_button.collidepoint(pos):
            clock.toggle_pause()
        elif self.slower_button.collidepoint(pos):
            clock.slower()
        elif self.faster_button.collidepoint(pos):
            clock.faster()
        elif self.reset_button.collidepoint(pos):
            clock.reset()                        # back to this mode's start

        elif modes.shows_sliders and self.realistic_button.collidepoint(pos):
            modes.reset_to_realistic()
        elif modes.shows_sliders:
            for name in SLIDERS:
                if self.auto_buttons[name].collidepoint(pos):
                    controls.set(name, None)
                    break
                if self.track(name).inflate(16, 28).collidepoint(pos):
                    controls.set(name, self._value_from_x(name, pos[0]))
                    self.dragging = name
                    break

        return True

    # --- SCENARIO (kept for later; not reachable while SCENARIO_ENABLED is False) ----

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
        """A preset is a real moment: SCENARIO will need the engine in replay mode for it."""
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
        return rect

    def _button(self, screen, rect, label, active=False, font=None, enabled=True):
        colour = ACCENT if active else BUTTON if enabled else BUTTON_OFF
        pygame.draw.rect(screen, colour, rect, border_radius=7)
        self._text(screen, label, rect.center, font or self.small, TEXT if enabled else DISABLED, centre=True)

    def draw(self, screen, modes, conditions, state, fleet, grid=None):
        """modes: the ModeController; state: the Virtual City Engine's CityState for this hour;
        grid: the live grid (control_room.LiveGrid), for the grid line and the brain log."""
        clock = modes.clock
        pygame.draw.rect(screen, (24, 36, 54), PANEL, border_radius=12)

        # --- Mode: REPLAY | LIVE | SCENARIO ---------------------------------------------
        self._button(screen, self.mode_buttons[REPLAY], "REPLAY", modes.mode == REPLAY)
        self._button(screen, self.mode_buttons[LIVE], "LIVE", modes.mode == LIVE)
        self._button(screen, self.mode_buttons[SCENARIO], "SCENARIO", enabled=SCENARIO_ENABLED)
        scenario = self.mode_buttons[SCENARIO]
        self._text(screen, "coming soon", (scenario.right + 10, scenario.centery - 6), self.tiny, DISABLED)

        # --- Time ---------------------------------------------------------------------------
        main, houston = modes.time_texts()
        rect = self._text(screen, main, (X0, 160))
        if houston:
            self._text(screen, houston, (rect.right + 10, 163), self.tiny, MUTED)

        self._button(screen, self.pause_button, "RESUME" if clock.paused else "PAUSE")
        self._button(screen, self.slower_button, "-")
        self._text(screen, f"{clock.speed}x", (X0 + 192, 202), centre=True)
        self._button(screen, self.faster_button, "+")
        self._button(screen, self.reset_button, "RESET")
        status = ("end of data" if modes.end_of_data else "clock paused" if clock.paused
                  else "brain-limited speed" if grid is not None and grid.brain_limited
                  else f"clock running, {clock.speed}x")
        self._text(screen, status, (PANEL.right - 14, 196), self.tiny, MUTED, right=True)

        events = conditions.events
        self._text(screen, modes.note, (X0, 232), self.tiny, TEXT)
        self._text(screen, f"{sky_phase(conditions.sun.elevation)}  ·  sunrise {events.sunrise:%H:%M}  ·  "
                           f"sunset {events.sunset:%H:%M} (Houston)", (X0, 252), self.tiny, MUTED)

        # --- Weather: sliders in LIVE, the recorded values in REPLAY ---------------------------
        if modes.shows_sliders:
            self._button(screen, self.realistic_button, "RESET TO REALISTIC",
                         active=not modes.live.controls.all_auto, font=self.tiny)
            self._text(screen, f"A moved slider overrides the {modes.generator_name} until reset.",
                       (self.realistic_button.right + 10, 281), self.tiny, MUTED)
            actual = {
                "cloud": conditions.cloud_fraction * 100.0,
                "rain": conditions.precip_mm_h,
                "wind": conditions.wind_speed_m_s,
                "temperature": conditions.air_temperature_c,
            }
            for name in SLIDERS:
                self._draw_slider(screen, name, modes.live.controls, conditions, actual)
        else:
            self._draw_recorded(screen, conditions, modes)

        # --- What the town feels, and what the brain decided ---------------------------------
        self._draw_readout(screen, conditions, state, fleet, grid)
        draw_brain_log(screen, self.small, self.tiny, pygame.Rect(X0 - 5, 636, 498, 82), grid)

    def _draw_recorded(self, screen, conditions, modes):
        """REPLAY: the recorded weather this hour, as text (a recording has no sliders)."""
        if modes.end_of_data:
            self._text(screen, "End of recorded data.", (X0, 276), self.small, WARNING)
        self._text(screen, "RECORDED WEATHER THIS HOUR", (X0, 312), self.small, ACCENT)
        for i, name in enumerate(SLIDERS):
            title = SLIDER_TITLES[name][0].capitalize()
            self._text(screen, f"{title}:", (X0, 344 + i * 32), self.tiny, MUTED)
            self._text(screen, self._value_text(name, conditions, modes.live.controls), (X0 + 130, 344 + i * 32),
                       self.tiny, TEXT)
        self._text(screen, "Weather sliders are in LIVE mode.", (X0, 344 + 4 * 32 + 8), self.tiny, MUTED)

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

        self._text(screen, low, (X0, track.bottom + 5), self.tiny, MUTED)
        self._text(screen, high, (track.right, track.bottom + 5), self.tiny, MUTED, right=True)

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

    def _draw_readout(self, screen, c, state, fleet, grid=None):
        box = pygame.Rect(X0 - 5, 556, 498, 76)
        pygame.draw.rect(screen, DARK, box, border_radius=8)
        self._text(screen, "THE TOWN THIS HOUR", (X0 + 6, 564), self.tiny, ACCENT)

        temps = list(state.solar.tile_cell_temp_c.values())
        panel_temp = sum(temps) / len(temps) if temps else c.air_temperature_c
        solar = state.rooftop_solar_kw
        share = solar / fleet.dc_capacity_kw * 100 if fleet.dc_capacity_kw else 0
        source = {"dataset": "recorded 2022-2024 hour", "dataset x model ratio": "recorded hour x demand model",
                  "model": "demand model on generated weather"}.get(state.demand_source, state.demand_source)

        if grid is not None and grid.status is not None:
            f = grid.flows
            supply = (f"Grid: {grid.status.frequency_hz:.3f} Hz  ·  nuclear {f['nuclear']:.1f}  ·  solar {f['solar']:.1f}"
                      f"  ·  battery {f['battery']:+.1f}  ·  flywheels {f['flywheels']:+.1f} MW", TEXT)
        else:
            supply = ("Grid: starting...", MUTED)
        lines = [
            (f"Rooftop solar: {solar / 1000:.2f} MW  ({share:.0f} % of {fleet.dc_capacity_kw / 1000:.1f} MW panels, "
             f"{panel_temp:.0f} °C)  ·  sunlight {c.ghi:.0f} W/m²", SOLAR),
            (f"Demand: houses {state.houses_kw / 1000:.2f} MW  ·  facilities {state.business_kw / 1000:.2f} MW  ·  "
             f"data center {state.data_center_kw / 1000:.1f} MW (PUE {state.data_center['pue']:.2f})", TEXT),
            supply,
        ]
        for i, (line, colour) in enumerate(lines):
            self._text(screen, line, (X0 + 6, 582 + i * 16), self.tiny, colour)
        self._text(screen, f"demand from: {source}", (box.right - 8, 564), self.tiny, MUTED, right=True)
