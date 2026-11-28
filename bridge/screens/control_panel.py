"""The CONTROL PANEL tab: pick the mode, run the clock, and read how the grid is doing.

REPLAY    Recorded Houston data (2022-2024), from the first hour. Pauses at
          the end of the data.
LIVE      From the laptop's clock now, on generated (LSTM) weather.
SCENARIO  Coming soon: the button is drawn greyed out and ignores clicks. Its
          date pickers and presets are kept below for when it comes back.

No weather sliders here (Stage 7A). WHY: you can't change the weather of a
running grid. "What if it were cloudier?" is asked from the Graphs tab's
CONTROLS window, on a copy of the world; the real city never changes.

Everything below the time controls is READ-ONLY, in four boxes:
  CURRENT WEATHER      what the town has right now
  FORECAST VS ACTUAL   the brain's forecast of today's nuclear need, and its error so far
  ENERGY TODAY         MWh since midnight (Houston time)
  THE PLAN             modules, the battery's target, the next planned change
and the brain's last decisions (BRAIN LOG).

The mode logic lives engine side (dream_city.run_modes.
ModeController) and the numbers in bridge.control_room (LiveGrid and
grid_report); this file only draws them and forwards clicks.
"""

from datetime import datetime, timedelta

import pygame

from dream_city.time_and_sky.sun_and_moon import compass_point, sky_phase
from dream_city.weather.live_weather import beaufort, cloud_name, precipitation_name
from dream_city.run_modes import LIVE, REPLAY, SCENARIO
from bridge.screens.grid_panels import BAD, GOOD, WARN, draw_brain_log

PANEL = pygame.Rect(735, 108, 515, 614)
X0 = 750
BOX_WIDTH = 498

TEXT = (225, 235, 245)
MUTED = (150, 170, 190)
DISABLED = (90, 105, 120)
ACCENT = (0, 180, 220)
BUTTON = (35, 50, 70)
BUTTON_OFF = (28, 38, 52)
DARK = (12, 20, 32)
SOLAR = (255, 210, 100)
WARNING = (240, 180, 90)

SCENARIO_ENABLED = False      # SCENARIO is "coming soon": shown, but not clickable

# SCENARIO presets (kept for when SCENARIO returns): real moments in Houston's
# 2022-2024 data (local time).
PRESETS = [
    ("Clear summer noon", "2024-06-08 13:00"),      # 4 % cloud, 1,002 W/m2
    ("Passing clouds", "2024-04-10 14:00"),         # 60 % cloud
    ("Hurricane Beryl", "2024-07-08 08:00"),        # landfall morning
    ("Record heat", "2023-08-27 15:00"),            # 44.6 C in the grid cell
    ("Winter Storm Elliott", "2022-12-23 07:00"),   # -8.8 C two hours earlier
    ("January 2024 freeze", "2024-01-16 07:00"),
]

# The energy box: (label, ledger name, colour), in two columns.
ENERGY_ROWS = [("Nuclear", "nuclear", TEXT), ("Rooftop solar", "solar", SOLAR),
               ("Battery out (discharged)", "battery_out", TEXT), ("Battery in (charged)", "battery_in", TEXT),
               ("Solar curtailed", "curtailed", WARNING), ("Steam dumped", "steam_dumped", WARNING),
               ("Energy not delivered", "not_delivered", BAD)]


class ControlPanel:
    def __init__(self, font, small_font, tiny_font):
        self.font, self.small, self.tiny = font, small_font, tiny_font

        # Mode buttons, in this order: REPLAY | LIVE | SCENARIO
        self.mode_buttons = {REPLAY: pygame.Rect(X0, 118, 110, 34),
                             LIVE: pygame.Rect(X0 + 118, 118, 100, 34),
                             SCENARIO: pygame.Rect(X0 + 226, 118, 130, 34)}

        # Time controls (REPLAY and LIVE)
        self.pause_button = pygame.Rect(X0, 186, 110, 32)
        self.slower_button = pygame.Rect(X0 + 118, 186, 36, 32)
        self.faster_button = pygame.Rect(X0 + 230, 186, 36, 32)
        self.reset_button = pygame.Rect(X0 + 276, 186, 90, 32)

        # SCENARIO pickers: month, day, hour, minute (each: minus, plus). Kept, unused for now.
        self.pickers = []
        for i, unit in enumerate(("month", "day", "hour", "minute")):
            x = X0 + i * 122
            self.pickers.append((unit, pygame.Rect(x, 186, 30, 32), pygame.Rect(x + 74, 186, 30, 32)))
        self.preset_buttons = [
            pygame.Rect(X0 + (i % 3) * 164, 230 + (i // 3) * 36, 158, 30) for i in range(len(PRESETS))
        ]

    # ------------------------------------------------------------------ clicks

    def handle_event(self, event, modes):
        """modes: the ModeController. Returns True if the event was used by the panel."""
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

    def _preset(self, pos, clock):
        """A preset is a real moment: SCENARIO will need the engine in replay mode for it."""
        for rect, (_, when) in zip(self.preset_buttons, PRESETS):
            if rect.collidepoint(pos):
                clock.jump_to(datetime.fromisoformat(when))
                clock.paused = True
                return True
        return False

    # ------------------------------------------------------------------ drawing helpers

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

    def _box(self, screen, y, title, lines, note=None):
        """A dark read-only box: a title, then lines of (text, colour) or two-column
        rows of ((left text, colour), (right text, colour)). Returns the y below it."""
        step = self.tiny.get_linesize() + 3
        box = pygame.Rect(X0 - 5, y, BOX_WIDTH, 26 + step * len(lines))
        pygame.draw.rect(screen, DARK, box, border_radius=8)
        self._text(screen, title, (X0 + 6, y + 7), self.tiny, ACCENT)
        if note:
            self._text(screen, note, (box.right - 8, y + 7), self.tiny, MUTED, right=True)
        for i, line in enumerate(lines):
            row_y = y + 24 + i * step
            if isinstance(line[0], tuple):
                for column, (text, colour) in enumerate(line):
                    self._text(screen, text, (X0 + 6 + column * (BOX_WIDTH // 2), row_y), self.tiny, colour)
            else:
                self._text(screen, line[0], (X0 + 6, row_y), self.tiny, line[1])
        return box.bottom + 6

    # ------------------------------------------------------------------ the tab

    def draw(self, screen, modes, conditions, state, fleet, grid=None):
        """modes: the ModeController; conditions: the weather right now (core.conditions.Conditions);
        state: the Virtual City Engine's CityState for this hour; grid: the live grid
        (control_room.LiveGrid), for the forecast, the energy, the plan and the brain log."""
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
        self._text(screen, status, (PANEL.right - 14, 196), self.tiny, WARNING if modes.end_of_data else MUTED,
                   right=True)
        self._text(screen, modes.note, (X0, 228), self.tiny, TEXT)

        # --- The four read-only boxes, then the brain log ------------------------------------
        y = 248
        y = self._box(screen, y, "CURRENT WEATHER", self._weather_lines(conditions, state),
                      note="what-if weather: Graphs tab, CONTROLS")
        y = self._box(screen, y, "FORECAST VS ACTUAL  (nuclear need, MW)", self._forecast_lines(grid))
        y = self._box(screen, y, "ENERGY TODAY  (MWh since 00:00 Houston)", self._energy_lines(grid))
        self._box(screen, y, "THE PLAN  (the brain's, made at 00:00)", self._plan_lines(grid))
        draw_brain_log(screen, self.small, self.tiny, pygame.Rect(X0 - 5, 636, BOX_WIDTH, 82), grid)

    # ------------------------------------------------------------------ the boxes' lines

    @staticmethod
    def _weather_lines(c, state):
        fahrenheit = c.air_temperature_c * 9 / 5 + 32
        number, label = beaufort(c.wind_speed_m_s)
        if c.rain_mm_h >= 0.05:
            rain = f"{c.rain_mm_h:.1f} mm/h ({precipitation_name(c.rain_mm_h, 0.0).lower()})"
        else:
            rain = "dry"
        snow = f"{c.snowfall_cm_h:.1f} cm/h falling" if c.snowfall_cm_h >= 0.05 else "none falling"
        if c.ground_snow_cm >= 0.5:
            snow += f", {c.ground_snow_cm:.0f} cm on the ground"
        events = c.events
        return [
            (f"Temperature {c.air_temperature_c:.1f} °C / {fahrenheit:.0f} °F   ·   "
             f"wind {c.wind_speed_m_s:.1f} m/s from {compass_point(c.wind_from_deg)} "
             f"(Beaufort {number}, {label.lower()})", TEXT),
            (f"Clouds {c.cloud_fraction * 100:.0f} % ({cloud_name(c.cloud_fraction).lower()})   ·   "
             f"sunlight {c.ghi:.0f} W/m²", SOLAR),
            (f"Rain {rain}   ·   snow {snow}", TEXT),
            (f"{sky_phase(c.sun.elevation)}  ·  sunrise {events.sunrise:%H:%M}  ·  sunset {events.sunset:%H:%M}"
             f"  ·  weather: {'recorded' if state.mode == 'replay' else 'generated'}", MUTED),
        ]

    @staticmethod
    def _forecast_lines(grid):
        report = grid.forecast_report() if grid is not None else None
        if report is None:
            return [("No plan for today yet (the brain plans at 00:00).", MUTED)]
        now = (f"{report.now_actual_mw:.1f} MW measured so far" if report.now_actual_mw is not None
               else "nothing measured yet")
        if report.mae_mw is None:
            error = ("Error so far: none yet (the first whole hour isn't over)", MUTED)
        else:
            side = "above" if report.bias_mw >= 0 else "below"
            good, poor = grid.sheets["app"]["forecast_error_colours_mw"]      # bridge/settings/grid.yaml
            colour = GOOD if report.mae_mw < good else WARN if report.mae_mw < poor else BAD
            error = (f"Error so far ({report.hours_done} h): {report.mae_mw:.2f} MW on average; "
                     f"the need ran {abs(report.bias_mw):.2f} MW {side} the forecast", colour)
        return [
            (f"Forecast today: peak {report.forecast_peak_mw:.1f} MW, {report.forecast_mwh:.0f} MWh in all", TEXT),
            (f"This hour: forecast {report.now_forecast_mw:.1f} MW, {now}", TEXT),
            error,
        ]

    @staticmethod
    def _energy_lines(grid):
        if grid is None or grid.energy is None:
            return [("Starting the grid...", MUTED)]
        mwh = grid.energy.mwh
        cells = [(f"{label}: {mwh[name]:.1f}", colour if mwh[name] > 0.05 or colour is not BAD else MUTED)
                 for label, name, colour in ENERGY_ROWS]
        cells.append(("", MUTED))
        return [(cells[i], cells[i + 1]) for i in range(0, len(cells), 2)]

    @staticmethod
    def _plan_lines(grid):
        report = grid.plan_report() if grid is not None else None
        if report is None:
            return [("No plan yet.", MUTED)]
        low, high = report.band_now
        rest_top = float(grid.brain_config["controller"]["battery"]["rest_band"][1])
        if report.top_target > rest_top + 0.005:
            charge = f"{report.top_target:.0%} by {report.top_target_hour:02d}:00 (charged before the forecast peak)"
        else:
            charge = "no charge planned before a peak today"
        return [
            (f"Reactor modules: {report.modules_today} of {report.modules_total} today "
             f"({report.modules_online} on the grid now)  ·  tomorrow: decided at 00:00", TEXT),
            (f"Battery target: {low:.0%}-{high:.0%} now  ·  {charge}", TEXT),
            (f"Next planned change: {report.next_change}", TEXT),
        ]
