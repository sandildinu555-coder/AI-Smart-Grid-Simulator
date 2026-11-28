"""The CONTROLS window: choose a what-if weather, see it on the city, APPLY it to the graphs.

It opens ON TOP of the Graphs tab (Stage 7B).

LEFT   a live view of the city that SHOWS the chosen weather: the cloud layer
       and its shadows (more clouds = darker, thicker), animated rain, animated
       snow with white ground and roofs, and haze / fog that hides the far side
       of town as visibility drops. It uses its OWN LiveWeather (a preview), so
       the City tab never changes.
RIGHT  five sliders: TEMPERATURE, CLOUDS, WIND, RAIN, SNOW (rain and snow are
       separate). SUNLIGHT is not a slider: it follows the clouds and the time
       of day, and is shown as a read-out.
       APPLY                  re-run the last 24 h of the GRAPHS with this weather
                              (bridge/control_room/what_if.py); a progress bar shows the re-run
       RESET TO REAL VALUES   back to the real weather (bright while a what-if is active)
       CANCEL                 close, nothing changes

Only the sliders you move count: the others keep the real weather.
This file only draws and forwards clicks; the what-if itself is engine side.
"""

from __future__ import annotations

import pygame

from dream_city.time_and_sky.sun_and_moon import compass_point
from dream_city.weather.live_weather import (
    SNOW_MAX_CM_H,
    LiveWeather,
    WeatherControls,
    beaufort,
    cloud_name,
    cloud_percent,
    load_weather_settings,
    precipitation_name,
    rain_mm_h,
    slider_for,
    snow_cm_h,
    temperature_c,
    visibility_km,
    wind_m_s,
)
from bridge.control_room.what_if import WhatIfWeather
from dream_city.city_drawing.camera import Camera
from dream_city.city_drawing.day_night_lighting import lighting_for
from dream_city.city_drawing.weather_effects import CloudLayer, CloudShadows, Haze, Precipitation

WINDOW = pygame.Rect(30, 96, 1220, 648)
VIEW = pygame.Rect(WINDOW.x + 14, WINDOW.y + 44, 700, WINDOW.height - 58)
X0 = VIEW.right + 22
WIDTH = WINDOW.right - 18 - X0

TEXT = (225, 235, 245)
MUTED = (150, 170, 190)
ACCENT = (0, 180, 220)
BUTTON = (35, 50, 70)
DARK = (12, 20, 32)
PANEL = (24, 36, 54)
TRACK = (52, 70, 96)
WARN = (240, 190, 70)
BRIGHT = (255, 200, 60)
SOLAR = (255, 210, 100)

# The five sliders, top to bottom: (name, title, low label, high label, slider -> real units, format).
SLIDERS = [
    ("temperature", "TEMPERATURE", "-10 °C", "45 °C", temperature_c, lambda v: f"{v:.1f} °C"),
    ("cloud", "CLOUDS", "0 %", "100 %", cloud_percent, lambda v: f"{v:.0f} %  ({cloud_name(v / 100).lower()})"),
    ("wind", "WIND", "0", "35 m/s", wind_m_s, None),
    ("rain", "RAIN", "0", "50 mm/h", rain_mm_h,
     lambda v: "dry" if v < 0.05 else f"{v:.1f} mm/h  ({precipitation_name(v).lower()})"),
    ("snow", "SNOW", "0", f"{SNOW_MAX_CM_H:.0f} cm/h", snow_cm_h,
     lambda v: "none" if v < 0.05 else f"{v:.1f} cm/h"),
]
CONVERT = {name: convert for name, _, _, _, convert, _ in SLIDERS}


class ControlsWindow:
    """The what-if weather window.

    city_view   the app's CityView (the window draws the same city with its own camera)
    sky         the app's SkyModel (sun and clear-sky light)
    """

    def __init__(self, font, small_font, tiny_font, city_view, sky):
        self.font, self.small, self.tiny = font, small_font, tiny_font
        self.city_view = city_view
        self.sky = sky
        self.camera = Camera(VIEW, city_view.world_width, city_view.world_height)
        self.camera.zoom_at(1.2, VIEW.center)
        self.settings = load_weather_settings()
        self.shadows, self.layer, self.fall, self.haze = CloudShadows(), CloudLayer(), Precipitation(), Haze()
        self.is_open = False
        self.busy = False                     # True while a what-if re-runs (the progress bar shows)
        self.live = None                      # the PREVIEW weather (its own LiveWeather)
        self.real = {}                        # slider name -> its real position (0..100) when opened
        self.positions = {}                   # slider name -> where the slider is now
        self.touched = set()                  # sliders moved by hand
        self.dragging = None
        self._prime_needed = False
        self.conditions = None
        top = WINDOW.y + 50
        self.slider_top = {name: top + i * 66 for i, (name, *_rest) in enumerate(SLIDERS)}
        y = WINDOW.bottom - 58
        self.apply_button = pygame.Rect(X0, y, 120, 40)
        self.reset_button = pygame.Rect(X0 + 130, y, 230, 40)
        self.cancel_button = pygame.Rect(X0 + 370, y, WIDTH - 370, 40)

    # ═══════════════════════════════════════════════════════════════════
    # Open, close, reset
    # ═══════════════════════════════════════════════════════════════════

    def open(self, real_conditions, base_weather, now_utc, active: WhatIfWeather | None = None):
        """Open with the sliders at the REAL weather now (or at the active what-if's values)."""
        c = real_conditions
        self.real = {"temperature": slider_for("temperature", c.air_temperature_c),
                     "cloud": slider_for("cloud", c.cloud_fraction * 100.0),
                     "wind": slider_for("wind", c.wind_speed_m_s),
                     "rain": slider_for("rain", c.rain_mm_h),
                     "snow": slider_for("snow", c.snowfall_cm_h)}
        self.real_temperature_c = c.air_temperature_c
        self.positions = dict(self.real)
        self.touched = set()
        if active is not None:
            for name, value in (("temperature", active.temperature_c), ("cloud", active.cloud_pct),
                                ("wind", active.wind_m_s), ("rain", active.rain_mm_h), ("snow", active.snow_cm_h)):
                if value is not None:
                    self.positions[name] = slider_for(name, value)
                    self.touched.add(name)
        self.live = LiveWeather(self.sky, base=base_weather, controls=WeatherControls())
        self._sync_controls()
        self._prime_needed = True
        self.is_open, self.busy, self.dragging = True, False, None

    def close(self):
        self.is_open, self.busy, self.dragging = False, False, None

    def reset_sliders(self):
        """Every slider back to the real weather."""
        self.positions = dict(self.real)
        self.touched = set()
        self._sync_controls()
        self._prime_needed = True

    def _sync_controls(self):
        """The preview follows the moved sliders; the others stay on AUTO (the real weather)."""
        for name in self.positions:
            self.live.controls.set(name, self.positions[name] if name in self.touched else None)

    def set_value(self, name, value):
        """Move one slider to a real value (as if dragged there)."""
        self.positions[name] = slider_for(name, value)
        self.touched.add(name)
        self._sync_controls()
        self._prime_needed = True

    def chosen(self) -> WhatIfWeather:
        """The what-if weather: only the sliders that were moved."""
        value = {name: CONVERT[name](self.positions[name]) if name in self.touched else None for name in self.positions}
        return WhatIfWeather(temperature_c=value["temperature"], cloud_pct=value["cloud"], wind_m_s=value["wind"],
                             rain_mm_h=value["rain"], snow_cm_h=value["snow"],
                             real_temperature_c=self.real_temperature_c if "temperature" in self.touched else None)

    # ═══════════════════════════════════════════════════════════════════
    # Clicks and drags
    # ═══════════════════════════════════════════════════════════════════

    def track(self, name) -> pygame.Rect:
        return pygame.Rect(X0, self.slider_top[name] + 30, WIDTH, 8)

    def _set_from_x(self, name, x):
        t = self.track(name)
        self.positions[name] = max(0.0, min(100.0, (x - t.x) / t.width * 100.0))
        self.touched.add(name)
        self._sync_controls()
        self._prime_needed = True

    def handle_event(self, event, what_if_active=False):
        """Returns ("apply", WhatIfWeather), "reset", "cancel", "used" or None.
        While a what-if re-runs, only CANCEL works (the re-run then keeps going in the graphs)."""
        if event.type == pygame.MOUSEMOTION and self.dragging:
            self._set_from_x(self.dragging, event.pos[0])
            return "used"
        if event.type == pygame.MOUSEBUTTONUP and self.dragging:
            self.dragging = None
            return "used"
        if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
            return "cancel"
        if event.type != pygame.MOUSEBUTTONDOWN or event.button != 1:
            return "used" if event.type in (pygame.MOUSEBUTTONDOWN, pygame.MOUSEWHEEL) else None
        pos = event.pos
        if self.cancel_button.collidepoint(pos):
            return "cancel"
        if self.busy:
            return "used"
        if self.apply_button.collidepoint(pos):
            return ("apply", self.chosen())
        if self.reset_button.collidepoint(pos):
            self.reset_sliders()
            return "reset"
        for name in self.positions:
            if self.track(name).inflate(16, 28).collidepoint(pos):
                self._set_from_x(name, pos[0])
                self.dragging = name
                return "used"
        return "used"

    # ═══════════════════════════════════════════════════════════════════
    # Drawing
    # ═══════════════════════════════════════════════════════════════════

    def _text(self, screen, text, pos, colour=TEXT, font=None, right=False, centre=False):
        rendered = (font or self.small).render(text, True, colour)
        rect = rendered.get_rect()
        if right:
            rect.topright = pos
        elif centre:
            rect.center = pos
        else:
            rect.topleft = pos
        screen.blit(rendered, rect)
        return rect

    def _button(self, screen, rect, label, colour, text_colour=TEXT):
        pygame.draw.rect(screen, colour, rect, border_radius=8)
        self._text(screen, label, rect.center, text_colour, centre=True)

    def _prime_snow(self, now_utc):
        """Snow held for the what-if's whole day: show it as if it has been falling for a while,
        white ground and roofs at once (and none when the snow slider is back at zero)."""
        c = self.live.step(now_utc)
        snowfall = c.snowfall_cm_h if "snow" in self.touched else 0.0
        # ASSUMPTION (drawing only): the preview shows the snow of a few hours of this fall, up to 30 cm.
        depth = min(30.0, 6.0 * snowfall)
        self.live.prime(now_utc, snow_cm=depth, panel_snow=min(1.0, snowfall))
        self._prime_needed = False

    def draw(self, screen, now_utc, moon, local_hour, real_seconds, paused, progress=None, what_if_active=False):
        if not self.is_open:
            return
        dim = pygame.Surface(screen.get_size(), pygame.SRCALPHA)
        dim.fill((0, 0, 0, 140))
        screen.blit(dim, (0, 0))
        pygame.draw.rect(screen, PANEL, WINDOW, border_radius=14)
        pygame.draw.rect(screen, ACCENT, WINDOW, 2, border_radius=14)
        self._text(screen, "CONTROLS: what-if weather", (WINDOW.x + 16, WINDOW.y + 12), ACCENT, self.font)
        self._text(screen, "changes the GRAPHS only, on a copy of the world; the real city is unchanged",
                   (WINDOW.right - 16, WINDOW.y + 18), MUTED, self.tiny, right=True)

        # ═══ LEFT: the city in the chosen weather ═══
        if self._prime_needed:
            self._prime_snow(now_utc)
        c = self.conditions = self.live.step(now_utc)
        self.city_view.draw(screen, self.camera, lighting_for(c, moon, local_hour), None)
        self.shadows.draw(screen, self.camera, self.city_view, self.live, c)
        self.layer.draw(screen, self.camera, self.city_view, self.live, c)
        self.fall.draw(screen, self.camera, c, real_seconds, paused)
        seeing = visibility_km(c.rain_mm_h, c.snowfall_cm_h, c.humidity_pct, self.settings)
        self.haze.draw(screen, VIEW, c, seeing)
        pygame.draw.rect(screen, (60, 80, 105), VIEW, 1)

        # ═══ RIGHT: the sliders and the read-outs ═══
        for name, title, low, high, convert, fmt in SLIDERS:
            self._draw_slider(screen, name, title, low, high, convert, fmt, c)
        y = self.slider_top[SLIDERS[-1][0]] + 66
        box = pygame.Rect(X0 - 6, y, WIDTH + 12, 96)
        pygame.draw.rect(screen, DARK, box, border_radius=8)
        self._text(screen, f"Sunlight: {c.ghi:.0f} W/m²", (X0 + 4, y + 8), SOLAR, self.font)
        self._text(screen, "not a slider: it follows the clouds and the time of day", (X0 + 4, y + 36), MUTED, self.tiny)
        self._text(screen, f"Visibility: {seeing:.1f} km" + ("  (fog / heavy haze)" if seeing < 1.0 else
                                                             "  (haze)" if seeing < 10.0 else ""),
                   (X0 + 4, y + 56), TEXT, self.tiny)
        warning = self._snow_warning(c)
        if warning:
            self._text(screen, warning, (X0 + 4, y + 74), WARN, self.tiny)

        if self.busy and progress is not None:
            self._draw_progress(screen, progress)
        else:
            self._button(screen, self.apply_button, "APPLY", ACCENT)
            self._button(screen, self.reset_button, "RESET TO REAL VALUES", BRIGHT if what_if_active else BUTTON,
                         DARK if what_if_active else TEXT)
        self._button(screen, self.cancel_button, "CANCEL", BUTTON)

    def _snow_warning(self, c) -> str | None:
        """Pushback, physics: snow needs cold air."""
        if "snow" not in self.touched or snow_cm_h(self.positions["snow"]) < 0.05:
            return None
        if c.snow_share >= 0.999 or c.precip_mm_h <= 0:
            return None
        rain_share = 1.0 - c.snow_share
        return f"At {c.air_temperature_c:.0f} °C, {rain_share:.0%} of this snow falls as RAIN (snow needs ≤ 0 °C)"

    def _draw_slider(self, screen, name, title, low, high, convert, fmt, c):
        y = self.slider_top[name]
        moved = name in self.touched
        value = convert(self.positions[name])
        if name == "wind":
            number, label = beaufort(value)
            text = f"{value:.1f} m/s from {compass_point(c.wind_from_deg)}  (Beaufort {number}, {label.lower()})"
        else:
            text = fmt(value)
        self._text(screen, title, (X0, y), ACCENT if moved else TEXT)
        self._text(screen, text, (X0 + WIDTH, y + 1), TEXT if moved else MUTED, self.tiny, right=True)
        real = convert(self.real[name])
        real_text = "real" if not moved else f"real {fmt(real).split('  ')[0] if fmt else f'{real:.1f} m/s'}"
        self._text(screen, real_text, (X0, y + 15), MUTED, self.tiny)
        track = self.track(name)
        pygame.draw.rect(screen, TRACK, track, border_radius=4)
        filled = pygame.Rect(track.x, track.y, track.width * self.positions[name] / 100.0, track.height)
        pygame.draw.rect(screen, ACCENT if moved else (60, 120, 150), filled, border_radius=4)
        real_x = track.x + track.width * self.real[name] / 100.0
        pygame.draw.line(screen, BRIGHT, (real_x, track.y - 5), (real_x, track.bottom + 5), 2)   # the real value
        knob = (track.x + track.width * self.positions[name] / 100.0, track.centery)
        pygame.draw.circle(screen, TEXT if moved else (150, 165, 180), knob, 9)
        pygame.draw.circle(screen, ACCENT, knob, 9, 2)
        self._text(screen, low, (X0, track.bottom + 5), MUTED, self.tiny)
        self._text(screen, high, (track.right, track.bottom + 5), MUTED, self.tiny, right=True)

    def _draw_progress(self, screen, progress):
        bar = pygame.Rect(X0, self.apply_button.y - 2, 360, 18)
        pygame.draw.rect(screen, TRACK, bar, border_radius=6)
        pygame.draw.rect(screen, ACCENT, (bar.x, bar.y, bar.width * progress, bar.height), border_radius=6)
        self._text(screen, f"Re-running the last 24 h with this weather... {progress:.0%}",
                   (bar.x, bar.bottom + 4), TEXT, self.tiny)
        self._text(screen, "a copy of the world and the brain, in 30 s steps", (bar.x, bar.bottom + 18), MUTED, self.tiny)
