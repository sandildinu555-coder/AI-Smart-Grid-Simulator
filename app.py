"""Dream City: a Houston suburb on a smart grid. Run:  python app.py

The Pygame window only draws. Everything it shows comes from the engine side
(src/smart_grid): the Virtual City Engine (weather, every house tile's demand,
rooftop solar and net load, the facilities, supply and dP), the sky, and the
city layout in config/city.yaml. The Control Panel sliders become engine
overrides, so demand reacts through the demand model. Its REAL / GENERATED
switch picks the weather: Houston's real hours, or a generated year (step 5).
"""

import argparse
import sys
from datetime import datetime

import numpy as np
import pygame

from ui.camera import Camera
from smart_grid.core.clock import SimulationClock
from smart_grid.core.astronomy import moon_state, sky_phase
from smart_grid.core.city import HouseTile
from smart_grid.core.conditions import LiveWeather
from smart_grid.core.site import load_site, load_start_time
from smart_grid.core.sky import SkyModel
from smart_grid.core.conditions import cloud_percent, rain_mm_h, temperature_c, wind_m_s
from smart_grid.virtual_city_engine.engine import VirtualCityEngine
from smart_grid.virtual_city_engine.weather_generator import GeneratedWeather, load_weather_generator
from ui.city_view import CityView
from ui.control_panel import ControlPanel
from ui.lighting import Lighting
from ui.sky_panel import SkyPanel, draw_compass
from ui.weather_fx import CloudShadows, Precipitation


WINDOW_WIDTH = 1280
WINDOW_HEIGHT = 800
FPS = 60
NOMINAL_FREQUENCY_HZ = 60.0

DRAG_THRESHOLD = 5           # pixels a press must move before it counts as a drag
ZOOM_PER_WHEEL_STEP = 1.15   # one scroll notch zooms 15%
START_ZOOM_FACTOR = 1.35     # how far past "whole map" the app opens

BACKGROUND = (18, 28, 42)
HEADER_COLOUR = (12, 20, 32)
PANEL_COLOUR = (28, 42, 60)
TEXT_COLOUR = (225, 235, 245)
MUTED_COLOUR = (150, 170, 190)
ACCENT_COLOUR = (0, 180, 220)
BUTTON_COLOUR = (35, 50, 70)
SOLAR_COLOUR = (255, 210, 100)


def draw_text(screen, font, message, position, colour=TEXT_COLOUR):
    surface = font.render(message, True, colour)
    screen.blit(surface, position)


def draw_centered_text(screen, font, message, center):
    surface = font.render(message, True, TEXT_COLOUR)
    screen.blit(surface, surface.get_rect(center=center))


def draw_button(screen, font, rectangle, label, selected=False):
    colour = ACCENT_COLOUR if selected else BUTTON_COLOUR

    pygame.draw.rect(
        screen, colour, rectangle, border_radius=8
    )

    draw_centered_text(
        screen, font, label, rectangle.center
    )


def draw_wrapped_text(screen, font, message, position, width):
    x, y = position
    line = ""

    for word in message.split():
        candidate = f"{line} {word}".strip()

        if line and font.size(candidate)[0] > width:
            draw_text(screen, font, line, (x, y))
            y += font.get_linesize()
            line = word
        else:
            line = candidate

    if line:
        draw_text(screen, font, line, (x, y))
        y += font.get_linesize()

    return y


def format_power(kw):
    """1234.5 -> '1.23 MW', 60 -> '60 kW'. Keeps the sign."""
    if abs(kw) >= 1000:
        return f"{kw / 1000:.2f} MW"
    return f"{kw:.0f} kW"


COMPASS_NAMES = {"south": "S", "west": "W", "east": "E"}


def draw_inspector(screen, font, building, state, engine, summaries, tile_sun):
    panel = pygame.Rect(1070, 255, 180, 300)

    pygame.draw.rect(
        screen, HEADER_COLOUR, panel, border_radius=8
    )

    draw_text(
        screen, font, "INSPECTOR",
        (1082, 268), ACCENT_COLOUR
    )

    if building is None:
        draw_wrapped_text(
            screen, font,
            "Click a building to inspect it. Drag to move the city, scroll to zoom.",
            (1082, 300), 155
        )
        return

    tier = building.tier if building.tier is not None else "-"

    if isinstance(building, HouseTile):
        # This tile this hour, from the Virtual City Engine.
        if building.id not in summaries:
            summaries[building.id] = engine.fleet.tile_summary(building.id)
        summary = summaries[building.id]
        row = state.tiles.loc[building.id]
        i = engine.tiles.ids.index(building.id)
        roofs = ", ".join(f"{share * 100:.0f}% {COMPASS_NAMES.get(name, name)}"
                          for name, share in summary["orientation"])
        sun = tile_sun.get(building.id, 1.0)
        overhead = "sunny" if sun > 0.7 else "cloud shadow" if sun < 0.3 else "cloud edge"
        net = row["net_kw"]
        details = [
            building.name,
            f"{building.homes} homes, shed tier {tier}",
            f"Demand: {format_power(row['demand_kw'])}",
            f"Solar: {format_power(row['solar_kw'])}",
            f"Net: {format_power(net)}" + (" (exporting)" if net < 0 else ""),
            f"Panels {engine.tiles.panel_kw_per_home[i]:.1f} kW/home, "
            f"{state.solar.tile_cell_temp_c[building.id]:.0f} C",
            f"Size factor {engine.tiles.size_factors[i]:.2f}",
            f"Sky above: {overhead}",
            f"Roofs: {roofs}",
        ]
    else:
        details = [building.name, f"Type: {building.label}", f"Shed tier: {tier}"]
        if building.id in state.facilities_kw:
            details.append(f"Power: {format_power(state.facilities_kw[building.id])}")
            details.append("(Dream City dataset)" if state.mode == "replay" else "(demand model)")
        elif building.id == "data_center":
            # From its physics formula this hour (virtual_city_engine/data_center.py).
            dc = state.data_center
            cooling = (f"Cooling: {format_power(dc['cooling_kw'])}" if dc["cooling_kw"] > 0
                       else "Cooling: free (chillers off)")
            details += [f"Total: {format_power(dc['total_kw'])}",
                        f"IT: {format_power(dc['it_kw'])}",
                        cooling,
                        f"PUE: {dc['pue']:.3f}",
                        f"Outdoor: {state.weather['temp_c']:.1f} C"]
        elif building.id == "nuclear":
            details.append(f"Output: {format_power(state.nuclear_kw)} (placeholder)")
        else:
            details.append(f"Tile: {building.col}, {building.row}")

    y = 300

    for message in details:
        y = draw_wrapped_text(
            screen, font, message, (1082, y), 155
        )
        y += 2


def draw_grid_summary(screen, font, state, total_homes):
    """Supply, demand and the mismatch dP this hour, from the Virtual City Engine."""
    panel = pygame.Rect(1070, 565, 180, 155)
    pygame.draw.rect(screen, HEADER_COLOUR, panel, border_radius=8)

    delta = state.delta_kw
    lines = [
        ("GRID (ENGINE)", SOLAR_COLOUR),
        (f"Supply: {format_power(state.supply_kw)}", TEXT_COLOUR),
        (f"Demand: {format_power(state.total_demand_kw)}", TEXT_COLOUR),
        (f"  data center: {format_power(state.data_center_kw)}", MUTED_COLOUR),
        (f"dP: {'+' if delta >= 0 else ''}{format_power(delta)}",
         (120, 220, 140) if delta >= 0 else (240, 110, 110)),
        (f"Rooftop solar: {format_power(state.rooftop_solar_kw)}", SOLAR_COLOUR),
        (f"Homes: {total_homes:,}", MUTED_COLOUR),
    ]
    for i, (message, colour) in enumerate(lines):
        draw_text(screen, font, message, (1082, 573 + i * 20), colour)


def main(max_frames=None, screenshot=None, view="city", select=None, start=None, weather_source="replay"):
    """Run the app.

    max_frames  stop after that many frames (start-up checks)
    screenshot  save the last frame to this file (docs and checks)
    view        open on "city", "graphs" or "control"
    select      a building id to select at start, e.g. "homes_07"
    start       a local start time instead of config/city.yaml's, e.g. "2024-07-08 08:00"
    weather_source  "replay" (real 2022-2024 hours), or a generated year: "analog" or "lstm"
    """
    # Where and when: Dream City, Houston, on a real calendar (config/city.yaml).
    site = load_site()
    try:
        start_time = load_start_time() if start is None else             datetime.fromisoformat(start).replace(tzinfo=site.zone)
        engine = VirtualCityEngine(mode="replay", start=start_time)
    except FileNotFoundError as error:
        print(error)
        return 1
    replay = engine.replay

    pygame.init()

    screen = pygame.display.set_mode(
        (WINDOW_WIDTH, WINDOW_HEIGHT)
    )
    pygame.display.set_caption("Dream City — Houston smart grid")

    frame_clock = pygame.time.Clock()

    # The clock replays real hours, so it stays inside the dataset (2022-2024).
    simulation_clock = SimulationClock(start_time, site.timezone,
                                       earliest=replay.first_hour_utc, latest=replay.last_moment_utc)

    # The city comes from config/city.yaml (the engine read the same file); the view only draws it.
    city = engine.city

    # The sky, the live weather (real Houston hours from the engine, plus the
    # Control Panel sliders) and real rooftop solar. All engine side: no Pygame.
    weather = SkyModel(site)
    live = LiveWeather(weather, base=engine.base_weather())
    tile_summaries = {}
    tile_centres = np.array([tile.center for tile in city.house_tiles])
    tile_ids = [tile.id for tile in city.house_tiles]
    tile_sun = {}

    # The four sliders become engine overrides (real units, rounded so a drag
    # doesn't recompute the city for every pixel).
    slider_units = {"temperature": (temperature_c, 0.5), "cloud": (cloud_percent, 1.0),
                    "rain": (rain_mm_h, 0.1), "wind": (wind_m_s, 0.5)}
    applied = {}
    last_now = None

    def sync_overrides(now_utc):
        nonlocal last_now
        jumped = last_now is not None and abs((now_utc - last_now).total_seconds()) > 3 * 3600
        last_now = now_utc
        for name, (convert, step) in slider_units.items():
            slider = getattr(live.controls, name)
            value = None if slider is None else round(convert(slider) / step) * step
            if jumped and value is not None:
                engine.set_override(name, None)          # a jump in time restarts the override there
                applied.pop(name, None)
            if applied.get(name, "unset") != value:
                engine.set_override(name, value, since_utc=now_utc)
                applied[name] = value

    title_font = pygame.font.Font(None, 36)
    font = pygame.font.Font(None, 28)
    small_font = pygame.font.Font(None, 22)
    map_font = pygame.font.Font(None, 18)

    # The engine's weather (the Control Panel's REAL / ANALOG / LSTM switch):
    # "replay" = Houston's real hours; "analog" or "lstm" = a generated year from
    # that generator. Each generator is built the first time it's picked; each
    # generated year is made the first time the clock enters it, with a message.
    notice = None             # a short message shown in the footer
    weather_choice = "replay"
    generators = {}           # "analog" / "lstm" -> GeneratedWeather

    def show_busy(message):
        """Draw a 'please wait' box now: the slow step that follows blocks the window."""
        box = pygame.Rect(0, 0, 720, 70)
        box.center = (WINDOW_WIDTH // 2, WINDOW_HEIGHT // 2)
        pygame.draw.rect(screen, HEADER_COLOUR, box, border_radius=12)
        pygame.draw.rect(screen, ACCENT_COLOUR, box, 2, border_radius=12)
        draw_centered_text(screen, small_font, message, box.center)
        pygame.display.flip()
        pygame.event.pump()

    def prepare_year(now_utc):
        """Generate the clock's year before a frame needs it (with a message)."""
        year = GeneratedWeather.year_of(now_utc)
        if not engine.generator.has_year(year):
            show_busy(f"Generating {year}'s weather ({engine.generator.label}): a few seconds...")
            engine.generator.year(year)

    def switch_weather(choice):
        """choice: "replay", "analog" or "lstm"."""
        nonlocal notice, weather_choice
        if choice == weather_choice:
            return
        if choice == "replay":
            engine.set_mode("replay")
        else:
            show_busy("Loading the demand model and the weather generator...")
            if engine.demand_model is None:
                notice = "Generated weather needs the demand model: run  python scripts/train_demand.py"
                return
            if choice not in generators:
                try:
                    generators[choice] = load_weather_generator(engine.table, site, kind=choice,
                                                                clear_w_m2=engine.replay.clear_w_m2)
                except FileNotFoundError:
                    notice = "The LSTM isn't trained yet: run  python scripts/train_weather.py  (ANALOG works now)"
                    return
            engine.use_generator(generators[choice])
            prepare_year(simulation_clock.now_utc)
            engine.set_mode("generate")
        weather_choice = choice
        live.base = engine.base_weather()          # AUTO sliders follow the new weather
        notice = None

    city_view = CityView(city, map_font)
    sky_panel = SkyPanel(font, map_font)
    control_panel = ControlPanel(font, small_font, map_font)
    cloud_shadows = CloudShadows()
    precipitation = Precipitation()
    sun_paths = {}

    # Navigation tabs
    city_button = pygame.Rect(300, 20, 120, 44)
    graphs_button = pygame.Rect(430, 20, 130, 44)
    control_tab_button = pygame.Rect(570, 20, 200, 44)

    # Map and toolbar
    content_rectangle = pygame.Rect(20, 100, 1240, 630)
    map_viewport = pygame.Rect(30, 110, 1025, 600)
    control_viewport = pygame.Rect(30, 110, 690, 600)     # smaller map on the Control Panel tab

    zoom_out_button = pygame.Rect(1080, 110, 70, 44)
    zoom_in_button = pygame.Rect(1170, 110, 70, 44)
    controls_button = pygame.Rect(1080, 170, 160, 44)

    # Controls popup (City tab): quick time controls
    controls_panel = pygame.Rect(890, 235, 350, 470)
    close_controls_button = pygame.Rect(1190, 250, 35, 35)

    month_back_button = pygame.Rect(910, 318, 70, 36)
    day_back_button = pygame.Rect(985, 318, 70, 36)
    day_forward_button = pygame.Rect(1060, 318, 70, 36)
    month_forward_button = pygame.Rect(1135, 318, 75, 36)

    pause_button = pygame.Rect(910, 364, 300, 40)
    slower_button = pygame.Rect(910, 414, 65, 40)
    faster_button = pygame.Rect(1145, 414, 65, 40)
    reset_time_button = pygame.Rect(910, 464, 300, 40)

    cloud_less_button = pygame.Rect(910, 536, 65, 40)
    cloud_more_button = pygame.Rect(1145, 536, 65, 40)

    camera = Camera(
        map_viewport,
        city_view.world_width,
        city_view.world_height,
    )
    control_camera = Camera(
        control_viewport,
        city_view.world_width,
        city_view.world_height,
    )

    # Open zoomed in on the middle, so the city (not the empty land
    # around it) fills the window. Home still shows the whole map.
    camera.zoom_at(START_ZOOM_FACTOR, map_viewport.center)
    control_camera.zoom_at(1.15, control_viewport.center)

    current_view = view
    selected_building = city.get(select) if select else None

    controls_open = False
    running = True

    # Mouse dragging: hold any button on the map and move to pan.
    # A press that moves less than DRAG_THRESHOLD pixels counts as a click.
    dragging = False          # a mouse button is held down on the map
    drag_moved = False        # it has moved far enough to be a drag
    drag_button = None        # which button started it (1 left, 2 middle, 3 right)
    press_position = (0, 0)   # where the button went down
    last_drag_position = (0, 0)

    def active_camera():
        return control_camera if current_view == "control" else camera

    def over_map(position):
        """True if a window point is on the map and not under the controls popup."""
        if current_view == "control":
            return control_viewport.collidepoint(position)
        return (
            current_view == "city"
            and map_viewport.collidepoint(position)
            and not (controls_open and controls_panel.collidepoint(position))
        )

    def set_cursor(cursor):
        try:
            pygame.mouse.set_system_cursor(cursor)
        except pygame.error:
            pass   # some platforms (e.g. headless) have no system cursors

    def stop_dragging():
        nonlocal dragging, drag_moved, drag_button
        dragging = False
        drag_moved = False
        drag_button = None
        set_cursor(pygame.SYSTEM_CURSOR_ARROW)

    def change_cloud(step):
        """The City tab's quick cloud buttons set the same slider as the Control Panel."""
        current = live.controls.cloud if live.controls.cloud is not None else 0.0
        live.controls.set("cloud", current + step)

    if weather_source != "replay":
        switch_weather(weather_source)

    frames = 0
    while running:
        real_seconds = frame_clock.tick(FPS) / 1000.0
        frames += 1
        if max_frames is not None and frames > max_frames:
            break

        # ------------------------------------------
        # Input events
        # ------------------------------------------

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
                continue

            # The Control Panel's own buttons and sliders come first.
            if current_view == "control" and control_panel.handle_event(event, simulation_clock, live,
                                                                        switch_weather):
                continue

            if event.type == pygame.WINDOWFOCUSLOST:
                stop_dragging()

            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False

                elif event.key == pygame.K_SPACE:
                    simulation_clock.toggle_pause()

                elif (
                    event.key == pygame.K_HOME
                    and current_view in ("city", "control")
                ):
                    active_camera().fit_map()

            elif event.type == pygame.MOUSEBUTTONUP:
                if dragging and event.button == drag_button:
                    # Left press that never turned into a drag = a click: select.
                    if event.button == 1 and not drag_moved:
                        world_position = active_camera().screen_to_world(event.pos)
                        selected_building = city_view.building_at(
                            world_position
                        )

                    stop_dragging()

            elif event.type == pygame.MOUSEBUTTONDOWN:
                # Buttons 4 and 5 are the old-style scroll wheel; MOUSEWHEEL handles it.
                if (
                    event.button in (1, 2, 3)
                    and not dragging
                    and over_map(event.pos)
                ):
                    # Might become a drag (pan) or stay a click (select).
                    dragging = True
                    drag_moved = False
                    drag_button = event.button
                    press_position = event.pos
                    last_drag_position = event.pos

                elif event.button == 1:
                    if city_button.collidepoint(event.pos):
                        current_view = "city"

                    elif graphs_button.collidepoint(event.pos):
                        current_view = "graphs"
                        controls_open = False

                    elif control_tab_button.collidepoint(event.pos):
                        current_view = "control"
                        controls_open = False

                    elif current_view != "city":
                        pass

                    elif (
                        controls_open
                        and close_controls_button.collidepoint(event.pos)
                    ):
                        controls_open = False

                    elif controls_button.collidepoint(event.pos):
                        controls_open = not controls_open

                    elif (
                        controls_open
                        and month_back_button.collidepoint(event.pos)
                    ):
                        simulation_clock.shift_months(-1)

                    elif (
                        controls_open
                        and day_back_button.collidepoint(event.pos)
                    ):
                        simulation_clock.shift_days(-1)

                    elif (
                        controls_open
                        and day_forward_button.collidepoint(event.pos)
                    ):
                        simulation_clock.shift_days(1)

                    elif (
                        controls_open
                        and month_forward_button.collidepoint(event.pos)
                    ):
                        simulation_clock.shift_months(1)

                    elif (
                        controls_open
                        and pause_button.collidepoint(event.pos)
                    ):
                        simulation_clock.toggle_pause()

                    elif (
                        controls_open
                        and slower_button.collidepoint(event.pos)
                    ):
                        simulation_clock.slower()

                    elif (
                        controls_open
                        and faster_button.collidepoint(event.pos)
                    ):
                        simulation_clock.faster()

                    elif (
                        controls_open
                        and reset_time_button.collidepoint(event.pos)
                    ):
                        simulation_clock.reset()

                    elif (
                        controls_open
                        and cloud_less_button.collidepoint(event.pos)
                    ):
                        change_cloud(-10)

                    elif (
                        controls_open
                        and cloud_more_button.collidepoint(event.pos)
                    ):
                        change_cloud(10)

                    elif (
                        not controls_open
                        and zoom_in_button.collidepoint(event.pos)
                    ):
                        camera.zoom_at(1.2, map_viewport.center)

                    elif (
                        not controls_open
                        and zoom_out_button.collidepoint(event.pos)
                    ):
                        camera.zoom_at(1 / 1.2, map_viewport.center)

            elif event.type == pygame.MOUSEMOTION:
                if dragging:
                    if not drag_moved:
                        dx = event.pos[0] - press_position[0]
                        dy = event.pos[1] - press_position[1]

                        if dx * dx + dy * dy >= DRAG_THRESHOLD ** 2:
                            drag_moved = True
                            set_cursor(pygame.SYSTEM_CURSOR_SIZEALL)

                    if drag_moved:
                        # Move the map by how far the mouse moved since last time,
                        # so the city sticks to the cursor like paper on a desk.
                        active_camera().pan((
                            event.pos[0] - last_drag_position[0],
                            event.pos[1] - last_drag_position[1],
                        ))
                        last_drag_position = event.pos

            elif event.type == pygame.MOUSEWHEEL:
                mouse_position = pygame.mouse.get_pos()

                if over_map(mouse_position):
                    # Zoom toward the point under the cursor.
                    active_camera().zoom_at(
                        ZOOM_PER_WHEEL_STEP ** event.y,
                        mouse_position,
                    )

        # ------------------------------------------
        # Update time, the weather and rooftop solar
        # ------------------------------------------

        simulation_clock.update(real_seconds)
        now_utc = simulation_clock.now_utc
        if engine.mode == "generate":
            prepare_year(now_utc)                 # the clock may have entered a new year

        # The weather right now: the engine's hour (real or generated) plus the Control Panel sliders.
        conditions = live.step(now_utc)
        moon = moon_state(now_utc, site)

        # Passing clouds: which house tiles are in a cloud's shadow.
        partly_cloudy = 0.0 < conditions.cloud_fraction < 1.0 and conditions.dni_sun > 0
        if partly_cloudy:
            beam = 1.0 - live.shade(tile_centres[:, 0], tile_centres[:, 1], conditions)
        else:
            beam = np.full(len(tile_centres), 0.0 if conditions.cloud_fraction >= 1.0 else 1.0)
        tile_sun = dict(zip(tile_ids, beam.tolist()))

        # The city this hour: every tile's demand, rooftop solar and net load,
        # the facilities, supply and dP (computed once per sim hour, then cached).
        sync_overrides(now_utc)
        state = engine.state_at(now_utc)

        # Light the city as a sunny spot; on a partly cloudy day the moving
        # cloud shadows are drawn over it (ui/weather_fx.py).
        if partly_cloudy:
            cos_z = max(np.cos(np.radians(conditions.sun.apparent_zenith)), 0.0)
            surface_dni = conditions.dni_sun
            surface_ghi = conditions.dhi + surface_dni * cos_z
        else:
            surface_dni, surface_ghi = conditions.dni, conditions.ghi

        lighting = Lighting(
            sun_elevation=conditions.sun.elevation,
            sun_azimuth=conditions.sun.azimuth,
            ghi=surface_ghi,
            dni=surface_dni,
            dhi=conditions.dhi,
            mean_ghi=conditions.ghi,
            moon_elevation=moon.elevation,
            moon_illumination=moon.illumination,
            local_hour=simulation_clock.hour,
            cloud_fraction=conditions.cloud_fraction,
            snow_cover=conditions.ground_snow_cover,
            panel_snow=conditions.panel_snow,
            wetness=conditions.wetness,
            storm=min(1.0, conditions.precip_mm_h / 15.0),
        )

        today = conditions.local.date()
        if today not in sun_paths:
            sun_paths = {today: weather.day(today)[0].path(step_minutes=10)}

        # ------------------------------------------
        # Header and background
        # ------------------------------------------

        screen.fill(BACKGROUND)

        pygame.draw.rect(
            screen,
            HEADER_COLOUR,
            (0, 0, WINDOW_WIDTH, 85),
        )

        draw_text(
            screen, title_font,
            "DREAM CITY", (25, 22)
        )
        # Which weather the engine runs on: real hours or a generated year.
        if state.mode == "generate":
            draw_text(screen, map_font, f"GENERATED: {engine.generator.label}", (27, 54), ACCENT_COLOUR)
        else:
            draw_text(screen, map_font, "REAL weather: Houston 2022-2024", (27, 54), MUTED_COLOUR)

        draw_button(screen, font, city_button, "CITY", current_view == "city")
        draw_button(screen, font, graphs_button, "GRAPHS", current_view == "graphs")
        draw_button(screen, font, control_tab_button, "CONTROL PANEL", current_view == "control")

        draw_text(
            screen, font,
            f"{simulation_clock.date_text}  |  "
            f"{simulation_clock.time_text} {simulation_clock.zone_text}",
            (848, 8)
        )

        status = (
            "PAUSED"
            if simulation_clock.paused
            else "RUNNING"
        )

        draw_text(
            screen, small_font,
            f"{status}  |  {simulation_clock.speed}x  |  "
            f"{sky_phase(conditions.sun.elevation)}  |  "
            f"{conditions.air_temperature_c:.0f} °C, "
            f"{conditions.precip_name if conditions.precip_mm_h >= 0.05 else conditions.cloud_name}",
            (848, 36), MUTED_COLOUR
        )

        delta = state.delta_kw
        draw_text(
            screen, small_font,
            f"Supply {format_power(state.supply_kw)}  |  Demand {format_power(state.total_demand_kw)}  |  "
            f"dP {'+' if delta >= 0 else ''}{format_power(delta)}",
            (848, 60), (120, 220, 140) if delta >= 0 else (240, 110, 110)
        )

        pygame.draw.rect(
            screen,
            PANEL_COLOUR,
            content_rectangle,
            border_radius=12,
        )

        # ------------------------------------------
        # Current view
        # ------------------------------------------

        if current_view in ("city", "control"):
            view_camera = active_camera()
            city_view.draw(
                screen,
                view_camera,
                lighting,
                selected_building,
            )

            # Moving weather on top of the (cached) city picture.
            cloud_shadows.draw(screen, view_camera, city_view, live, conditions)
            precipitation.draw(screen, view_camera, conditions, real_seconds, simulation_clock.paused)

            draw_compass(
                screen,
                (view_camera.viewport.right - 52, view_camera.viewport.bottom - 50),
                map_font,
            )

        if current_view == "city":
            # Sky panel (bottom-left) over the map.
            sky_panel.draw(
                screen,
                (map_viewport.x + 10, map_viewport.bottom - 218),
                conditions,
                moon,
                sun_paths[today],
                "Dream City, Houston TX",
            )

            draw_button(
                screen, font, zoom_out_button, "-"
            )

            draw_button(
                screen, font, zoom_in_button, "+"
            )

            draw_text(
                screen, small_font,
                f"Zoom: {camera.zoom:.2f}x",
                (1080, 226), MUTED_COLOUR
            )

            draw_inspector(
                screen,
                small_font,
                selected_building,
                state,
                engine,
                tile_summaries,
                tile_sun,
            )

            draw_grid_summary(
                screen,
                small_font,
                state,
                city.total_homes,
            )

            draw_button(
                screen, font, controls_button,
                "CONTROLS", controls_open
            )

        elif current_view == "control":
            control_panel.draw(screen, simulation_clock, live, conditions, state, engine.fleet,
                               weather_choice=weather_choice,
                               weather_label=engine.generator.label if engine.generator else None)

        else:
            draw_text(
                screen, font,
                "Live graphs will be built here.",
                (45, 125)
            )

        # ------------------------------------------
        # Controls popup (City tab)
        # ------------------------------------------

        if controls_open and current_view == "city":
            pygame.draw.rect(
                screen,
                PANEL_COLOUR,
                controls_panel,
                border_radius=12,
            )

            pygame.draw.rect(
                screen,
                ACCENT_COLOUR,
                controls_panel,
                width=2,
                border_radius=12,
            )

            draw_text(
                screen, font,
                "QUICK CONTROLS", (910, 256)
            )

            draw_button(
                screen, font,
                close_controls_button, "X"
            )

            draw_text(
                screen, small_font,
                f"{simulation_clock.date_text}   "
                f"{simulation_clock.time_text} {simulation_clock.zone_text}",
                (910, 292)
            )

            draw_button(screen, small_font, month_back_button, "-1 MO")
            draw_button(screen, small_font, day_back_button, "-1 DAY")
            draw_button(screen, small_font, day_forward_button, "+1 DAY")
            draw_button(screen, small_font, month_forward_button, "+1 MO")

            draw_button(
                screen, font, pause_button,
                "RESUME" if simulation_clock.paused else "PAUSE"
            )

            draw_button(
                screen, font, slower_button, "-"
            )

            draw_button(
                screen, font, faster_button, "+"
            )

            draw_centered_text(
                screen, font,
                f"{simulation_clock.speed}x speed",
                (1060, 434)
            )

            draw_button(
                screen, font,
                reset_time_button, "RESET TIME"
            )

            draw_text(
                screen, small_font,
                "Cloud cover (all weather: CONTROL PANEL tab)", (910, 514)
            )

            draw_button(
                screen, font, cloud_less_button, "-"
            )

            draw_button(
                screen, font, cloud_more_button, "+"
            )

            cloud_label = ("AUTO" if live.controls.cloud is None
                           else f"{live.controls.cloud:.0f}%")
            draw_centered_text(
                screen, font,
                cloud_label,
                (1060, 556)
            )

            draw_text(
                screen, small_font,
                f"Rooftop solar: {state.rooftop_solar_kw / 1000:.2f} MW "
                f"of {engine.fleet.dc_capacity_kw / 1000:.1f} MW panels",
                (910, 590), SOLAR_COLOUR
            )

            draw_text(
                screen, small_font,
                f"Sunlight: {conditions.ghi:.0f} W/m2 "
                f"(clear sky {conditions.ghi_clear:.0f})",
                (910, 614), MUTED_COLOUR
            )

            draw_text(
                screen, small_font,
                f"Air {conditions.air_temperature_c:.1f} C, "
                f"wind {conditions.wind_speed_m_s:.1f} m/s",
                (910, 638), MUTED_COLOUR
            )

            events = conditions.events
            draw_text(
                screen, small_font,
                f"Sunrise {events.sunrise:%H:%M}, sunset {events.sunset:%H:%M} "
                f"({events.day_length_hours:.1f} h)",
                (910, 662), MUTED_COLOUR
            )

        # ------------------------------------------
        # Footer and completed frame
        # ------------------------------------------

        if notice:
            draw_text(screen, small_font, notice, (25, 755), (240, 180, 90))
        else:
            draw_text(
                screen,
                small_font,
                f"US reference: {NOMINAL_FREQUENCY_HZ:.1f} Hz"
                " | Drag: Move | Wheel: Zoom | Click: Inspect"
                " | Space: Pause | Home: Fit | Esc: Exit",
                (25, 755),
                MUTED_COLOUR,
            )

        pygame.display.flip()

    if screenshot:
        pygame.image.save(screen, screenshot)
    pygame.quit()
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Dream City: a Houston suburb on a smart grid.")
    parser.add_argument("--frames", type=int, default=None,
                        help="quit after this many frames (a quick start-up check)")
    parser.add_argument("--screenshot", help="save the last frame to this image file")
    parser.add_argument("--view", default="city", choices=["city", "graphs", "control"])
    parser.add_argument("--select", help="a building id to select at start, e.g. homes_07")
    parser.add_argument("--start", help='local start time, e.g. "2024-07-08 08:00"')
    parser.add_argument("--weather", default="replay", choices=["replay", "analog", "lstm"],
                        help="start on the real hours (replay) or a year generated by analog days or the LSTM")
    arguments = parser.parse_args()
    sys.exit(main(arguments.frames, arguments.screenshot, arguments.view, arguments.select, arguments.start,
                  arguments.weather))
