"""Dream City: a Houston suburb on a smart grid. Run:  python app.py

The Pygame window only draws. Everything it shows comes from the engine side
(dream_city/, smart_grid_ai/, bridge/control_room/): the Virtual City Engine (weather, every house tile's demand,
rooftop solar and net load, the facilities), the sky, the city layout in
dream_city/settings/city.yaml, and the live grid (bridge/control_room/):

    city engine (world) -> meters -> grid brain -> commands -> equipment (world)
                        -> frequency and flows -> the screen

The brain runs every simulated second, with 0.1 s physics steps, exactly like
bridge/run_stress_tests.py. If a frame can't fit all those seconds (a high
speed), the clock slows itself down and the screen says "brain-limited speed".

Two modes (Control Panel tab; dream_city/run_modes.py):
  REPLAY  (the default) recorded Houston data, 1 Jan 2022 - 31 Dec 2024
  LIVE    from the laptop's clock now, on LSTM weather
SCENARIO is shown but "coming soon". Time is controlled only from the Control Panel tab.
Neither mode has weather sliders: the real city runs on its own weather. The
Control Panel reads out the weather, the brain's forecast, today's energy and
the plan; the Graphs tab is one scrollable page of the last 24 simulated hours.
Its CONTROLS button opens the what-if window: APPLY re-runs those 24 hours on a
COPY of the world and the brain with other weather (bridge/control_room/what_if.py);
the graphs then show only the what-if until RESET TO REAL VALUES.
"""

import argparse
import sys
from datetime import datetime, timedelta

import numpy as np
import pygame

from dream_city.city_drawing.camera import Camera
from dream_city.time_and_sky.sun_and_moon import moon_state, sky_phase
from dream_city.town_map.city_layout import HouseTile
from dream_city.weather.live_weather import LiveWeather
from dream_city.time_and_sky.town_location import load_replay_start, load_site
from dream_city.time_and_sky.sunlight import SkyModel
from bridge.control_room.ai_data_feed import LiveFeed, replay_data
from bridge.control_room.live_grid import LiveGrid
from bridge.control_room.what_if import WhatIfGrid
from smart_grid_ai.ai_data_loader import load_brain_config
from dream_city.city_engine import VirtualCityEngine
from dream_city.run_modes import LIVE, ModeController
from dream_city.city_drawing.city_view import CityView
from bridge.screens.control_panel import ControlPanel
from bridge.screens.controls_window import ControlsWindow
from bridge.screens.graphs import GraphsView
from bridge.screens.grid_panels import draw_battery_bar, draw_grid_panel, equipment_items, frequency_state, MODE_COLOUR
from dream_city.city_drawing.day_night_lighting import lighting_for
from dream_city.city_drawing.sky_panel import SkyPanel, draw_compass
from dream_city.city_drawing.weather_effects import CloudShadows, Precipitation


WINDOW_WIDTH = 1280
WINDOW_HEIGHT = 800
FPS = 60
MAX_FRAME_SECONDS = 0.25     # one frame never moves the clock by more than this much real time
CATCH_UP_FRAME_S = 0.3       # while a what-if re-runs 24 h, each frame gives it this much time x its
                             # budget fraction (bridge/settings/grid.yaml app.what_if_budget_fraction)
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


def draw_wrapped_text(screen, font, message, position, width, colour=TEXT_COLOUR):
    x, y = position
    line = ""

    for word in message.split():
        candidate = f"{line} {word}".strip()

        if line and font.size(candidate)[0] > width:
            draw_text(screen, font, line, (x, y), colour)
            y += font.get_linesize()
            line = word
        else:
            line = candidate

    if line:
        draw_text(screen, font, line, (x, y), colour)
        y += font.get_linesize()

    return y


def format_power(kw):
    """1234.5 -> '1.23 MW', 60 -> '60 kW'. Keeps the sign."""
    if abs(kw) >= 1000:
        return f"{kw / 1000:.2f} MW"
    return f"{kw:.0f} kW"


# The right-hand column on the City tab: the zoom label, the inspector, the GRID panel.
RIGHT_X = 975
INSPECTOR_PANEL = pygame.Rect(RIGHT_X, 138, 275, 348)
SUMMARY_PANEL = pygame.Rect(RIGHT_X, 492, 275, 236)
SHED_TIERS = {1: "1 (never cut)", 2: "2", 3: "3 (cut first)"}


def draw_items(screen, title_font, font, panel, title, items):
    """A titled list: each item a bullet label, its value on the next line, indented.
    items: [(label, value), ...]. Long values wrap inside the panel."""
    pygame.draw.rect(screen, HEADER_COLOUR, panel, border_radius=8)
    x, y = panel.x + 12, panel.y + 10
    draw_text(screen, title_font, title, (x, y), ACCENT_COLOUR)
    y += title_font.get_linesize() + 6
    for label, value in items:
        pygame.draw.circle(screen, MUTED_COLOUR, (x + 4, y + font.get_linesize() // 2 - 1), 3)
        y = draw_wrapped_text(screen, font, label, (x + 14, y), panel.width - 34, MUTED_COLOUR)
        y = draw_wrapped_text(screen, font, value, (x + 28, y), panel.width - 48)
        y += 6
    return y


def house_tile_items(building, state, engine, tile_sun):
    """The inspector's items for one house tile, this hour (from the Virtual City Engine)."""
    row = state.tiles.loc[building.id]
    i = engine.tiles.ids.index(building.id)
    panel_kw = engine.tiles.panel_kw_per_home[i]
    sun = tile_sun.get(building.id, 1.0)
    sky = "sunny" if sun > 0.7 else "cloud shadow" if sun < 0.3 else "cloud edge"
    return [
        ("Number of homes", f"{building.homes}"),
        ("Electricity demand", format_power(row["demand_kw"])),
        ("Solar energy generation", f"{format_power(row['solar_kw'])} (right now)"),
        ("Solar panel power", f"{panel_kw:.1f} kW per home · {format_power(panel_kw * building.homes)} total"),
        ("Sky above", sky),
        ("Size factor", f"{engine.tiles.size_factors[i]:.2f}"),
    ]


def building_items(building, state, grid=None):
    """The inspector's items for any other building (the same information as before, in full words).
    The utility's equipment (nuclear plant, flywheels, battery) shows the live grid's numbers."""
    equipment = equipment_items(building.id, grid)
    if equipment is not None:
        return equipment
    items = [("Type", building.label)]
    if building.tier is not None:
        items.append(("Load-shedding tier", SHED_TIERS.get(building.tier, str(building.tier))))
    if building.id in state.facilities_kw:
        items.append(("Electricity demand", format_power(state.facilities_kw[building.id])))
        items.append(("Source", "Dream City dataset (recorded)" if state.mode == "replay" else "demand model"))
    elif building.id == "data_center":
        # From its physics formula this hour (dream_city/electricity_use/data_center_power.py).
        dc = state.data_center
        cooling = format_power(dc["cooling_kw"]) if dc["cooling_kw"] > 0 else "free (chillers off)"
        items += [("Total power", format_power(dc["total_kw"])),
                  ("Server power (IT)", format_power(dc["it_kw"])),
                  ("Cooling", cooling),
                  ("Power usage effectiveness (PUE)", f"{dc['pue']:.3f}"),
                  ("Outdoor temperature", f"{state.weather['temp_c']:.1f} °C")]
    else:
        items.append(("Map tile", f"column {building.col}, row {building.row}"))
    return items


def draw_inspector(screen, title_font, font, building, state, engine, tile_sun, grid=None):
    if building is None:
        panel = INSPECTOR_PANEL
        pygame.draw.rect(screen, HEADER_COLOUR, panel, border_radius=8)
        draw_text(screen, title_font, "INSPECTOR", (panel.x + 12, panel.y + 10), ACCENT_COLOUR)
        draw_wrapped_text(screen, font, "Click a building to inspect it. Drag to move the city, scroll to zoom.",
                          (panel.x + 12, panel.y + 46), panel.width - 24)
        return
    items = (house_tile_items(building, state, engine, tile_sun) if isinstance(building, HouseTile)
             else building_items(building, state, grid))
    bottom = draw_items(screen, title_font, font, INSPECTOR_PANEL, building.name, items)
    if building.id == "battery" and grid is not None and grid.status is not None:
        draw_battery_bar(screen, pygame.Rect(INSPECTOR_PANEL.x + 14, bottom + 4, INSPECTOR_PANEL.width - 28, 14),
                         grid, font)


def parse_controls(spec):
    """'cloud=80,dtemp=+8,rain=5,snow=2,wind=10' -> {name: (value, is_offset)} (developer option).
    temp=-3 sets -3 C; dtemp=+8 means 8 C warmer than the real temperature now."""
    names = {"temp": "temperature", "dtemp": "temperature", "cloud": "cloud", "wind": "wind", "rain": "rain",
             "snow": "snow"}
    chosen = {}
    for part in filter(None, (spec or "").split(",")):
        key, value = (text.strip() for text in part.split("="))
        chosen[names[key]] = (float(value), key == "dtemp")
    return chosen


def main(max_frames=None, screenshot=None, view="city", select=None, start=None, mode="replay",
         generator="lstm", warmup_hours=0.0, graphs_page=None, controls=None, apply=False):
    """Run the app.

    max_frames  stop after that many frames (start-up checks)
    screenshot  save the last frame to this file (docs and checks)
    view        open on "city", "graphs" or "control"
    select      a building id to select at start, e.g. "homes_07"
    start       developer option: open REPLAY at this Houston time instead of
                dream_city/settings/city.yaml's replay_start, e.g. "2024-07-08 08:00"
                (pressing REPLAY in the app still goes back to replay_start)
    mode        "replay" (the default: recorded data) or "live" (the laptop's clock)
    generator   LIVE's weather: "lstm" (the default) or "analog" (analog days, for comparisons)
    warmup_hours developer option: before the window opens, run the grid this many simulated
                hours from the start (as fast as it can), so the Graphs tab has a history
    graphs_page save the WHOLE Graphs page (every row, not just the visible part) to this file
    controls    developer option: open the CONTROLS window with these sliders moved, e.g.
                "cloud=80,dtemp=+8" (dtemp: a change from the real temperature; temp: a value)
    apply       with controls: press APPLY at once (the what-if re-runs, then the graphs show it)
    """
    # Where and when: Dream City, Houston (dream_city/settings/city.yaml).
    site = load_site()
    replay_start = load_replay_start()
    try:
        engine = VirtualCityEngine(mode="replay", start=replay_start)
    except FileNotFoundError as error:
        print(error)
        return 1

    pygame.init()

    screen = pygame.display.set_mode(
        (WINDOW_WIDTH, WINDOW_HEIGHT)
    )
    pygame.display.set_caption("Dream City — Houston smart grid")

    frame_clock = pygame.time.Clock()

    title_font = pygame.font.Font(None, 36)
    font = pygame.font.Font(None, 28)
    small_font = pygame.font.Font(None, 22)
    map_font = pygame.font.Font(None, 18)

    def show_busy(message):
        """Draw a 'please wait' box now: the slow step that follows blocks the window."""
        box = pygame.Rect(0, 0, 720, 70)
        box.center = (WINDOW_WIDTH // 2, WINDOW_HEIGHT // 2)
        pygame.draw.rect(screen, HEADER_COLOUR, box, border_radius=12)
        pygame.draw.rect(screen, ACCENT_COLOUR, box, 2, border_radius=12)
        draw_centered_text(screen, small_font, message, box.center)
        pygame.display.flip()
        pygame.event.pump()

    # The city comes from dream_city/settings/city.yaml (the engine read the same file); the view only draws it.
    city = engine.city

    # The sky, the live weather (the engine's hours plus the Control Panel sliders)
    # and rooftop solar. All engine side: no Pygame.
    weather = SkyModel(site)
    live = LiveWeather(weather, base=engine.base_weather())
    tile_centres = np.array([tile.center for tile in city.house_tiles])
    tile_ids = [tile.id for tile in city.house_tiles]
    tile_sun = {}

    # REPLAY / LIVE: the clock, the engine's mode and the sliders as engine
    # overrides (dream_city/run_modes.py). The app opens on REPLAY.
    modes = ModeController(engine, live, replay_start, generator_kind=generator, busy=show_busy)
    simulation_clock = modes.clock
    if mode == "live":
        modes.start_live()
    elif start is not None:
        # Developer option: this run's REPLAY opens at another recorded hour.
        simulation_clock.jump_to(datetime.fromisoformat(start))

    # THE LIVE GRID: the brain and the equipment, second by second (bridge/control_room/).
    # REPLAY: the brain reads smart_grid_ai/data_for_the_ai/. LIVE: the world builds the same tables from the
    # generated year (LiveFeed). The brain only ever gets those tables and the meters.
    brain_config = load_brain_config()
    show_busy("Loading the grid brain's meter log and forecaster...")
    try:
        replay_tables = replay_data(brain_config)
    except FileNotFoundError as error:
        print(error)
        pygame.quit()
        return 1
    live_feed = None

    def brain_data_for(t):
        nonlocal live_feed
        if modes.mode == LIVE:
            if live_feed is None:
                live_feed = LiveFeed(engine, brain_config, busy=show_busy)
            return live_feed.update(t)
        return replay_tables

    grid = LiveGrid(engine, brain_data_for, brain_config=brain_config)
    graphs_view = GraphsView(font, small_font, map_font)
    footer_note, footer_until = None, 0.0       # a short message for the footer (real seconds left)
    if warmup_hours > 0:
        show_busy(f"Running the grid for {warmup_hours:g} simulated hours...")
        begin = simulation_clock.now_utc
        grid.advance(begin)
        # WHY an hour at a time: one jump of more than restart_after_jump_h would start the grid afresh.
        for hour in range(1, int(np.ceil(warmup_hours)) + 1):
            grid.advance(begin + timedelta(hours=min(hour, warmup_hours)))
        simulation_clock.jump_to(grid.t.to_pydatetime())

    city_view = CityView(city, map_font)
    sky_panel = SkyPanel(font, map_font)
    control_panel = ControlPanel(font, small_font, map_font)
    cloud_shadows = CloudShadows()
    precipitation = Precipitation()
    # THE WHAT-IF: the CONTROLS window (on top of the Graphs tab) and the copy it starts.
    controls_window = ControlsWindow(font, small_font, map_font, city_view, weather)
    what_if = None
    pending_controls = parse_controls(controls) if controls else None
    conditions = None

    def start_what_if(chosen):
        """APPLY: a copy of the world + the brain re-runs the last 24 h with the chosen weather."""
        if not chosen.changed:
            controls_window.close()
            return None
        controls_window.busy = True
        return WhatIfGrid(grid, chosen, grid.t)
    sun_paths = {}

    # Navigation tabs
    city_button = pygame.Rect(300, 20, 120, 44)
    graphs_button = pygame.Rect(430, 20, 130, 44)
    control_tab_button = pygame.Rect(570, 20, 200, 44)

    # The map. Time is controlled only from the Control Panel tab.
    content_rectangle = pygame.Rect(20, 100, 1240, 630)
    map_viewport = pygame.Rect(30, 110, RIGHT_X - 45, 600)     # ends 15 px left of the inspector
    control_viewport = pygame.Rect(30, 110, 690, 600)     # smaller map on the Control Panel tab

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
        """True if a window point is on the current tab's map."""
        if current_view == "control":
            return control_viewport.collidepoint(position)
        return current_view == "city" and map_viewport.collidepoint(position)

    def set_cursor(cursor):
        try:
            pygame.mouse.set_cursor(cursor)
        except pygame.error:
            pass   # some platforms (e.g. headless) have no system cursors

    def stop_dragging():
        nonlocal dragging, drag_moved, drag_button
        dragging = False
        drag_moved = False
        drag_button = None
        set_cursor(pygame.SYSTEM_CURSOR_ARROW)

    frames = 0
    while running:
        # WHY at most 0.25 s: a frame that hung (a slow start, a busy message, the warmup) must not
        # jump the clock by hours: the grid would have to start afresh and lose its history.
        real_seconds = min(frame_clock.tick(FPS) / 1000.0, MAX_FRAME_SECONDS)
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

            # The CONTROLS window sits on top of everything while it is open.
            if controls_window.is_open:
                action = controls_window.handle_event(event, what_if is not None)
                if action == "cancel":
                    controls_window.close()
                elif action == "reset":
                    what_if = None                # the graphs show the real simulation again
                elif isinstance(action, tuple):
                    what_if = start_what_if(action[1])
                if action is not None:
                    continue

            # The Control Panel's own buttons come first.
            if current_view == "control" and control_panel.handle_event(event, modes):
                continue

            # The Graphs page: scrolling, and the CONTROLS button (the what-if window: Stage 7B).
            if current_view == "graphs":
                used = graphs_view.handle_event(event)
                if used == "controls" and conditions is not None:
                    # WHY now: the what-if needs the demand model (~3 s to load); load it while the
                    # sliders are being chosen, not after APPLY (the re-run must take ~5 s).
                    if engine._demand_model is None:
                        show_busy("Loading the demand model for the what-if weather...")
                        engine.demand_model
                    controls_window.open(conditions, engine.base_weather(), simulation_clock.now_utc,
                                         what_if.chosen if what_if is not None else None)
                elif used == "reset":
                    what_if = None
                if used:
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

                    elif control_tab_button.collidepoint(event.pos):
                        current_view = "control"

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

        # The clock moves, a new LSTM year is written if the clock entered one, and
        # the sliders become engine overrides (all in ModeController.update).
        now_utc = modes.update(real_seconds)

        # The grid catches up with the clock: every simulated second, brain + 0.1 s physics.
        # If this frame's budget runs out first, the clock waits for the grid (brain-limited speed).
        # WHY the frame's real length: a frame that took longer to draw gives the grid more time too.
        if not grid.advance(now_utc, frame_seconds=max(real_seconds, 1.0 / FPS)):
            simulation_clock.jump_to(grid.t.to_pydatetime())
            now_utc = simulation_clock.now_utc

        # The what-if copy: catch up with the real grid (a progress bar), then follow it.
        # A real restart (a mode change, RESET, a jump) ends it: it no longer belongs to this grid.
        if what_if is not None:
            if what_if.stale:
                what_if = None
                controls_window.close()
                footer_note, footer_until = "The what-if ended: the real grid started again.", 4.0
            else:
                catching_up = not what_if.caught_up
                what_if.advance(grid.t, frame_seconds=CATCH_UP_FRAME_S if catching_up else max(real_seconds, 1.0 / FPS))
                if catching_up and what_if.caught_up:
                    controls_window.close()

        # The weather right now: the engine's hour (recorded or generated).
        conditions = live.step(now_utc)
        if pending_controls is not None:
            # Developer option (--controls): open the window with these sliders, maybe APPLY at once.
            controls_window.open(conditions, engine.base_weather(), now_utc)
            for name, (value, offset) in pending_controls.items():
                controls_window.set_value(name, conditions.air_temperature_c + value if offset else value)
            if apply:
                what_if = start_what_if(controls_window.chosen())
            pending_controls = None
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
        state = engine.state_at(now_utc)

        # Light the city as a sunny spot; on a partly cloudy day the moving
        # cloud shadows are drawn over it (dream_city/city_drawing/weather_effects.py, day_night_lighting.lighting_for).
        lighting = lighting_for(conditions, moon, simulation_clock.hour)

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
        # Which mode the app is in: REPLAY (recorded data) or LIVE (generated weather).
        draw_text(screen, map_font, modes.label, (27, 54),
                  ACCENT_COLOUR if modes.mode == LIVE else MUTED_COLOUR)

        draw_button(screen, font, city_button, "CITY", current_view == "city")
        draw_button(screen, font, graphs_button, "GRAPHS", current_view == "graphs")
        draw_button(screen, font, control_tab_button, "CONTROL PANEL", current_view == "control")

        # REPLAY: Houston's time. LIVE: the laptop's local time and zone, plus Houston's.
        main_time, houston_time = modes.time_texts()
        time_surface = font.render(main_time, True, TEXT_COLOUR)
        screen.blit(time_surface, (790, 8))
        if houston_time:
            draw_text(screen, small_font, houston_time, (790 + time_surface.get_width() + 10, 12), MUTED_COLOUR)

        status = (
            "END OF DATA" if modes.end_of_data
            else "PAUSED" if simulation_clock.paused
            else "RUNNING"
        )

        speed = f"{simulation_clock.speed}x (brain-limited)" if grid.brain_limited else f"{simulation_clock.speed}x"
        draw_text(
            screen, small_font,
            f"{status}  |  {speed}  |  "
            f"{sky_phase(conditions.sun.elevation)}  |  "
            f"{conditions.air_temperature_c:.0f} °C, "
            f"{conditions.precip_name if conditions.precip_mm_h >= 0.05 else conditions.cloud_name}",
            (790, 36), MUTED_COLOUR
        )

        # The top bar shows the grid's frequency (and the brain's mode), not a mismatch any more.
        if grid.status is not None:
            hz = grid.status.frequency_hz
            word, colour = frequency_state(hz, grid.sheets["grid"]["frequency_hz"])
            x = 790
            for text, colour in ((f"{hz:.3f} Hz ({word})", colour),
                                 (f"  |  demand {grid.flows['demand']:.1f} MW  |  brain ", MUTED_COLOUR),
                                 (grid.brain_mode.upper(), MODE_COLOUR.get(grid.brain_mode, TEXT_COLOUR))):
                draw_text(screen, small_font, text, (x, 60), colour)
                x += small_font.size(text)[0]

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

            draw_text(
                screen, small_font,
                f"Zoom: {camera.zoom:.2f}x",
                (RIGHT_X, 114), MUTED_COLOUR
            )

            draw_inspector(
                screen,
                font,
                small_font,
                selected_building,
                state,
                engine,
                tile_sun,
                grid,
            )

            draw_grid_panel(screen, font, small_font, SUMMARY_PANEL, grid)

        elif current_view == "control":
            control_panel.draw(screen, modes, conditions, state, engine.fleet, grid)

        else:
            # While a what-if is active (and caught up) the graphs show ONLY its numbers.
            showing = what_if if what_if is not None and what_if.caught_up else None
            banner = (f"WHAT-IF ACTIVE: {showing.chosen.describe()} (graphs only, the real city is unchanged)"
                      if showing is not None else None)
            graphs_view.draw(screen, content_rectangle.inflate(-20, -20), showing or grid, site.timezone, banner)

        controls_window.draw(screen, now_utc, moon, simulation_clock.hour, real_seconds, simulation_clock.paused,
                             what_if.progress if what_if is not None and controls_window.busy else None,
                             what_if is not None)

        # ------------------------------------------
        # Footer and completed frame
        # ------------------------------------------

        footer_until = max(footer_until - real_seconds, 0.0)
        notice = (modes.notice or ("End of recorded data." if modes.end_of_data else None)
                  or (footer_note if footer_until > 0 else None))
        if notice:
            draw_text(screen, small_font, notice, (25, 755), (240, 180, 90))
        else:
            draw_text(
                screen,
                small_font,
                f"US nominal: {NOMINAL_FREQUENCY_HZ:.0f} Hz"
                " | Drag: Move | Wheel: Zoom | Click: Inspect"
                " | Space: Pause | Home: Fit | Time: Control Panel tab | Esc: Exit",
                (25, 755),
                MUTED_COLOUR,
            )

        pygame.display.flip()

    if screenshot:
        pygame.image.save(screen, screenshot)
    if graphs_page and len(grid.history) >= 2:
        shown = what_if if what_if is not None and what_if.caught_up else grid
        graphs_view.save_page(graphs_page, content_rectangle.inflate(-20, -20).width, shown, site.timezone)
    pygame.quit()
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Dream City: a Houston suburb on a smart grid.")
    parser.add_argument("--frames", type=int, default=None,
                        help="quit after this many frames (a quick start-up check)")
    parser.add_argument("--screenshot", help="save the last frame to this image file")
    parser.add_argument("--view", default="city", choices=["city", "graphs", "control"])
    parser.add_argument("--select", help="a building id to select at start, e.g. homes_07")
    parser.add_argument("--mode", default="replay", choices=["replay", "live"],
                        help="replay: recorded Houston data from 1 Jan 2022 (default); live: from the laptop's clock")
    parser.add_argument("--generator", default="lstm", choices=["lstm", "analog"],
                        help="LIVE's weather: the LSTM (default) or analog days (the baseline, for comparisons)")
    parser.add_argument("--start", help='developer option: open REPLAY at this Houston time, e.g. "2024-07-08 08:00"')
    parser.add_argument("--warmup", type=float, default=0.0,
                        help="developer option: run the grid this many simulated hours before opening (graphs)")
    parser.add_argument("--graphs-page", help="save the whole Graphs page (every row) to this image file")
    parser.add_argument("--controls", help='developer option: open the CONTROLS window with these sliders, '
                                           'e.g. "cloud=80,dtemp=+8,rain=5,snow=2,wind=10"')
    parser.add_argument("--apply", action="store_true", help="with --controls: press APPLY at once")
    arguments = parser.parse_args()
    sys.exit(main(arguments.frames, arguments.screenshot, arguments.view, arguments.select, arguments.start,
                  arguments.mode, arguments.generator, arguments.warmup, arguments.graphs_page,
                  arguments.controls, arguments.apply))
