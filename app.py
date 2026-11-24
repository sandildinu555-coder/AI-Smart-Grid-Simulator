"""Dream City: a Houston suburb on a smart grid. Run:  python app.py

The Pygame window only draws. Everything it shows comes from the engine side
(src/smart_grid): the sky, the real Houston weather the Virtual City Engine
replays, rooftop solar, and the city layout in config/city.yaml.
"""

import argparse
import sys

import numpy as np
import pygame

from ui.camera import Camera
from smart_grid.solar.rooftop_solar import RooftopSolarFleet
from smart_grid.core.clock import SimulationClock
from smart_grid.core.astronomy import moon_state, sky_phase
from smart_grid.core.city import HouseTile, load_city
from smart_grid.core.conditions import LiveWeather
from smart_grid.core.site import load_site, load_start_time
from smart_grid.core.sky import SkyModel
from smart_grid.virtual_city_engine.engine import ReplayWeather, load_dataset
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
PV_UPDATE_SIM_SECONDS = 60   # recompute rooftop solar once per simulated minute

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


def draw_inspector(screen, font, building, pv, fleet, summaries, tile_sun):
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

    details = [
        building.name,
        f"Type: {building.label}",
        f"Shed tier: {tier}",
        f"Power: {format_power(building.power_kw)} (fake)",
    ]

    if isinstance(building, HouseTile):
        # Real rooftop solar (smart_grid.solar.rooftop_solar), for this tile's homes.
        if building.id not in summaries:
            summaries[building.id] = fleet.tile_summary(building.id)
        summary = summaries[building.id]

        pv_kw = pv.tile_ac_kw[building.id]
        top_panel, top_share = summary["panels"][0]
        roofs = ", ".join(f"{share * 100:.0f}% {COMPASS_NAMES.get(name, name)}"
                          for name, share in summary["orientation"])
        sun = tile_sun.get(building.id, 1.0)
        overhead = "sunny" if sun > 0.7 else "cloud shadow" if sun < 0.3 else "cloud edge"

        details += [
            f"Homes: {building.homes}",
            f"Solar now: {format_power(pv_kw)}",
            f"Per home: {pv_kw / building.homes:.2f} kW",
            f"Panel temp: {pv.tile_cell_temp_c[building.id]:.0f} C",
            f"Sky above: {overhead}",
            f"Panels: {top_share * 100:.0f}% {top_panel.brand} {top_panel.model.split()[0]}",
            f"Roofs: {roofs}",
        ]
    else:
        details.append(f"Tile: {building.col}, {building.row}")

    y = 300

    for message in details:
        y = draw_wrapped_text(
            screen, font, message, (1082, y), 155
        )
        y += 2


def draw_grid_summary(screen, font, balance, pv, total_homes):
    """Supply, demand and the mismatch dP (still fake), plus real rooftop solar."""
    panel = pygame.Rect(1070, 565, 180, 145)

    pygame.draw.rect(
        screen, HEADER_COLOUR, panel, border_radius=8
    )

    draw_text(
        screen, font, "GRID (FAKE DATA)",
        (1082, 574), SOLAR_COLOUR
    )

    draw_text(
        screen, font,
        f"Supply: {format_power(balance['supply_kw'])}",
        (1082, 598)
    )

    draw_text(
        screen, font,
        f"Demand: {format_power(balance['demand_kw'])}",
        (1082, 620)
    )

    delta = balance["delta_kw"]
    delta_colour = (120, 220, 140) if delta >= 0 else (240, 110, 110)

    draw_text(
        screen, font,
        f"dP: {'+' if delta >= 0 else ''}{format_power(delta)}",
        (1082, 642), delta_colour
    )

    draw_text(
        screen, font,
        f"Rooftop solar: {format_power(pv.total_ac_kw)}",
        (1082, 664), SOLAR_COLOUR
    )

    draw_text(
        screen, font,
        f"Homes: {total_homes:,}",
        (1082, 686), MUTED_COLOUR
    )


def main(max_frames=None):
    """Run the app. max_frames stops it after that many frames (for start-up checks)."""
    # Where and when: Dream City, Houston, on a real calendar (config/city.yaml).
    site = load_site()
    try:
        dataset = load_dataset()
    except FileNotFoundError as error:
        print(error)
        return 1
    replay = ReplayWeather(dataset, site)

    pygame.init()

    screen = pygame.display.set_mode(
        (WINDOW_WIDTH, WINDOW_HEIGHT)
    )
    pygame.display.set_caption("Dream City — Houston smart grid")

    frame_clock = pygame.time.Clock()

    # The clock replays real hours, so it stays inside the dataset (2022-2024).
    simulation_clock = SimulationClock(load_start_time(), site.timezone,
                                       earliest=replay.first_hour_utc, latest=replay.last_moment_utc)

    # The city comes from config/city.yaml; the view only draws it.
    city = load_city()

    # The sky, the live weather (real Houston hours from the engine, plus the
    # Control Panel sliders) and real rooftop solar. All engine side: no Pygame.
    weather = SkyModel(site)
    live = LiveWeather(weather, base=replay)
    fleet = RooftopSolarFleet.from_city(city)
    tile_summaries = {}
    tile_centres = np.array([tile.center for tile in city.house_tiles])
    tile_sun = {}
    pv = None
    pv_key = None

    title_font = pygame.font.Font(None, 36)
    font = pygame.font.Font(None, 28)
    small_font = pygame.font.Font(None, 22)
    map_font = pygame.font.Font(None, 18)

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

    current_view = "city"
    selected_building = None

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
            if current_view == "control" and control_panel.handle_event(event, simulation_clock, live):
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

        # The weather right now: the engine's real Houston hour plus the Control Panel sliders.
        conditions = live.step(now_utc)
        moon = moon_state(now_utc, site)

        # Passing clouds: which house tiles are in a cloud's shadow.
        partly_cloudy = 0.0 < conditions.cloud_fraction < 1.0 and conditions.dni_sun > 0
        if partly_cloudy:
            beam = 1.0 - live.shade(tile_centres[:, 0], tile_centres[:, 1], conditions)
        else:
            beam = np.full(len(tile_centres), 0.0 if conditions.cloud_fraction >= 1.0 else 1.0)
        tile_sun = dict(zip(fleet.tile_ids, beam.tolist()))

        # Rooftop solar for all 2,000 homes (~2 ms): every frame while cloud
        # shadows move, otherwise once per simulated minute or on any change.
        key = (
            None if partly_cloudy else int(now_utc.timestamp() // PV_UPDATE_SIM_SECONDS),
            tuple(getattr(live.controls, name) for name in ("cloud", "rain", "wind", "temperature")),
            round(conditions.panel_snow, 2), round(conditions.soiling, 3), round(conditions.albedo, 2),
        )
        if partly_cloudy or key != pv_key:
            pv = fleet.update(conditions, tile_beam=beam if partly_cloudy else None)
            pv_key = key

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
            "DREAM CITY", (25, 27)
        )

        draw_button(screen, font, city_button, "CITY", current_view == "city")
        draw_button(screen, font, graphs_button, "GRAPHS", current_view == "graphs")
        draw_button(screen, font, control_tab_button, "CONTROL PANEL", current_view == "control")

        draw_text(
            screen, font,
            f"{simulation_clock.date_text}  |  "
            f"{simulation_clock.time_text} {simulation_clock.zone_text}",
            (848, 18)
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
            (848, 50), MUTED_COLOUR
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
                pv,
                fleet,
                tile_summaries,
                tile_sun,
            )

            draw_grid_summary(
                screen,
                small_font,
                city.balance_kw(),
                pv,
                city.total_homes,
            )

            draw_button(
                screen, font, controls_button,
                "CONTROLS", controls_open
            )

        elif current_view == "control":
            control_panel.draw(screen, simulation_clock, live, conditions, pv, fleet)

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
                f"Rooftop solar: {pv.total_ac_kw / 1000:.2f} MW "
                f"of {fleet.dc_capacity_kw / 1000:.1f} MW panels",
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

    pygame.quit()
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Dream City: a Houston suburb on a smart grid.")
    parser.add_argument("--frames", type=int, default=None,
                        help="quit after this many frames (a quick start-up check)")
    sys.exit(main(parser.parse_args().frames))
