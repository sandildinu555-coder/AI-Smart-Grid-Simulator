import pygame

from camera import Camera
from simulation_clock import SimulationClock
from solar_model import RooftopSolarModel
from world_map import (
    WORLD_WIDTH,
    WORLD_HEIGHT,
    BUILDINGS,
    draw_world,
    get_building_at,
)


WINDOW_WIDTH = 1280
WINDOW_HEIGHT = 800
FPS = 60
NOMINAL_FREQUENCY_HZ = 60.0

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


def draw_inspector(screen, font, building, solar_reading):
    panel = pygame.Rect(1070, 305, 180, 245)

    pygame.draw.rect(
        screen, HEADER_COLOUR, panel, border_radius=8
    )

    draw_text(
        screen, font, "INSPECTOR",
        (1082, 320), ACCENT_COLOUR
    )

    if building is None:
        draw_wrapped_text(
            screen, font,
            "Choose SELECT, then click a building.",
            (1082, 355), 155
        )
        return

    rectangle = building["rect"]

    details = [
        f"Name: {building['name']}",
        f"Type: {building['category']}",
        f"Solar roof: {'Yes' if building['solar'] else 'No'}",
    ]

    if building["category"] == "Home" and building["solar"]:
        details.append(
            f"PV available: "
            f"{solar_reading['per_home_ac_kw']:.2f} kW"
        )

    details.append(
        f"Map pixels: {rectangle.x}, {rectangle.y}"
    )

    y = 355

    for message in details:
        y = draw_wrapped_text(
            screen, font, message, (1082, y), 155
        )
        y += 5


def draw_solar_summary(
    screen,
    font,
    solar_reading,
    solar_home_count,
):
    panel = pygame.Rect(1070, 565, 180, 145)

    pygame.draw.rect(
        screen, HEADER_COLOUR, panel, border_radius=8
    )

    draw_text(
        screen, font, "ROOFTOP SOLAR",
        (1082, 578), SOLAR_COLOUR
    )

    draw_text(
        screen, font,
        f"{solar_reading['ac_power_kw']:.1f} kW available",
        (1082, 610)
    )

    draw_text(
        screen, font,
        f"Cloud: {solar_reading['cloud_cover_percent']:.0f}%",
        (1082, 640), MUTED_COLOUR
    )

    draw_text(
        screen, font,
        f"Solar homes: {solar_home_count}",
        (1082, 670), MUTED_COLOUR
    )


def main():
    pygame.init()

    screen = pygame.display.set_mode(
        (WINDOW_WIDTH, WINDOW_HEIGHT)
    )
    pygame.display.set_caption("Smart Grid City — US Grid")

    frame_clock = pygame.time.Clock()
    simulation_clock = SimulationClock()

    # Count the solar-equipped homes in the actual map.
    solar_home_count = sum(
        1
        for building in BUILDINGS
        if (
            building["category"] == "Home"
            and building["solar"]
        )
    )

    solar_model = RooftopSolarModel(
        home_count=solar_home_count
    )
    cloud_cover_percent = 0.0

    title_font = pygame.font.Font(None, 36)
    font = pygame.font.Font(None, 28)
    small_font = pygame.font.Font(None, 22)
    map_font = pygame.font.Font(None, 18)

    # Navigation
    city_button = pygame.Rect(520, 20, 140, 44)
    graphs_button = pygame.Rect(675, 20, 140, 44)

    # Map and toolbar
    content_rectangle = pygame.Rect(20, 100, 1240, 630)
    map_viewport = pygame.Rect(175, 110, 880, 600)

    select_button = pygame.Rect(35, 110, 115, 44)
    pan_button = pygame.Rect(35, 165, 115, 44)

    zoom_out_button = pygame.Rect(1080, 110, 70, 44)
    zoom_in_button = pygame.Rect(1170, 110, 70, 44)
    controls_button = pygame.Rect(1080, 170, 160, 44)

    # Controls popup
    controls_panel = pygame.Rect(890, 235, 350, 470)
    close_controls_button = pygame.Rect(1190, 250, 35, 35)

    pause_button = pygame.Rect(910, 330, 300, 42)
    slower_button = pygame.Rect(910, 395, 65, 42)
    faster_button = pygame.Rect(1145, 395, 65, 42)
    reset_time_button = pygame.Rect(910, 465, 300, 42)

    cloud_less_button = pygame.Rect(910, 555, 65, 42)
    cloud_more_button = pygame.Rect(1145, 555, 65, 42)

    camera = Camera(
        map_viewport,
        WORLD_WIDTH,
        WORLD_HEIGHT,
    )

    current_view = "city"
    current_tool = "select"
    selected_building = None

    controls_open = False
    dragging = False
    running = True

    while running:
        real_seconds = frame_clock.tick(FPS) / 1000.0

        # ------------------------------------------
        # Input events
        # ------------------------------------------

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

            elif event.type == pygame.WINDOWFOCUSLOST:
                dragging = False

            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False

                elif event.key == pygame.K_SPACE:
                    simulation_clock.toggle_pause()

                elif (
                    event.key == pygame.K_HOME
                    and current_view == "city"
                    and not controls_open
                ):
                    camera.fit_map()

            elif event.type == pygame.MOUSEBUTTONUP:
                if event.button == 1:
                    dragging = False

            elif event.type == pygame.MOUSEBUTTONDOWN:
                if event.button == 1:
                    dragging = False

                    if (
                        controls_open
                        and close_controls_button.collidepoint(event.pos)
                    ):
                        controls_open = False

                    elif controls_button.collidepoint(event.pos):
                        controls_open = not controls_open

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
                        cloud_cover_percent = max(
                            0.0,
                            cloud_cover_percent - 10.0,
                        )

                    elif (
                        controls_open
                        and cloud_more_button.collidepoint(event.pos)
                    ):
                        cloud_cover_percent = min(
                            100.0,
                            cloud_cover_percent + 10.0,
                        )

                    elif (
                        controls_open
                        and controls_panel.collidepoint(event.pos)
                    ):
                        pass

                    elif city_button.collidepoint(event.pos):
                        current_view = "city"

                    elif graphs_button.collidepoint(event.pos):
                        current_view = "graphs"

                    elif current_view == "city":
                        if select_button.collidepoint(event.pos):
                            current_tool = "select"

                        elif pan_button.collidepoint(event.pos):
                            current_tool = "pan"

                        elif (
                            not controls_open
                            and zoom_in_button.collidepoint(event.pos)
                        ):
                            camera.zoom_at(
                                1.2, map_viewport.center
                            )

                        elif (
                            not controls_open
                            and zoom_out_button.collidepoint(event.pos)
                        ):
                            camera.zoom_at(
                                1 / 1.2,
                                map_viewport.center,
                            )

                        elif (
                            not controls_open
                            and map_viewport.collidepoint(event.pos)
                        ):
                            if current_tool == "pan":
                                dragging = True

                            elif current_tool == "select":
                                world_position = (
                                    camera.screen_to_world(event.pos)
                                )
                                selected_building = get_building_at(
                                    world_position
                                )

            elif event.type == pygame.MOUSEMOTION:
                if (
                    dragging
                    and current_view == "city"
                    and not controls_open
                ):
                    camera.pan(event.rel)

            elif event.type == pygame.MOUSEWHEEL:
                mouse_position = pygame.mouse.get_pos()

                if (
                    current_view == "city"
                    and not controls_open
                    and map_viewport.collidepoint(mouse_position)
                ):
                    camera.zoom_at(
                        1.15 ** event.y,
                        mouse_position,
                    )

        # ------------------------------------------
        # Update time and calculate available solar
        # ------------------------------------------

        simulation_clock.update(real_seconds)

        hour = (
            simulation_clock.total_seconds / 3600.0
        ) % 24

        solar_reading = solar_model.calculate(
            hour=hour,
            cloud_cover_percent=cloud_cover_percent,
        )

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
            "SMART GRID CITY", (25, 27)
        )

        draw_button(
            screen, font, city_button,
            "CITY", current_view == "city"
        )

        draw_button(
            screen, font, graphs_button,
            "GRAPHS", current_view == "graphs"
        )

        draw_text(
            screen, font,
            f"Day {simulation_clock.day}"
            f"  |  {simulation_clock.time_text}",
            (925, 18)
        )

        status = (
            "PAUSED"
            if simulation_clock.paused
            else "RUNNING"
        )

        draw_text(
            screen, small_font,
            f"{status}  |  {simulation_clock.speed}x",
            (925, 50), MUTED_COLOUR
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

        if current_view == "city":
            draw_world(
                screen,
                camera,
                map_font,
                selected_building,
            )

            draw_button(
                screen, font, select_button,
                "SELECT", current_tool == "select"
            )

            draw_button(
                screen, font, pan_button,
                "PAN", current_tool == "pan"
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
                (1080, 230), MUTED_COLOUR
            )

            draw_text(
                screen, small_font,
                "Home: Fit map",
                (1080, 260), MUTED_COLOUR
            )

            draw_inspector(
                screen,
                small_font,
                selected_building,
                solar_reading,
            )

            draw_solar_summary(
                screen,
                small_font,
                solar_reading,
                solar_home_count,
            )

        else:
            draw_text(
                screen, font,
                "Live graphs will be built here.",
                (45, 125)
            )

        draw_button(
            screen, font, controls_button,
            "CONTROLS", controls_open
        )

        # ------------------------------------------
        # Controls popup
        # ------------------------------------------

        if controls_open:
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
                "SCENARIO CONTROLS", (910, 260)
            )

            draw_button(
                screen, font,
                close_controls_button, "X"
            )

            draw_text(
                screen, small_font,
                f"Time: {simulation_clock.time_text}",
                (910, 300)
            )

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
                (1060, 416)
            )

            draw_button(
                screen, font,
                reset_time_button, "RESET TIME"
            )

            draw_text(
                screen, small_font,
                "Cloud cover", (910, 525)
            )

            draw_button(
                screen, font, cloud_less_button, "-"
            )

            draw_button(
                screen, font, cloud_more_button, "+"
            )

            draw_centered_text(
                screen, font,
                f"{cloud_cover_percent:.0f}%",
                (1060, 576)
            )

            draw_text(
                screen, small_font,
                f"PV available: "
                f"{solar_reading['ac_power_kw'] / 1000:.3f} MW",
                (910, 625), SOLAR_COLOUR
            )

            draw_text(
                screen, small_font,
                f"Irradiance: "
                f"{solar_reading['irradiance_w_m2']:.0f} W/m2",
                (910, 655), MUTED_COLOUR
            )

        # ------------------------------------------
        # Footer and completed frame
        # ------------------------------------------

        draw_text(
            screen,
            small_font,
            f"US reference: {NOMINAL_FREQUENCY_HZ:.1f} Hz"
            " | Wheel: Zoom | Pan + Drag: Move"
            " | Space: Pause | Home: Fit | Esc: Exit",
            (25, 755),
            MUTED_COLOUR,
        )

        pygame.display.flip()

    pygame.quit()


if __name__ == "__main__":
    main()