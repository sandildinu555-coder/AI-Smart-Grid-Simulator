import pygame


# --------------------------------------------------
# Settings
# --------------------------------------------------

WINDOW_WIDTH = 1280
WINDOW_HEIGHT = 800
FPS = 60

NOMINAL_FREQUENCY_HZ = 60.0


# --------------------------------------------------
# Colours: (red, green, blue)
# --------------------------------------------------

BACKGROUND = (18, 28, 42)
HEADER_COLOUR = (12, 20, 32)
PANEL_COLOUR = (28, 42, 60)
CITY_COLOUR = (38, 65, 55)

TEXT_COLOUR = (225, 235, 245)
MUTED_COLOUR = (150, 170, 190)
ACCENT_COLOUR = (0, 180, 220)
BUTTON_COLOUR = (35, 50, 70)


# --------------------------------------------------
# Reusable button drawing function
# --------------------------------------------------

def draw_button(screen, font, rectangle, label, selected):
    colour = ACCENT_COLOUR if selected else BUTTON_COLOUR

    pygame.draw.rect(
        screen,
        colour,
        rectangle,
        border_radius=8,
    )

    label_surface = font.render(
        label,
        True,
        TEXT_COLOUR,
    )

    label_rectangle = label_surface.get_rect(
        center=rectangle.center
    )

    screen.blit(label_surface, label_rectangle)


# --------------------------------------------------
# Application
# --------------------------------------------------

def main():
    pygame.init()

    screen = pygame.display.set_mode(
        (WINDOW_WIDTH, WINDOW_HEIGHT)
    )

    pygame.display.set_caption("Smart Grid City — US Grid")

    clock = pygame.time.Clock()

    title_font = pygame.font.Font(None, 36)
    font = pygame.font.Font(None, 28)

    # Navigation buttons
    city_button = pygame.Rect(520, 20, 140, 44)
    graphs_button = pygame.Rect(675, 20, 140, 44)

    # Main content area
    content_rectangle = pygame.Rect(20, 100, 1240, 630)

    # City toolbar buttons
    select_button = pygame.Rect(35, 170, 115, 44)
    pan_button = pygame.Rect(35, 225, 115, 44)

    # Controls button and popup
    controls_button = pygame.Rect(1080, 110, 160, 44)
    controls_panel = pygame.Rect(890, 175, 350, 340)
    close_controls_button = pygame.Rect(1190, 190, 35, 35)

    # Application state
    current_view = "city"
    current_tool = "select"
    controls_open = False

    running = True

    while running:
        # ------------------------------------------
        # 1. Handle input events
        # ------------------------------------------

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False

            elif event.type == pygame.MOUSEBUTTONDOWN:
                if event.button == 1:

                    # Close the popup using its X button.
                    if (
                        controls_open
                        and close_controls_button.collidepoint(event.pos)
                    ):
                        controls_open = False

                    # Open or close the popup.
                    elif controls_button.collidepoint(event.pos):
                        controls_open = not controls_open

                    # Keep popup clicks from reaching the city.
                    elif (
                        controls_open
                        and controls_panel.collidepoint(event.pos)
                    ):
                        pass

                    # Switch between views.
                    elif city_button.collidepoint(event.pos):
                        current_view = "city"

                    elif graphs_button.collidepoint(event.pos):
                        current_view = "graphs"

                    # Select a city tool.
                    elif current_view == "city":
                        if select_button.collidepoint(event.pos):
                            current_tool = "select"

                        elif pan_button.collidepoint(event.pos):
                            current_tool = "pan"

        # ------------------------------------------
        # 2. Draw the background and header
        # ------------------------------------------

        screen.fill(BACKGROUND)

        pygame.draw.rect(
            screen,
            HEADER_COLOUR,
            (0, 0, WINDOW_WIDTH, 85),
        )

        title = title_font.render(
            "SMART GRID CITY",
            True,
            TEXT_COLOUR,
        )

        screen.blit(title, (25, 27))

        # ------------------------------------------
        # 3. Draw navigation buttons
        # ------------------------------------------

        draw_button(
            screen,
            font,
            city_button,
            "CITY",
            current_view == "city",
        )

        draw_button(
            screen,
            font,
            graphs_button,
            "GRAPHS",
            current_view == "graphs",
        )

        # ------------------------------------------
        # 4. Draw the selected view
        # ------------------------------------------

        if current_view == "city":
            pygame.draw.rect(
                screen,
                CITY_COLOUR,
                content_rectangle,
                border_radius=12,
            )

            message = "City map will be built here."

        else:
            pygame.draw.rect(
                screen,
                PANEL_COLOUR,
                content_rectangle,
                border_radius=12,
            )

            message = "Live graphs will be built here."

        message_surface = font.render(
            message,
            True,
            TEXT_COLOUR,
        )

        screen.blit(message_surface, (45, 125))

        # ------------------------------------------
        # 5. Draw city tools
        # ------------------------------------------

        if current_view == "city":
            draw_button(
                screen,
                font,
                select_button,
                "SELECT",
                current_tool == "select",
            )

            draw_button(
                screen,
                font,
                pan_button,
                "PAN",
                current_tool == "pan",
            )

        # ------------------------------------------
        # 6. Draw the Controls button
        # ------------------------------------------

        draw_button(
            screen,
            font,
            controls_button,
            "CONTROLS",
            controls_open,
        )

        # ------------------------------------------
        # 7. Draw the popup above the current view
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

            panel_title = font.render(
                "SCENARIO CONTROLS",
                True,
                TEXT_COLOUR,
            )

            screen.blit(panel_title, (910, 200))

            draw_button(
                screen,
                font,
                close_controls_button,
                "X",
                False,
            )

            panel_message = font.render(
                "Weather controls come next.",
                True,
                MUTED_COLOUR,
            )

            screen.blit(panel_message, (910, 260))

        # ------------------------------------------
        # 8. Draw the footer
        # ------------------------------------------

        footer = font.render(
            f"US grid reference: {NOMINAL_FREQUENCY_HZ:.1f} Hz"
            "  |  Esc: Exit",
            True,
            MUTED_COLOUR,
        )

        screen.blit(footer, (25, 755))

        # ------------------------------------------
        # 9. Display the completed frame
        # ------------------------------------------

        pygame.display.flip()
        clock.tick(FPS)

    pygame.quit()


if __name__ == "__main__":
    main()