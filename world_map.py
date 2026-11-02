import pygame


WORLD_WIDTH = 3200
WORLD_HEIGHT = 2200

GRASS = (48, 81, 59)
GRID = (58, 91, 69)
WATER = (38, 112, 156)
ROAD = (72, 79, 86)
ROAD_MARKING = (175, 179, 173)
HOUSE = (207, 156, 111)
SOLAR_PANEL = (35, 91, 150)

TEXT = (240, 245, 250)
BORDER = (20, 34, 42)
SELECTION_COLOUR = (255, 220, 90)


def make_building(name, category, rectangle, colour, solar=False):
    return {
        "name": name,
        "category": category,
        "rect": pygame.Rect(rectangle),
        "colour": colour,
        "solar": solar,
    }


BUILDINGS = [
    make_building(
        "Nuclear plant",
        "Generation",
        (80, 150, 320, 260),
        (145, 163, 179),
    ),
    make_building(
        "Substation",
        "Grid node",
        (820, 180, 270, 190),
        (168, 156, 108),
    ),
    make_building(
        "Flywheel",
        "Energy storage",
        (1170, 180, 260, 190),
        (64, 177, 174),
    ),
    make_building(
        "Small BESS",
        "Energy storage",
        (1510, 215, 170, 130),
        (99, 166, 115),
    ),
    make_building(
        "Data center",
        "Electricity load",
        (2300, 180, 560, 330),
        (98, 143, 184),
    ),
    make_building(
        "Hospital",
        "Electricity load",
        (1400, 850, 330, 230),
        (209, 210, 212),
    ),
    make_building(
        "Police station",
        "Electricity load",
        (1780, 850, 220, 190),
        (91, 127, 177),
    ),
    make_building(
        "Water pump",
        "Electricity load",
        (80, 1630, 320, 220),
        (93, 166, 191),
    ),
]


# Create individual houses with stable names.
neighbourhoods = [
    (830, 820),
    (2220, 820),
    (830, 1630),
    (2220, 1630),
]

house_number = 1

for start_x, start_y in neighbourhoods:
    for row in range(4):
        for column in range(5):
            x = start_x + column * 95
            y = start_y + row * 85

            BUILDINGS.append(
                make_building(
                    f"Home {house_number:02d}",
                    "Home",
                    (x, y, 60, 50),
                    HOUSE,
                    solar=True,
                )
            )

            house_number += 1


def get_building_at(world_position):
    """Return the building under a world-coordinate point."""
    # Check the last-drawn buildings first.
    for building in reversed(BUILDINGS):
        if building["rect"].collidepoint(world_position):
            return building

    return None


def draw_world(screen, camera, label_font, selected_building=None):
    previous_clip = screen.get_clip()
    screen.set_clip(camera.viewport)

    screen.fill((22, 38, 34), camera.viewport)

    def rectangle(colour, world_rect, border=False):
        screen_rect = camera.world_rectangle(world_rect)

        if screen_rect.colliderect(camera.viewport):
            pygame.draw.rect(screen, colour, screen_rect)

            if border:
                pygame.draw.rect(
                    screen,
                    BORDER,
                    screen_rect,
                    width=2,
                )

        return screen_rect

    # Land
    rectangle(
        GRASS,
        (0, 0, WORLD_WIDTH, WORLD_HEIGHT),
    )

    # Reference grid
    for x in range(0, WORLD_WIDTH + 1, 200):
        start = camera.world_to_screen((x, 0))
        end = camera.world_to_screen((x, WORLD_HEIGHT))
        pygame.draw.line(screen, GRID, start, end)

    for y in range(0, WORLD_HEIGHT + 1, 200):
        start = camera.world_to_screen((0, y))
        end = camera.world_to_screen((WORLD_WIDTH, y))
        pygame.draw.line(screen, GRID, start, end)

    # River
    rectangle(WATER, (460, 0, 190, WORLD_HEIGHT))

    # Horizontal roads
    for y in (620, 1450):
        rectangle(ROAD, (0, y, WORLD_WIDTH, 65))

        for x in range(20, WORLD_WIDTH, 100):
            rectangle(
                ROAD_MARKING,
                (x, y + 30, 45, 4),
            )

    # Vertical roads
    for x in (720, 2040):
        rectangle(ROAD, (x, 0, 65, WORLD_HEIGHT))

        for y in range(20, WORLD_HEIGHT, 100):
            rectangle(
                ROAD_MARKING,
                (x + 30, y, 4, 45),
            )

    # Buildings and rooftop solar
    for building in BUILDINGS:
        screen_rect = rectangle(
            building["colour"],
            building["rect"],
            border=True,
        )

        if building["solar"]:
            house_rect = building["rect"]

            rectangle(
                SOLAR_PANEL,
                (
                    house_rect.x + 10,
                    house_rect.y + 8,
                    38,
                    22,
                ),
            )

        # House labels appear only when zoomed in.
        show_label = (
            building["category"] != "Home"
            or camera.zoom >= 1.0
        )

        if show_label:
            label = label_font.render(
                building["name"],
                True,
                TEXT,
            )

            if (
                screen_rect.colliderect(camera.viewport)
                and screen_rect.width >= label.get_width() + 6
                and screen_rect.height >= label.get_height() + 6
            ):
                label_rect = label.get_rect(
                    center=screen_rect.center
                )

                pygame.draw.rect(
                    screen,
                    BORDER,
                    label_rect.inflate(6, 4),
                )
                screen.blit(label, label_rect)

    # Highlight the selected building.
    if selected_building is not None:
        selection_rect = camera.world_rectangle(
            selected_building["rect"]
        )

        pygame.draw.rect(
            screen,
            SELECTION_COLOUR,
            selection_rect.inflate(6, 6),
            width=3,
        )

    screen.set_clip(previous_clip)