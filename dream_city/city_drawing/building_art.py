"""What each building type looks like, modelled on dream_city/city_drawing/reference_city.png.

One function per building type. Each gets a Painter and the Building, and
draws itself from back to front (things further back first). The Painter
lights every surface for the time of day; windows switch on at night.

Coordinates are relative to the building's back corner (c, r), in tiles.
Heights are pixels at zoom 1. A tile is 64 x 48 px, so a height of 48 is
about "one tile tall".

Surfaces: "left" = the south-facing wall, "right" = the east-facing wall,
"roof" = anything flat and facing up. Pick the face a shape is painted on so
it gets the right light.

Adding a look for a new building type: write a function here and add it to
ART, PAD and LIGHT_KIND at the bottom. A type without one is drawn as a
plain box.
"""

from dream_city.city_drawing.colours import shade

# ----------------------------------------------------------------------
# Palette (lavender and purple, like the reference picture)
# ----------------------------------------------------------------------

PAVED = (176, 170, 204)          # concrete under industrial buildings
LAWN = (126, 196, 110)           # grass lot under civic buildings and homes
WALL = (214, 206, 244)           # standard lavender wall
WALL_LIGHT = (236, 232, 252)
GLASS = (110, 160, 245)
GLASS_DARK = (60, 80, 160)
PURPLE = (140, 95, 230)
WHITE = (248, 248, 255)
RED = (232, 50, 70)

UNIT = [(0, 0), (1, 0), (1, 1), (0, 1)]
BOLT = [(0.58, 1.0), (0.22, 0.42), (0.47, 0.42), (0.36, 0.0), (0.80, 0.60), (0.55, 0.60), (0.70, 1.0)]
CROSS = [(0.35, 0), (0.65, 0), (0.65, 0.35), (1, 0.35), (1, 0.65), (0.65, 0.65),
         (0.65, 1), (0.35, 1), (0.35, 0.65), (0, 0.65), (0, 0.35), (0.35, 0.35)]
SHIELD = [(0.1, 0.92), (0.5, 1.0), (0.9, 0.92), (0.88, 0.45), (0.5, 0.0), (0.12, 0.45)]
OCTAGON = [(0.3, 0), (0.7, 0), (1, 0.3), (1, 0.7), (0.7, 1), (0.3, 1), (0, 0.7), (0, 0.3)]


# ----------------------------------------------------------------------
# Generation and grid
# ----------------------------------------------------------------------

def nuclear_plant(pt, b):
    c, r = b.col, b.row
    tower = (200, 190, 238)

    # Two cooling towers at the back (the left one is further back, so first).
    for tower_col, tower_row in ((c + 1.2, r + 1.3), (c + 2.95, r + 1.05)):
        shape = pt.cooling_tower(tower_col, tower_row, 0.85, 132, tower)

        if shape and pt.detail:
            # Radiation symbol on the front of the tower, just below the waist.
            x, y, height, half_width = shape
            pt.trefoil((x, y - height * 0.45), half_width(0.45) * 0.42, PURPLE, shade(tower, 1.12))

    # Reactor hall across the front, with a taller control block on its left.
    pt.box(c + 0.25, r + 2.35, c + 3.75, r + 3.8, 0, 38, WALL)
    pt.windows_left(c + 1.5, c + 3.75, r + 3.8, 6, 32, 5, 2, GLASS)
    pt.windows_right(c + 3.75, r + 2.35, r + 3.8, 6, 32, 3, 2, GLASS)
    pt.fill(PURPLE, pt.on_roof(c + 1.8, r + 2.65, c + 3.5, r + 3.5, 38, UNIT))

    pt.box(c + 0.25, r + 2.35, c + 1.5, r + 3.8, 0, 58, WALL_LIGHT)
    pt.windows_left(c + 0.25, c + 1.5, r + 3.8, 8, 52, 3, 3, GLASS)


def substation(pt, b):
    """Control center: office block with a lightning sign, transformer yard beside it."""
    c, r = b.col, b.row
    wall = (184, 170, 238)

    pt.box(c + 0.2, r + 0.2, c + 2.0, r + 2.8, 0, 66, wall)
    pt.windows_left(c + 0.2, c + 2.0, r + 2.8, 4, 46, 3, 3, GLASS)
    pt.windows_right(c + 2.0, r + 0.2, r + 2.8, 4, 58, 4, 4, GLASS)

    # Dark screen with a yellow lightning bolt, high on the front wall.
    pt.fill((45, 45, 120), pt.on_left_wall(c + 0.45, c + 1.75, r + 2.8, 48, 64, UNIT), "left")
    pt.sign((255, 205, 60), pt.on_left_wall(c + 0.85, c + 1.35, r + 2.8, 49, 63, BOLT), "left")

    pt.box(c + 0.5, r + 0.5, c + 1.1, r + 1.2, 66, 74, (160, 160, 185))   # rooftop unit

    # Transformer yard, back to front.
    for offset in (0.35, 1.2, 2.05):
        r0 = r + offset
        pt.box(c + 2.2, r0, c + 2.8, r0 + 0.6, 0, 16, (150, 150, 172))
        if pt.detail and not pt.shadow_mode:
            for k in range(3):
                base = pt.p(c + 2.3 + 0.2 * k, r0 + 0.3, 16)
                top = pt.p(c + 2.3 + 0.2 * k, r0 + 0.3, 26)
                pt.line((120, 110, 90), base, top, 2)
                pt.ellipse((230, 230, 240), top, pt.radius_px(0.05), face="roof")


# ----------------------------------------------------------------------
# Storage
# ----------------------------------------------------------------------

def flywheel(pt, b):
    """Glass drum on a plinth, the spinning rotor visible inside."""
    c, r = b.col, b.row
    cc, cr = c + b.width / 2, r + b.depth / 2
    body = (70, 120, 245)
    glow = (120, 235, 255)

    pt.box(c + 0.2, r + 0.2, c + 2.8, r + 2.8, 0, 8, (70, 78, 170))
    pt.box(c + 0.3, r + 0.3, c + 1.0, r + 1.0, 8, 32, (95, 110, 215))      # machine room

    # The drum.
    pt.cylinder(cc, cr, 0.9, 8, 74, body, top=(55, 70, 175))

    if not pt.shadow_mode:
        w = pt.radius_px(0.9)
        if pt.detail:
            # Rotor discs and shaft, seen through the glass.
            for height, brightness in ((33, 0.75), (37, 1.0)):
                pt.ellipse(shade((205, 215, 245), brightness), pt.p(cc, cr, height), w * 0.72, face="right")
            pt.line((215, 225, 250), pt.p(cc, cr, 10), pt.p(cc, cr, 74), 2)

            # Glass panels: thin bright vertical lines.
            x, bottom = pt.p(cc, cr, 8)
            _, top = pt.p(cc, cr, 74)
            for fraction in (-0.7, -0.25, 0.25, 0.7):
                pt.line((165, 225, 255), (x + w * fraction, bottom), (x + w * fraction, top), 1)

        # Glowing top and rings (they make their own light).
        pt.ellipse(glow, pt.p(cc, cr, 74), w * 0.72)
        pt.ellipse((60, 95, 210), pt.p(cc, cr, 74), w * 0.4)
        pt.ellipse(glow, pt.p(cc, cr, 74), w * 1.02, max(1, round(2 * pt.zoom)))
        pt.ellipse(glow, pt.p(cc, cr, 9), w * 1.02, max(1, round(2 * pt.zoom)))

    pt.box(c + 2.25, r + 1.1, c + 2.8, r + 2.3, 8, 30, (95, 110, 215))      # side unit


def battery(pt, b):
    """A row of battery containers with ribbed walls."""
    c, r = b.col, b.row
    colour = (168, 214, 186)

    for i in range(3):
        r0 = r + 0.15 + i * 0.58
        r1 = r0 + 0.46
        pt.box(c + 0.2, r0, c + 1.8, r1, 0, 24, colour)

        if pt.detail and not pt.shadow_mode:
            for k in range(1, 8):
                col = c + 0.2 + k * 0.2
                pt.line(shade(colour, 0.66), pt.p(col, r1, 3), pt.p(col, r1, 21), 1, face="left")
            pt.ellipse((60, 220, 110), pt.p(c + 1.8, r0 + 0.23, 18), pt.radius_px(0.04))


# ----------------------------------------------------------------------
# Loads
# ----------------------------------------------------------------------

def data_center(pt, b):
    """Long dark hall with LED stripes and rows of cooling fans on the roof."""
    c, r = b.col, b.row
    wall = (76, 86, 152)
    led = (0, 220, 255)
    c1, r1 = c + b.width - 0.2, r + b.depth - 0.2

    pt.box(c + 0.2, r + 0.2, c1, r1, 0, 76, wall, roof=(98, 108, 172))

    # Server-room slits and two LED stripes (always on) on both walls.
    pt.windows_left(c + 0.2, c1, r1, 30, 46, 9, 1, (40, 48, 105), frame=0.3)
    pt.windows_right(c1, r + 0.2, r1, 30, 46, 12, 1, (40, 48, 105), frame=0.3)
    for h0, h1 in ((20, 24), (52, 56)):
        pt.glow(led, pt.left_wall(c + 0.2, c1, r1, h0, h1))
        pt.glow(shade(led, 0.75), pt.right_wall(c1, r + 0.2, r1, h0, h1))

    pt.fill(GLASS, pt.on_left_wall(c + 1.5, c + 2.5, r1, 0, 16, UNIT), "left")   # entrance

    # Cooling fans on the roof, back to front.
    units = [(c + 0.6 + i * 1.6, r + 0.6 + j * 1.0) for i in range(2) for j in range(4)]
    for uc, ur in sorted(units, key=lambda unit: unit[0] + unit[1]):
        pt.box(uc, ur, uc + 1.0, ur + 0.7, 76, 86, (150, 160, 205))
        if pt.detail:
            pt.ellipse((55, 60, 95), pt.p(uc + 0.5, ur + 0.35, 86), pt.radius_px(0.2), face="roof")


def hospital(pt, b):
    """Tall white block, low front wing with entrance, red cross sign on the roof."""
    c, r = b.col, b.row
    wall = (240, 238, 252)

    pt.box(c + 0.2, r + 0.2, c + 2.8, r + 2.0, 0, 92, wall)
    pt.windows_left(c + 0.2, c + 2.8, r + 2.0, 40, 88, 5, 3, GLASS)
    pt.windows_right(c + 2.8, r + 0.2, r + 2.0, 6, 88, 3, 6, GLASS)

    # Sign board on the roof with a red cross (lit up at night).
    pt.box(c + 0.9, r + 1.7, c + 2.1, r + 1.8, 92, 114, WHITE)
    pt.sign(RED, pt.on_left_wall(c + 1.22, c + 1.78, r + 1.8, 95, 111, CROSS), "left")

    # Front wing.
    pt.box(c + 0.2, r + 2.0, c + 2.8, r + 2.8, 0, 36, wall)
    pt.windows_left(c + 0.2, c + 1.1, r + 2.8, 4, 32, 2, 2, GLASS)
    pt.windows_left(c + 1.9, c + 2.8, r + 2.8, 4, 32, 2, 2, GLASS)
    pt.windows_right(c + 2.8, r + 2.0, r + 2.8, 4, 32, 2, 2, GLASS)
    pt.fill(GLASS_DARK, pt.on_left_wall(c + 1.25, c + 1.75, r + 2.8, 0, 18, UNIT), "left")   # doors
    pt.box(c + 1.1, r + 2.8, c + 1.9, r + 2.97, 18, 22, RED)                                  # canopy


def police(pt, b):
    c, r = b.col, b.row
    wall = (208, 214, 248)
    blue = (70, 98, 220)

    pt.box(c + 0.2, r + 0.2, c + 1.8, r + 1.8, 0, 50, wall)
    pt.windows_left(c + 0.2, c + 1.8, r + 1.8, 4, 46, 3, 3, GLASS)
    pt.windows_right(c + 1.8, r + 0.2, r + 1.8, 4, 46, 3, 3, GLASS)
    pt.box(c + 0.2, r + 0.2, c + 1.8, r + 1.8, 50, 60, blue)            # blue top band

    # Shield sign on the roof, antenna at the back.
    pt.box(c + 0.65, r + 1.5, c + 1.35, r + 1.58, 60, 80, WHITE)
    pt.sign(blue, pt.on_left_wall(c + 0.8, c + 1.2, r + 1.58, 62, 78, SHIELD), "left")
    if not pt.shadow_mode:
        pt.line((110, 110, 130), pt.p(c + 0.5, r + 0.5, 60), pt.p(c + 0.5, r + 0.5, 92), 2)


def school(pt, b):
    """Two-storey wings with a taller orange entrance block in the middle."""
    c, r = b.col, b.row
    wall = (228, 224, 248)
    orange = (246, 158, 78)

    pt.box(c + 0.2, r + 0.25, c + 2.8, r + 1.75, 0, 44, wall)
    pt.windows_left(c + 0.2, c + 1.1, r + 1.75, 4, 40, 2, 2, GLASS)
    pt.windows_left(c + 1.9, c + 2.8, r + 1.75, 4, 40, 2, 2, GLASS)
    pt.windows_right(c + 2.8, r + 0.25, r + 1.75, 4, 40, 3, 2, GLASS)

    pt.box(c + 1.1, r + 0.2, c + 1.9, r + 1.9, 0, 60, orange)
    pt.fill(GLASS_DARK, pt.on_left_wall(c + 1.3, c + 1.7, r + 1.9, 0, 18, UNIT), "left")   # door
    pt.fill(WHITE, pt.on_left_wall(c + 1.3, c + 1.7, r + 1.9, 30, 52, OCTAGON), "left")    # emblem
    pt.fill(orange, pt.on_left_wall(c + 1.38, c + 1.62, r + 1.9, 35, 47, OCTAGON), "left")


def town_hall(pt, b):
    """Classical front: steps, a row of columns and a triangular pediment, plus a flag."""
    c, r = b.col, b.row
    wall = (234, 230, 250)
    stone = (212, 206, 228)
    roof = (124, 92, 214)

    pt.box(c + 0.1, r + 0.1, c + 2.9, r + 1.9, 0, 6, stone)                   # steps
    pt.box(c + 0.35, r + 0.3, c + 2.65, r + 1.15, 6, 52, wall)                 # main hall
    pt.windows_right(c + 2.65, r + 0.3, r + 1.15, 10, 46, 2, 2, GLASS)
    pt.fill(GLASS_DARK, pt.on_left_wall(c + 1.3, c + 1.7, r + 1.15, 6, 32, UNIT), "left")  # door

    # Columns, left to right (all at the same depth).
    for k in range(5):
        col = c + 0.55 + k * 0.475
        pt.box(col - 0.07, r + 1.55, col + 0.07, r + 1.69, 6, 44, WHITE, outline=False)

    pt.box(c + 0.35, r + 1.15, c + 2.65, r + 1.75, 44, 52, wall)              # beam over columns
    pt.gable_roof(c + 0.35, r + 0.3, c + 2.65, r + 1.75, 52, 72, roof, wall, along="row")
    pt.flag(c + 1.5, r + 1.6, 66, 26, (250, 150, 60))


def mall(pt, b):
    """Big box: glass shopfront, purple sign with a shopping cart."""
    c, r = b.col, b.row
    wall = (218, 208, 248)
    purple = (176, 70, 236)
    c1, r1 = c + 3.8, r + 2.8

    pt.box(c + 0.2, r + 0.2, c1, r1, 0, 58, wall, roof=(204, 194, 238))
    pt.windows_left(c + 0.4, c + 3.6, r1, 4, 30, 8, 1, GLASS, frame=0.06)
    pt.windows_left(c + 0.4, c + 3.6, r1, 38, 52, 6, 1, GLASS)
    pt.windows_right(c1, r + 0.3, r + 0.6, 6, 50, 1, 3, GLASS)
    pt.box(c + 1.5, r1, c + 2.5, r1 + 0.18, 30, 34, purple)                    # canopy

    # Purple sign on the right wall with a white cart (lit up at night).
    pt.sign(purple, pt.on_right_wall(c1, r + 0.7, r + 2.5, 14, 52, UNIT), "right")
    if pt.detail and not pt.shadow_mode:
        def at(u, v):
            return pt.on_right_wall(c1, r + 0.9, r + 2.3, 18, 48, [(u, v)])[0]

        pt.sign(WHITE, [at(0.28, 0.72), at(0.82, 0.72), at(0.72, 0.38), at(0.36, 0.38)], "right")
        pt.line(WHITE, at(0.15, 0.85), at(0.28, 0.72), 2)
        for u in (0.4, 0.68):
            pt.ellipse(WHITE, at(u, 0.24), pt.radius_px(0.05), face="right")

    for uc, ur in ((c + 0.7, r + 0.6), (c + 2.4, r + 0.9)):                    # rooftop units
        pt.box(uc, ur, uc + 0.6, ur + 0.5, 58, 66, (170, 165, 200))


def house_tile(pt, b):
    """One small house per tile of the lot: solar panels on the roof, lights at night."""
    wall = (242, 236, 252)
    roof = (112, 98, 204)
    solar = (46, 66, 196)

    # Back to front, so nearer houses cover the ones behind.
    for col, row in sorted(b.tiles, key=lambda tile: (tile[0] + tile[1], tile[0])):
        c0, r0, c1, r1 = col + 0.17, row + 0.17, col + 0.83, row + 0.83

        pt.box(c0, r0, c1, r1, 0, 20, wall)
        pt.windows_left(c0, c1, r1, 5, 15, 2, 1, GLASS, frame=0.25)
        pt.windows_right(c1, r0, r1, 5, 15, 2, 1, GLASS, frame=0.25)

        # Alternate the roof direction so the street doesn't look copy-pasted.
        along = "col" if (col + row) % 2 else "row"
        pt.gable_roof(col + 0.12, row + 0.12, col + 0.88, row + 0.88, 20, 34,
                      roof, wall, along=along, panels=(solar, 2, 1))


# ----------------------------------------------------------------------
# Registries
# ----------------------------------------------------------------------

ART = {
    "nuclear_plant": nuclear_plant,
    "substation": substation,
    "flywheel": flywheel,
    "battery": battery,
    "data_center": data_center,
    "hospital": hospital,
    "police": police,
    "school": school,
    "town_hall": town_hall,
    "mall": mall,
    "house_tile": house_tile,
}

# The ground under each building (drawn first, so shadows can fall on it).
PAD = {
    "nuclear_plant": PAVED, "substation": PAVED, "flywheel": PAVED, "battery": PAVED,
    "data_center": PAVED, "mall": PAVED,
    "hospital": LAWN, "police": LAWN, "school": LAWN, "town_hall": LAWN, "house_tile": LAWN,
}

# When its windows are lit: see Lighting.lights_share().
LIGHT_KIND = {
    "nuclear_plant": "always", "substation": "always", "data_center": "always",
    "hospital": "always", "police": "always",
    "school": "school", "town_hall": "office", "mall": "shop", "house_tile": "home",
    "flywheel": None, "battery": None,
}

# Height of the highest point of each design (px at zoom 1): labels sit
# above it, the selection box reaches up to it.
TOP_HEIGHT = {
    "nuclear_plant": 132,
    "substation": 74,
    "flywheel": 74,
    "battery": 24,
    "data_center": 86,
    "hospital": 114,
    "police": 92,
    "school": 60,
    "town_hall": 72,
    "mall": 66,
    "house_tile": 34,
}
