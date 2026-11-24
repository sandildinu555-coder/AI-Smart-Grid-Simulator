"""The city: buildings, roads and power lines, loaded from config/city.yaml.

Engine side: never imports Pygame. The UI reads a City and draws it.

Adding a new building type = one new class with @register below,
then use its type_name in city.yaml.
"""

from pathlib import Path

import yaml

from smart_grid.core.network import PowerNetwork


# ======================================================================
# Building types
# ======================================================================

# Maps the `type:` string in city.yaml to the class that builds it.
BUILDING_TYPES = {}


def register(cls):
    """Class decorator: make a Building subclass usable from city.yaml."""
    if cls.type_name in BUILDING_TYPES:
        raise ValueError(f"Duplicate building type: {cls.type_name!r}")

    BUILDING_TYPES[cls.type_name] = cls
    return cls


class Building:
    """Anything that sits on the map and connects to the grid.

    tile:  (col, row) of the footprint's back corner.
    size:  (cols, rows) the footprint covers.
    power_kw: + pushes power into the grid, - draws from it (see decisions.md).
    """

    type_name = "building"
    label = "Building"

    # Load-shedding priority from the spec:
    # 1 = never cut, 2 = cut if needed, 3 = cut first, None = not a sheddable load.
    tier = None

    def __init__(self, id, tile, size, power_kw=0.0, name=None):
        width, depth = size

        if width < 1 or depth < 1:
            raise ValueError(f"{id!r}: size must be at least 1 x 1")

        self.id = id
        self.col, self.row = tile
        self.width = width      # tiles along the col direction
        self.depth = depth      # tiles along the row direction
        self.power_kw = float(power_kw)
        self.name = name or self.label

    @property
    def tiles(self):
        """Every (col, row) the footprint covers."""
        return [
            (col, row)
            for col in range(self.col, self.col + self.width)
            for row in range(self.row, self.row + self.depth)
        ]

    @property
    def center(self):
        """Middle of the footprint, in (fractional) tiles."""
        return (self.col + self.width / 2, self.row + self.depth / 2)

    def power_kw_at(self, sim_hour):
        """Power pushed into the grid at a sim time, in kW.

        FAKE for now: always the constant from city.yaml. Real models
        (solar, demand, data center) will override this later.
        """
        return self.power_kw

    def __repr__(self):
        return f"{type(self).__name__}({self.id!r}, tile=({self.col}, {self.row}))"


# --- Generation and grid -------------------------------------------------

@register
class NuclearPlant(Building):
    """Small modular reactor: steady baseload, ramps slowly."""
    type_name = "nuclear_plant"
    label = "Nuclear plant (SMR)"


@register
class Substation(Building):
    """Control center where every line meets. Root of the radial network."""
    type_name = "substation"
    label = "Substation"


# --- Storage (positive when discharging) ----------------------------------

@register
class Flywheel(Building):
    """Spinning mass: covers the first seconds after a disturbance."""
    type_name = "flywheel"
    label = "Flywheel storage"


@register
class Battery(Building):
    """Small battery: covers the next minutes."""
    type_name = "battery"
    label = "Battery"


# --- Loads ---------------------------------------------------------------

@register
class DataCenter(Building):
    """AI data center. Not shed: training jobs are delayed instead."""
    type_name = "data_center"
    label = "AI data center"


@register
class Hospital(Building):
    type_name = "hospital"
    label = "Hospital"
    tier = 1


@register
class Police(Building):
    type_name = "police"
    label = "Police"
    tier = 1


@register
class School(Building):
    type_name = "school"
    label = "School"
    tier = 2


@register
class TownHall(Building):
    type_name = "town_hall"
    label = "Town hall"
    tier = 2


@register
class Mall(Building):
    type_name = "mall"
    label = "Shopping mall"
    tier = 3


@register
class HouseTile(Building):
    """One map tile standing for many homes (100 by default)."""
    type_name = "house_tile"
    label = "Homes"
    tier = 2

    def __init__(self, id, tile, size, homes, power_kw_per_home, name=None):
        super().__init__(
            id, tile, size,
            power_kw=homes * power_kw_per_home,
            name=name,
        )
        self.homes = homes
        self.power_kw_per_home = power_kw_per_home


# ======================================================================
# The city
# ======================================================================

class City:
    """Everything on the map. Checks the layout makes sense when created."""

    def __init__(self, cols, rows, buildings, road_tiles, network, decor=None):
        self.cols = cols
        self.rows = rows
        self.buildings = list(buildings)
        self.road_tiles = set(road_tiles)
        self.network = network
        self.decor = decor or {}

        self._by_id = {}
        self._tile_owner = {}   # (col, row) -> Building, for clicks

        for building in self.buildings:
            self._add(building)

        for col, row in self.road_tiles:
            if not self.is_on_map(col, row):
                raise ValueError(f"Road tile ({col}, {row}) is off the map")

            if (col, row) in self._tile_owner:
                owner = self._tile_owner[(col, row)]
                raise ValueError(f"Road tile ({col}, {row}) runs under {owner.id!r}")

    def _add(self, building):
        if building.id in self._by_id:
            raise ValueError(f"Duplicate building id: {building.id!r}")

        for col, row in building.tiles:
            if not self.is_on_map(col, row):
                raise ValueError(f"{building.id!r} goes off the map at ({col}, {row})")

            if (col, row) in self._tile_owner:
                other = self._tile_owner[(col, row)]
                raise ValueError(
                    f"{building.id!r} overlaps {other.id!r} at ({col}, {row})"
                )

            self._tile_owner[(col, row)] = building

        self._by_id[building.id] = building

    # ------------------------------------------------------------------

    def is_on_map(self, col, row):
        return 0 <= col < self.cols and 0 <= row < self.rows

    def get(self, building_id):
        return self._by_id[building_id]

    def building_at(self, col, row):
        """The building covering tile (col, row), or None."""
        return self._tile_owner.get((col, row))

    @property
    def house_tiles(self):
        return [b for b in self.buildings if isinstance(b, HouseTile)]

    @property
    def total_homes(self):
        return sum(tile.homes for tile in self.house_tiles)

    def balance_kw(self, sim_hour=0.0):
        """Supply, demand and the mismatch, in kW.

        delta_kw = sum of every power_kw (the power-balance equation).
        > 0 means surplus (frequency would rise), < 0 means shortage.
        """
        powers = [b.power_kw_at(sim_hour) for b in self.buildings]

        supply = sum(p for p in powers if p > 0)
        demand = -sum(p for p in powers if p < 0)

        return {
            "supply_kw": supply,
            "demand_kw": demand,
            "delta_kw": supply - demand,
        }


# ======================================================================
# Loading city.yaml
# ======================================================================

DEFAULT_CONFIG = Path(__file__).resolve().parents[3] / "config" / "city.yaml"


def read_city_config(path=DEFAULT_CONFIG):
    """config/city.yaml as a plain dict."""
    with open(path, encoding="utf-8") as file:
        return yaml.safe_load(file)


def load_city(path=DEFAULT_CONFIG):
    """Read a city.yaml file and build the City."""
    return city_from_dict(read_city_config(path))


def city_from_dict(data):
    """Build a City from already-parsed config (handy in tests)."""
    cols = data["map"]["cols"]
    rows = data["map"]["rows"]

    buildings = [make_building(spec) for spec in data.get("buildings", [])]

    house_spec = data.get("house_tiles")
    house_columns = []

    if house_spec:
        house_columns = _make_house_columns(house_spec)

        for column in house_columns:
            buildings.extend(column)

    road_tiles = _expand_roads(data.get("roads", []))

    network = _build_network(
        buildings,
        data.get("power_lines", {}),
        house_spec,
        house_columns,
    )

    return City(cols, rows, buildings, road_tiles, network, data.get("decor"))


def make_building(spec):
    """Turn one `buildings:` entry from city.yaml into a Building object."""
    spec = dict(spec)
    type_name = spec.pop("type")

    if type_name not in BUILDING_TYPES:
        known = ", ".join(sorted(BUILDING_TYPES))
        raise ValueError(f"Unknown building type {type_name!r}. Known types: {known}")

    spec["tile"] = tuple(spec["tile"])
    spec["size"] = tuple(spec["size"])

    return BUILDING_TYPES[type_name](**spec)


def _expand_roads(segments):
    """[[c0, r0], [c1, r1]] straight segments -> set of road tiles."""
    tiles = set()

    for (c0, r0), (c1, r1) in segments:
        if c0 != c1 and r0 != r1:
            raise ValueError(f"Road {[[c0, r0], [c1, r1]]} is not straight")

        for col in range(min(c0, c1), max(c0, c1) + 1):
            for row in range(min(r0, r1), max(r0, r1) + 1):
                tiles.add((col, row))

    return tiles


def _make_house_columns(spec):
    """Generate the house tiles, grouped by column (one feeder per column)."""
    origin_col, origin_row = spec["origin"]
    across, down = spec["grid"]
    pitch_col, pitch_row = spec["pitch"]
    size = tuple(spec.get("size", (2, 2)))

    columns = [[] for _ in range(across)]

    # Number them row by row, like reading a page: Homes 01..05 is the first row.
    number = 1
    for j in range(down):
        for i in range(across):
            columns[i].append(
                HouseTile(
                    id=f"homes_{number:02d}",
                    name=f"Homes {number:02d}",
                    tile=(origin_col + i * pitch_col, origin_row + j * pitch_row),
                    size=size,
                    homes=spec["homes_per_tile"],
                    power_kw_per_home=spec["power_kw_per_home"],
                )
            )
            number += 1

    return columns


def _build_network(buildings, line_spec, house_spec, house_columns):
    network = PowerNetwork()

    for building in buildings:
        network.add_node(building.id, building.center)

    for junction in line_spec.get("junctions", []):
        network.add_node(junction["id"], junction["tile"])

    for a, b in line_spec.get("lines", []):
        network.add_line(a, b)

    # The neighbourhood bus: source -> feeder_1 -> feeder_2 -> ...
    # Each feeder junction then drops straight down its column of house tiles.
    if house_spec and house_columns:
        feeder = house_spec["feeder"]
        bus_row = feeder["row"] + 0.5   # center of the bus row
        previous = feeder["from"]

        for index, column in enumerate(house_columns, start=1):
            junction_id = f"feeder_{index}"
            network.add_node(junction_id, (column[0].center[0], bus_row))
            network.add_line(previous, junction_id)
            previous = junction_id

            upstream = junction_id
            for house_tile in column:
                network.add_line(upstream, house_tile.id)
                upstream = house_tile.id

    return network
