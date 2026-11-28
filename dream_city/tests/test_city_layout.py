"""Tests for dream_city/town_map/city_layout.py and dream_city/settings/city.yaml."""

import copy
import subprocess
import sys

import pytest
import yaml

from dream_city.town_map.city_layout import (
    BUILDING_TYPES,
    DEFAULT_CONFIG,
    Building,
    HouseTile,
    city_from_dict,
    load_city,
    register,
)


@pytest.fixture
def config():
    with open(DEFAULT_CONFIG, encoding="utf-8") as file:
        return yaml.safe_load(file)


@pytest.fixture
def city():
    return load_city()


# ---------------------------------------------------------------
# The real city matches the spec
# ---------------------------------------------------------------

def test_twenty_house_tiles_of_one_hundred_homes(city):
    assert len(city.house_tiles) == 20
    assert all(tile.homes == 100 for tile in city.house_tiles)
    assert city.total_homes == 2000


def test_every_building_from_the_image_plus_data_center_and_battery(city):
    types = {b.type_name for b in city.buildings}

    assert types == {
        "nuclear_plant", "substation", "flywheel", "battery", "data_center",
        "hospital", "police", "school", "town_hall", "mall", "house_tile",
    }


def test_load_shedding_tiers_follow_the_spec(city):
    assert city.get("hospital").tier == 1
    assert city.get("police").tier == 1
    assert city.get("school").tier == 2
    assert city.get("town_hall").tier == 2
    assert city.get("mall").tier == 3
    assert all(tile.tier == 2 for tile in city.house_tiles)
    assert city.get("data_center").tier is None   # delayed, never shed


def test_the_utility_s_equipment_has_no_placeholder_power(city):
    """The nuclear plant, flywheels and battery are run by the grid (bridge/settings/grid.yaml),
    not by a placeholder number in city.yaml."""
    assert all(city.get(name).power_kw == 0.0 for name in ("nuclear", "flywheel", "battery"))


def test_building_at_finds_the_owner_of_a_tile(city):
    nuclear = city.get("nuclear")

    assert city.building_at(nuclear.col, nuclear.row) is nuclear
    assert city.building_at(7, 0) is None   # a road tile


# ---------------------------------------------------------------
# "The city is data": changes are one line in the config
# ---------------------------------------------------------------

def test_one_thousand_houses_is_a_one_line_change(config):
    config["house_tiles"]["homes_per_tile"] = 50

    assert city_from_dict(config).total_homes == 1000


def test_a_new_building_type_is_one_new_class(config):
    @register
    class HauntedHouse(Building):
        type_name = "haunted_house_test"
        label = "Haunted house"
        tier = 3

    try:
        config["buildings"].append(
            {"id": "spooky", "type": "haunted_house_test",
             "tile": [24, 2], "size": [2, 2], "power_kw": -13}
        )
        city = city_from_dict(config)

        assert isinstance(city.get("spooky"), HauntedHouse)
    finally:
        del BUILDING_TYPES["haunted_house_test"]


# ---------------------------------------------------------------
# Bad layouts fail loudly
# ---------------------------------------------------------------

def test_unknown_type_is_rejected(config):
    config["buildings"][0]["type"] = "water_pump"

    with pytest.raises(ValueError, match="Unknown building type"):
        city_from_dict(config)


def test_overlapping_buildings_are_rejected(config):
    bad = copy.deepcopy(config)
    bad["buildings"][1]["tile"] = bad["buildings"][0]["tile"]   # substation onto nuclear

    with pytest.raises(ValueError, match="overlaps"):
        city_from_dict(bad)


def test_building_off_the_map_is_rejected(config):
    config["buildings"][0]["tile"] = [28, 28]   # 4x4 nuclear plant would stick out

    with pytest.raises(ValueError, match="off the map"):
        city_from_dict(config)


def test_road_under_a_building_is_rejected(config):
    config["roads"].append([[3, 16], [6, 16]])   # straight through the nuclear plant

    with pytest.raises(ValueError, match="runs under"):
        city_from_dict(config)


def test_duplicate_ids_are_rejected(config):
    config["buildings"][1]["id"] = config["buildings"][0]["id"]

    with pytest.raises(ValueError):
        city_from_dict(config)


# ---------------------------------------------------------------
# Architecture rule 1: the engine never imports Pygame
# ---------------------------------------------------------------

def test_engine_does_not_import_pygame():
    # Fresh interpreter, so nothing else in the test run can import pygame first.
    code = (
        "import sys, dream_city.town_map.city_layout, dream_city.town_map.power_lines; "
        "sys.exit(1 if 'pygame' in sys.modules else 0)"
    )
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0


def test_house_tile_power_is_homes_times_per_home():
    tile = HouseTile("t", (0, 0), (2, 2), homes=100, power_kw_per_home=-1.2)

    assert tile.power_kw == pytest.approx(-120)
