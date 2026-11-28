"""Tests for dream_city/town_map/power_lines.py, on a tiny graph and on the real city."""

import pytest

from dream_city.town_map.city_layout import load_city
from dream_city.town_map.power_lines import PowerNetwork


@pytest.fixture
def tiny():
    """root - a - b, and root - c."""
    network = PowerNetwork()

    for node in ("root", "a", "b", "c"):
        network.add_node(node, (0, 0))

    network.add_line("root", "a")
    network.add_line("a", "b")
    network.add_line("root", "c")
    return network


# ---------------------------------------------------------------
# Small graph
# ---------------------------------------------------------------

def test_everything_reachable_when_all_lines_closed(tiny):
    assert tiny.reachable_from("root") == {"root", "a", "b", "c"}


def test_cutting_a_line_drops_everything_behind_it(tiny):
    assert tiny.reachable_from("root", open_lines=[("root", "a")]) == {"root", "c"}


def test_cut_line_works_in_either_direction(tiny):
    assert tiny.reachable_from("root", open_lines=[("a", "root")]) == {"root", "c"}


def test_lines_are_two_way(tiny):
    assert "a" in tiny.neighbours("b")
    assert "b" in tiny.neighbours("a")


def test_tiny_graph_is_radial(tiny):
    assert tiny.is_radial("root")


def test_a_loop_is_not_radial(tiny):
    tiny.add_line("b", "c")
    assert not tiny.is_radial("root")


@pytest.mark.parametrize(
    "a, b",
    [("root", "nowhere"), ("a", "a"), ("root", "a")],   # unknown, self, duplicate
)
def test_bad_lines_are_rejected(tiny, a, b):
    with pytest.raises(ValueError):
        tiny.add_line(a, b)


# ---------------------------------------------------------------
# The real city's network
# ---------------------------------------------------------------

@pytest.fixture(scope="module")
def city():
    return load_city()


def test_every_building_gets_power_from_the_substation(city):
    reachable = city.network.reachable_from("substation")

    for building in city.buildings:
        assert building.id in reachable, building.id


def test_city_network_is_radial(city):
    assert city.network.is_radial("substation")


def test_cutting_a_feeder_drops_its_whole_column_of_homes(city):
    # feeder_1 drops down the first column: Home sets 1, 6, 11, 16.
    reachable = city.network.reachable_from(
        "substation", open_lines=[("feeder_1", "homes_01")]
    )

    for home_id in ("homes_01", "homes_06", "homes_11", "homes_16"):
        assert home_id not in reachable

    assert "homes_02" in reachable   # next column is still fine
    assert "hospital" in reachable


def test_hospital_does_not_depend_on_the_school_line(city):
    reachable = city.network.reachable_from(
        "substation", open_lines=[("civic_school", "school")]
    )

    assert "school" not in reachable
    assert "hospital" in reachable
