"""The equipment inspectors show the live grid's numbers, never placeholder text."""

import pandas as pd
import pytest

from dream_city.city_engine import DATASET_CSV

pytestmark = pytest.mark.skipif(not DATASET_CSV.exists(), reason="build the dataset first")


@pytest.fixture(scope="module")
def grid():
    from bridge.control_room.ai_data_feed import replay_data
    from bridge.control_room.live_grid import LiveGrid
    from smart_grid_ai.ai_data_loader import load_brain_config
    from dream_city.city_engine import VirtualCityEngine

    tables = replay_data(load_brain_config())
    live = LiveGrid(VirtualCityEngine(mode="replay"), lambda t: tables)
    start = pd.Timestamp("2024-08-20 22:00", tz="UTC")
    live.advance(start)
    live.advance(start + pd.Timedelta(minutes=2))
    return live


@pytest.mark.parametrize("building, labels", [
    ("nuclear", ["Status · modules running", "Output · % of rated", "Brain's setpoint", "Rated / floor", "Ramping",
                 "Steam bypass"]),
    ("flywheel", ["Flywheel 1 (lead)", "Flywheel 2 (reserve)", "Flywheel 3 (reserve)"]),
    ("battery", ["Charge", "Power", "Mode", "Reserve line"]),
])
def test_each_equipment_inspector_has_its_bullets_and_no_placeholder(grid, building, labels):
    from bridge.screens.grid_panels import equipment_items

    items = equipment_items(building, grid)
    assert [label for label, _ in items] == labels
    text = " ".join(f"{label} {value}" for label, value in items).lower()
    assert "placeholder" not in text and all(value for _, value in items)


def test_the_flywheel_bullets_give_rpm_rad_s_energy_power_and_status(grid):
    from bridge.screens.grid_panels import equipment_items

    value = equipment_items("flywheel", grid)[0][1]
    for word in ("% of max", "rpm", "rad/s", "MWh usable", "MW", "normal"):
        assert word in value


def test_the_nuclear_bullets_say_how_many_modules_run(grid):
    from bridge.screens.grid_panels import equipment_items

    status = dict(equipment_items("nuclear", grid))["Status · modules running"]
    assert status.startswith("online · 2 of 2")                      # the 2024 peak day needs both


def test_other_buildings_keep_their_own_items(grid):
    from bridge.screens.grid_panels import equipment_items

    assert equipment_items("hospital", grid) is None


def test_a_bank_covering_only_its_standby_loss_is_holding_speed():
    from bridge.screens.grid_panels import bank_power_words

    assert bank_power_words(-0.08, 0.08) == "holding speed (standby loss 0.08 MW)"
    assert bank_power_words(-0.50, 0.08) == "+0.50 MW absorbing"
    assert bank_power_words(+0.30, 0.08) == "-0.30 MW releasing"
