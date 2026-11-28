"""Breakers: who is connected, backup generators, the data center's options, energy not delivered."""

import pytest

from bridge.city_ai_messages import DC_BACKUP, DC_NORMAL, DC_PAUSED
from dream_city.power_equipment.breakers import Breakers, area_names
from dream_city.power_equipment.datasheet_reader import load_datasheets

SHEET = load_datasheets()["breakers"]
DT = 0.1
AREAS = area_names(SHEET)
DEMAND = {area: 100.0 for area in AREAS} | {"data_center": 20_000.0}
SOLAR = {area: 150.0 for area in AREAS if area.startswith("homes_")}


def run(breakers, seconds, grid_up=True):
    for _ in range(int(round(seconds / DT))):
        flows = breakers.step(DT, DEMAND, SOLAR, grid_up)
    return flows


def test_26_areas_one_breaker_each():
    assert len(AREAS) == 26 and AREAS[0] == "homes_01" and AREAS[19] == "homes_20" and AREAS[-1] == "data_center"


def test_an_exporting_tile_draws_negative_and_opening_it_removes_its_solar_too():
    b = Breakers(SHEET)
    assert run(b, 1)["homes_07"] == -50.0                # 100 kW used, 150 kW of sun: exporting
    b.open("homes_07")
    flows = run(b, 10)
    assert flows["homes_07"] == 0.0                       # no load AND no solar: anti-islanding
    assert b.unserved_kwh["homes_07"] == pytest.approx(100.0 * 10 / 3600)
    b.close("homes_07")
    assert run(b, 1)["homes_07"] == -50.0


def test_the_hospital_is_dark_for_its_generator_start_then_on_backup():
    b = Breakers(SHEET)
    b.open("hospital")
    run(b, 5)
    assert not b.on_backup()["hospital"] and b.unserved_kwh["hospital"] > 0
    run(b, 10)
    assert b.on_backup()["hospital"]
    dark = b.unserved_kwh["hospital"]
    run(b, 60)
    assert b.unserved_kwh["hospital"] == pytest.approx(dark)                   # no more darkness
    assert b.unserved_kwh["hospital"] == pytest.approx(100 * SHEET["backup_generators"]["hospital"]["start_delay_s"] / 3600, rel=0.02)


def test_the_data_center_on_backup_leaves_the_grid_at_once_and_loses_nothing():
    b = Breakers(SHEET)
    b.set_data_center(DC_BACKUP)
    assert run(b, 0.1)["data_center"] == 0.0
    run(b, 60)
    assert b.unserved_kwh["data_center"] == 0.0 and b.backup_kwh["data_center"] > 0    # the UPS bridged the start
    b.set_data_center(DC_NORMAL)
    assert run(b, 0.1)["data_center"] == 20_000.0


def test_pausing_training_ramps_the_data_center_down_by_its_training_share():
    b = Breakers(SHEET)
    b.set_data_center(DC_PAUSED)
    half_way = run(b, SHEET["data_center"]["pause_time_s"] / 2)["data_center"]
    assert 20_000 * (1 - SHEET["data_center"]["training_share"]) < half_way < 20_000
    assert run(b, SHEET["data_center"]["pause_time_s"])["data_center"] == pytest.approx(
        20_000 * (1 - SHEET["data_center"]["training_share"]))
    assert b.deferred_kwh > 0


def test_a_blackout_cuts_everyone_and_starts_the_generators():
    b = Breakers(SHEET)
    flows = run(b, 15, grid_up=False)
    assert all(kw == 0.0 for kw in flows.values())
    assert b.on_backup()["hospital"] and b.on_backup()["police"] and b.on_backup()["town_hall"]
    assert not b.on_backup()["school"] and b.unserved_kwh["homes_01"] > 0


def test_unknown_areas_and_modes_are_refused():
    b = Breakers(SHEET)
    with pytest.raises(KeyError):
        b.open("haunted_house")
    with pytest.raises(ValueError):
        b.set_data_center("turbo")


def test_a_fault_draws_only_while_connected_and_is_nobodys_use():
    b = Breakers(SHEET)
    fault = {"school": 2_000.0}
    flows = b.step(1.0, DEMAND, SOLAR, fault_kw=fault)
    assert flows["school"] == 100.0 + 2_000.0                    # the meter sees the fault's draw
    b.open("school")
    for _ in range(600):
        b.step(1.0, DEMAND, SOLAR, fault_kw=fault)
    assert b.flows_kw["school"] == 0.0                           # isolated: the fault is dead
    assert b.unserved_kwh["school"] == pytest.approx(100.0 * 600 / 3600)   # only the school's own use


def test_the_data_center_returns_from_backup_with_training_already_paused():
    b = Breakers(SHEET)
    b.set_data_center(DC_BACKUP)
    run(b, 60)
    b.set_data_center(DC_PAUSED)
    half = 20_000 * (1 - SHEET["data_center"]["training_share"])
    assert run(b, 0.1)["data_center"] == pytest.approx(half)       # never a full-load return
