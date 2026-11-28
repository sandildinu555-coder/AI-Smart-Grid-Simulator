"""The nuclear plant follows the brain only within its limits.

One module: ramp, step, bypass, governor, trip. The plant: the setpoint shared
between running modules, starting a module takes hours and then loads it up
slowly, stopping unloads it slowly, one module can trip while the other runs.
"""

import numpy as np
import pytest

from dream_city.power_equipment.datasheet_reader import load_datasheets
from dream_city.power_equipment.nuclear_plant import (LOADING, RUNNING, STANDBY, STARTING, TRIPPED, UNLOADING,
                                                  NuclearPlant, ReactorModule)

SHEET = load_datasheets()["nuclear_plant"]
RATED = SHEET["module_rated_mw"]
DT = 0.1


def run(machine, seconds, hz=60.0):
    for _ in range(int(round(seconds / DT))):
        machine.step(DT, hz)
    return machine.output_mw


# ═══════════════════════════════════════════════════════════════════════════
# One module
# ═══════════════════════════════════════════════════════════════════════════

def module(fraction):
    m = ReactorModule("module_1", SHEET, fraction * RATED)
    return m


def test_random_requests_never_break_a_limit():
    rng = np.random.default_rng(1)
    m = module(0.7)
    ramp = RATED * SHEET["ramp_fraction_per_min"] / 60 * DT
    for _ in range(300):
        m.setpoint_mw = float(np.clip(rng.uniform(-10, 1.5 * RATED), m.lowest_setpoint_mw, RATED))
        for _ in range(rng.integers(1, 200)):
            before = m.reactor_mw
            m.step(DT, rng.uniform(59.0, 61.0))
            assert 0.0 <= m.output_mw <= RATED + 1e-9
            assert m.min_mw - 1e-9 <= m.reactor_mw <= RATED + 1e-9
            assert abs(m.reactor_mw - before) <= ramp + 1e-9                 # never faster than 5 %/min
            assert abs(m.loan_mw) <= RATED * SHEET["step_fraction"] + 1e-9
            assert 0.0 <= m.bypass_mw <= RATED * SHEET["bypass_fraction"] + 1e-9


def test_a_10_percent_step_arrives_in_seconds_and_the_loan_is_repaid():
    m = module(0.6)
    m.setpoint_mw = 0.7 * RATED
    assert run(m, 15) > 0.69 * RATED                # three time constants of the valves: ~95 % there
    assert m.loan_mw > 0.5 * m.step_mw              # mostly borrowed steam so far
    run(m, 150)                                     # 10 % at 5 %/min = 2 minutes for the reactor
    assert m.reactor_mw == pytest.approx(0.7 * RATED)
    assert abs(m.loan_mw) < 0.01 * RATED            # the loan is back to ~0, ready for the next step


def test_a_big_cut_uses_the_bypass_and_wastes_steam():
    m = module(0.9)
    m.setpoint_mw = 0.5 * RATED                     # 40 % down: far more than one step
    assert run(m, 10) < 0.55 * RATED                # the bypass makes it fast
    assert m.reactor_mw > 0.8 * RATED               # while the reactor itself is still ramping
    assert m.dumped_mwh > 0
    run(m, 600)
    assert m.reactor_mw == pytest.approx(0.5 * RATED) and m.bypass_mw < 0.01


def test_the_overspeed_governor_only_cuts():
    high, low = module(0.7), module(0.7)
    assert run(high, 5, hz=61.0) < 0.7 * RATED - 0.25 * RATED     # 5 % droop: ~-32 % of rated at +0.96 Hz
    assert run(low, 5, hz=59.0) == pytest.approx(0.7 * RATED)     # under-frequency: no automatic rise


def test_a_trip_takes_it_off_for_good():
    m = module(0.7)
    m.trip()
    m.setpoint_mw = RATED
    assert run(m, 60) == 0.0 and m.inertia_mws == 0.0 and m.state == TRIPPED


# ═══════════════════════════════════════════════════════════════════════════
# The plant: two modules
# ═══════════════════════════════════════════════════════════════════════════

def test_the_plant_starts_with_as_few_modules_as_carry_its_output():
    assert [m.state for m in NuclearPlant(SHEET, 0.8 * RATED).modules] == [RUNNING, STANDBY]
    assert [m.state for m in NuclearPlant(SHEET, 1.5 * RATED).modules] == [RUNNING, RUNNING]
    plant = NuclearPlant(SHEET, 1.5 * RATED)
    assert plant.rated_mw == pytest.approx(SHEET["modules"] * RATED)           # installed, for the swing equation
    assert plant.inertia_mws == pytest.approx(2 * SHEET["inertia_h_s"] * RATED)


def test_the_setpoint_is_shared_equally_and_clipped_to_the_running_modules():
    plant = NuclearPlant(SHEET, 1.5 * RATED)
    plant.request(1.6 * RATED)
    run(plant, 300)
    a, b = plant.modules
    assert a.output_mw == pytest.approx(b.output_mw) and plant.output_mw == pytest.approx(1.6 * RATED, abs=0.05)
    one = NuclearPlant(SHEET, 0.8 * RATED, running=1)
    assert one.request(2 * RATED) == pytest.approx(RATED)                      # only one module runs


def test_starting_a_module_takes_hours_then_it_loads_up_slowly():
    plant = NuclearPlant(SHEET, 0.8 * RATED, running=1)
    plant.set_modules(2)
    second = plant.modules[1]
    assert second.state == STARTING and second.output_mw == 0.0
    run(plant, SHEET["start_hours"] * 3600 - 60)
    assert second.state == STARTING and second.inertia_mws == 0.0              # still not on the grid
    run(plant, 120)
    assert second.state == LOADING
    before = second.output_mw
    run(plant, 60)
    ramp_per_min = RATED * SHEET["ramp_fraction_per_min"]
    assert second.output_mw - before <= ramp_per_min + 1e-6                    # never a sudden 50 % step
    run(plant, 900)
    assert second.state == RUNNING and second.reactor_mw >= second.min_mw - 1e-6


def test_stopping_a_module_unloads_it_slowly_to_standby():
    plant = NuclearPlant(SHEET, 1.2 * RATED)
    plant.set_modules(1)
    second = plant.modules[1]
    assert second.state == UNLOADING
    before = second.output_mw
    run(plant, 60)
    assert before - second.output_mw <= RATED * SHEET["ramp_fraction_per_min"] + 1e-6
    run(plant, 1200)
    assert second.state == STANDBY and second.output_mw == 0.0
    assert plant.modules[0].state == RUNNING


def test_one_module_can_trip_while_the_other_keeps_running():
    plant = NuclearPlant(SHEET, 1.5 * RATED)
    plant.trip("module_1")
    assert plant.modules[0].state == TRIPPED and plant.modules[1].state == RUNNING
    assert not plant.tripped                                                   # the plant is still on the grid
    plant.trip()
    assert plant.tripped and run(plant, 5) == 0.0
