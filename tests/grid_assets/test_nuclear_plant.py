"""The reactor follows the brain only within its limits: ramp, step, bypass, governor, trip."""

import numpy as np
import pytest

from smart_grid.grid_assets.datasheets import load_datasheets
from smart_grid.grid_assets.nuclear_plant import NuclearPlant

SHEET = load_datasheets()["nuclear_plant"]
RATED = SHEET["rated_mw"]
DT = 0.1


def run(plant, seconds, hz=60.0):
    for _ in range(int(round(seconds / DT))):
        plant.step(DT, hz)
    return plant.output_mw


def test_random_requests_never_break_a_limit():
    rng = np.random.default_rng(1)
    plant = NuclearPlant(SHEET, 0.7 * RATED)
    ramp = RATED * SHEET["ramp_fraction_per_min"] / 60 * DT
    for _ in range(300):
        plant.request(rng.uniform(-10, 1.5 * RATED))
        for _ in range(rng.integers(1, 200)):
            before = plant.reactor_mw
            plant.step(DT, rng.uniform(59.0, 61.0))
            assert 0.0 <= plant.output_mw <= RATED + 1e-9
            assert plant.min_mw - 1e-9 <= plant.reactor_mw <= RATED + 1e-9
            assert abs(plant.reactor_mw - before) <= ramp + 1e-9                 # never faster than 5 %/min
            assert abs(plant.loan_mw) <= RATED * SHEET["step_fraction"] + 1e-9
            assert 0.0 <= plant.bypass_mw <= RATED * SHEET["bypass_fraction"] + 1e-9


def test_a_10_percent_step_arrives_in_seconds_and_the_loan_is_repaid():
    plant = NuclearPlant(SHEET, 0.6 * RATED)
    plant.request(0.7 * RATED)
    assert run(plant, 15) > 0.69 * RATED            # three time constants of the valves: ~95 % there
    assert plant.loan_mw > 0.5 * plant.step_mw      # mostly borrowed steam so far
    run(plant, 150)                                 # 10 % at 5 %/min = 2 minutes for the reactor
    assert plant.reactor_mw == pytest.approx(0.7 * RATED)
    assert abs(plant.loan_mw) < 0.01 * RATED        # the loan is back to ~0, ready for the next step


def test_a_big_cut_uses_the_bypass_and_wastes_steam():
    plant = NuclearPlant(SHEET, 0.9 * RATED)
    plant.request(0.5 * RATED)                      # 40 % down: far more than one step
    assert run(plant, 10) < 0.55 * RATED            # the bypass makes it fast
    assert plant.reactor_mw > 0.8 * RATED           # while the reactor itself is still ramping
    assert plant.dumped_mwh > 0
    run(plant, 600)
    assert plant.reactor_mw == pytest.approx(0.5 * RATED) and plant.bypass_mw < 0.01


def test_setpoints_are_clipped_to_what_the_plant_can_hold():
    plant = NuclearPlant(SHEET, 0.7 * RATED)
    assert plant.request(2 * RATED) == RATED
    lowest = RATED * (SHEET["min_fraction"] - SHEET["bypass_fraction"])     # reactor at min, bypass wide open
    assert plant.request(0.0) == pytest.approx(lowest)
    run(plant, 1200)
    assert plant.reactor_mw == pytest.approx(plant.min_mw)                 # the reactor never goes below 50 %
    assert plant.output_mw == pytest.approx(lowest, abs=0.01)


def test_the_overspeed_governor_only_cuts():
    high = NuclearPlant(SHEET, 0.7 * RATED)
    low = NuclearPlant(SHEET, 0.7 * RATED)
    assert run(high, 5, hz=61.0) < 0.7 * RATED - 0.25 * RATED     # 5 % droop: ~-32 % of rated at +0.96 Hz
    assert run(low, 5, hz=59.0) == pytest.approx(0.7 * RATED)     # under-frequency: no automatic rise


def test_a_trip_takes_it_off_for_good():
    plant = NuclearPlant(SHEET, 0.7 * RATED)
    plant.trip()
    plant.request(RATED)
    assert run(plant, 60) == 0.0 and plant.inertia_mws == 0.0 and plant.tripped
