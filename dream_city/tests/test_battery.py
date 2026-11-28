"""The battery: hard 10-90 % limits, its power rating, and energy in = energy out + losses."""

import numpy as np
import pytest

from dream_city.power_equipment.battery import Battery
from dream_city.power_equipment.datasheet_reader import load_datasheets

SHEET = load_datasheets()["battery"]
DT = 0.1


def test_random_requests_never_break_a_limit_and_energy_adds_up():
    rng = np.random.default_rng(2)
    battery = Battery(SHEET)
    start_mwh = battery.energy_mwh
    for _ in range(400):
        battery.request(rng.uniform(-3, 3) * SHEET["power_mw"])
        for _ in range(rng.integers(1, 3000)):
            battery.step(DT)
            assert SHEET["soc_limits"][0] - 1e-12 <= battery.soc <= SHEET["soc_limits"][1] + 1e-12
            assert abs(battery.output_mw) <= SHEET["power_mw"] + 1e-9
    stored_change = battery.energy_mwh - start_mwh
    # Energy conservation: what went in - what came out - heat = what is stored now.
    assert battery.charged_mwh - battery.discharged_mwh - battery.loss_mwh == pytest.approx(stored_change, abs=1e-6)


def test_a_round_trip_returns_the_round_trip_efficiency():
    battery = Battery(SHEET, soc=0.2)
    battery.request(-SHEET["power_mw"])
    while battery.soc < 0.8:
        battery.step(DT)
    battery.request(SHEET["power_mw"])
    while battery.soc > 0.2:               # back to where it started (the first steps still charge a little: lag)
        battery.step(DT)
    assert battery.discharged_mwh / battery.charged_mwh == pytest.approx(SHEET["round_trip_efficiency"], rel=0.001)


def test_it_reaches_a_new_setpoint_within_a_second():
    battery = Battery(SHEET)
    half = SHEET["power_mw"] / 2
    battery.request(half)
    for _ in range(10):
        battery.step(DT)
    assert battery.output_mw == pytest.approx(half, rel=0.01)          # tau = 0.2 s: 1 s is five of them


def test_requests_are_clipped_to_the_rating_and_stop_at_the_limits():
    battery = Battery(SHEET, soc=0.12)
    assert battery.request(99.0) == SHEET["power_mw"]
    for _ in range(36_000):                                              # an hour of asking for more
        battery.step(DT)
    assert battery.soc == pytest.approx(SHEET["soc_limits"][0]) and battery.output_mw == pytest.approx(0.0, abs=1e-6)
