"""The flywheels: E = 1/2 I w^2, the speed band (never above the maximum), losses, droop."""

import numpy as np
import pytest

from dream_city.power_equipment.datasheet_reader import load_datasheets
from dream_city.power_equipment.flywheels import FlywheelBank, FlywheelFleet

SHEET = load_datasheets()["flywheels"]
DT = 0.1


def a_bank(speed=None, units=10, role="reserve"):
    response = SHEET["lead_response"] if role == "lead" else SHEET["reserve_response"]
    return FlywheelBank("test", role, units, SHEET, response, speed)


def test_energy_goes_with_the_square_of_speed():
    bank = a_bank(units=1)
    assert bank.energy_at(0.5) == pytest.approx(0.25 * bank.energy_at(1.0))
    usable_kwh = (bank.energy_at(1.0) - bank.energy_at(0.5)) * 1000
    assert usable_kwh == pytest.approx(SHEET["unit"]["usable_energy_kwh"])     # 25 kWh between 50 % and 100 %
    assert bank.energy_at(1.0) * 1000 == pytest.approx(25 / 0.75)              # 33.3 kWh at full speed


def test_the_speed_never_leaves_the_band_whatever_is_asked():
    rng = np.random.default_rng(3)
    for start in (0.51, 0.70, 0.99):
        bank = a_bank(speed=start)
        for _ in range(300):
            ask = rng.choice([-1, 1]) * rng.uniform(0, 3) * bank.rated_mw
            for _ in range(rng.integers(1, 500)):
                low, high = bank.limits_mw(DT)
                bank.step(DT, ask)
                assert SHEET["speed_band"][0] - 1e-12 <= bank.speed <= SHEET["speed_band"][1] + 1e-12
                assert abs(bank.output_mw) <= bank.rated_mw + 1e-9


def test_energy_is_conserved_minus_losses():
    rng = np.random.default_rng(4)
    bank = a_bank()
    start = bank.energy_mwh
    for _ in range(2000):
        bank.step(DT, rng.uniform(-1, 1) * bank.rated_mw)
    change = bank.energy_mwh - start
    assert change == pytest.approx(bank.absorbed_mwh - bank.delivered_mwh - bank.loss_mwh, abs=1e-9)


def test_absorbing_tapers_off_near_the_maximum():
    assert a_bank(speed=0.90).limits_mw(DT)[0] == pytest.approx(-a_bank().rated_mw)     # full absorb below 95 %
    near_top = a_bank(speed=0.975).limits_mw(DT)[0]
    assert -a_bank().rated_mw < near_top < 0                                            # half-way through the taper
    lowest, _ = a_bank(speed=1.0).limits_mw(DT)
    assert lowest == 0.0                   # at the hard maximum it takes nothing more; its losses slow it a little


def test_at_the_floor_it_must_draw_its_standby_loss():
    _, highest = a_bank(speed=0.5).limits_mw(DT)
    assert highest == pytest.approx(-a_bank().loss_mw)


def test_an_idle_bank_slows_down_by_its_standby_loss():
    bank = a_bank()
    start = bank.energy_mwh
    for _ in range(36_000):                                 # one hour, no power asked
        bank.step(DT, 0.0)
    assert start - bank.energy_mwh == pytest.approx(bank.loss_mw * 1.0)     # 2 % of rated, for one hour
    assert bank.speed < 0.70


def test_droop_is_zero_in_the_deadband_and_full_beyond_it():
    lead = a_bank(role="lead")
    db, full = SHEET["lead_response"]["deadband_hz"], SHEET["lead_response"]["full_power_at_hz"]
    assert lead.droop_mw(-db / 2) == 0.0
    assert lead.droop_mw(-(db + full / 2)) == pytest.approx(lead.rated_mw / 2)      # low frequency: discharge
    assert lead.droop_mw(+(db + 2 * full)) == pytest.approx(-lead.rated_mw)          # high frequency: absorb, capped


def test_the_fleet_has_one_lead_and_two_reserves():
    fleet = FlywheelFleet(SHEET)
    assert [b.role for b in fleet] == ["lead", "reserve", "reserve"]
    assert fleet.lead.inertia_mws > 0 and all(b.inertia_mws == 0 for b in fleet if b.role == "reserve")
    assert fleet.rated_mw == pytest.approx(sum(b["units"] for b in SHEET["banks"]) * SHEET["unit"]["power_kw"] / 1000)
    assert all(b.speed == SHEET["normal_speed"] for b in fleet)


def test_the_physical_speed_is_a_fraction_of_16000_rpm():
    bank = FlywheelFleet(SHEET).lead
    assert bank.rpm == pytest.approx(SHEET["normal_speed"] * SHEET["unit"]["max_rpm"])     # 70 % = 11,200 rpm
    assert bank.rad_s == pytest.approx(bank.rpm * 2 * 3.141592653589793 / 60)              # w = rpm x 2 pi / 60
    assert bank.usable_mwh == pytest.approx(bank.energy_mwh - bank.energy_at(SHEET["speed_band"][0]))
