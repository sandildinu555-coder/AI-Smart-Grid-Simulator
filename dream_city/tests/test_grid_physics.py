"""All the equipment wired together: balance, a fault, a reactor trip, a sudden surplus."""

import pytest

from bridge.city_ai_messages import Command, GridStatus, MeterReading
from dream_city.power_equipment.breakers import area_names
from dream_city.power_equipment.datasheet_reader import load_datasheets
from dream_city.power_equipment.grid_physics import GridEquipment

SHEETS = load_datasheets()
AREAS = area_names(SHEETS["breakers"])
SOLAR = {area: 0.0 for area in AREAS if area.startswith("homes_")}


def demand(data_center=20_000.0, **extra):
    d = {area: 200.0 for area in AREAS if area.startswith("homes_")}
    d.update(hospital=330.0, police=15.0, school=60.0, town_hall=30.0, mall=280.0, data_center=data_center)
    d.update(extra)
    return d


def equipment(**kwargs):
    return GridEquipment(SHEETS, nuclear_mw=sum(demand().values()) / 1000, **kwargs)


def run(eq, seconds, dem):
    lowest = highest = eq.frequency.hz
    for _ in range(int(round(seconds / eq.dt))):
        hz = eq.substep(dem, SOLAR)
        lowest, highest = min(lowest, hz), max(highest, hz)
    return lowest, highest


def speeds_in_band(eq):
    low, high = SHEETS["flywheels"]["speed_band"]
    return all(low - 1e-12 <= bank.speed <= high + 1e-12 for bank in eq.flywheels)


def test_balance_holds_60_hz():
    eq = equipment()
    assert run(eq, 30, demand()) == (60.0, 60.0)


def test_a_5_mw_fault_stays_inside_the_safe_band_with_the_flywheels():
    eq = equipment()
    lowest, _ = run(eq, 10, demand(homes_07=5_200.0))
    assert SHEETS["grid"]["frequency_hz"]["safe_band"][0] < lowest < 59.9
    assert eq.flywheels.output_mw > 4.0 and speeds_in_band(eq)       # the flywheels carried it


def test_the_slower_units_take_over_and_the_frequency_comes_back():
    eq = equipment()
    run(eq, 5, demand(homes_07=5_200.0))
    battery = SHEETS["battery"]["power_mw"]
    # The brain's hand-off: the battery at its rating, the reactor's quick step for the rest.
    eq.apply(Command(battery_mw=battery, nuclear_setpoint_mw=eq.plant.setpoint_mw + 5.0 - battery))
    run(eq, 20, demand(homes_07=5_200.0))
    assert abs(eq.frequency.hz - 60.0) < 0.05 and abs(eq.flywheels.output_mw) < 0.5


def test_a_reactor_trip_at_the_peak_needs_the_armed_scheme():
    peak = demand(data_center=25_000.0, **{area: 400.0 for area in AREAS if area.startswith("homes_")})  # ~33.7 MW
    unarmed = GridEquipment(SHEETS, nuclear_mw=sum(peak.values()) / 1000)
    armed = GridEquipment(SHEETS, nuclear_mw=sum(peak.values()) / 1000)
    armed.apply(Command(arm_on_reactor_trip=("data_center",)))
    for eq in (unarmed, armed):
        run(eq, 1, peak)
        eq.trip_reactor("test")
    low_unarmed, _ = run(unarmed, 5, peak)
    low_armed, _ = run(armed, 5, peak)
    assert low_unarmed < SHEETS["grid"]["frequency_hz"]["trip_band"][0]     # 26 MW of flywheels can't hold 33.7 MW
    assert low_armed > SHEETS["grid"]["frequency_hz"]["safe_band"][0]       # the data center left in the same instant
    assert armed.breakers.dc_mode == "backup" and armed.breakers.unserved_kwh["data_center"] == 0.0
    assert speeds_in_band(armed) and speeds_in_band(unarmed)


def test_the_data_center_falling_to_10_percent_stays_inside_the_safe_band():
    eq = equipment()
    _, highest = run(eq, 10, demand(data_center=2_000.0))
    assert highest < SHEETS["grid"]["frequency_hz"]["safe_band"][1]
    assert eq.plant.governor_mw > 0                                         # the turbine's own governor helped


def test_requests_are_clipped_and_the_brain_sees_plain_messages():
    eq = equipment()
    eq.apply(Command(battery_mw=999.0, nuclear_setpoint_mw=999.0, curtail_kw=-5.0))
    assert eq.battery.request_mw == SHEETS["battery"]["power_mw"]
    assert eq.plant.setpoint_mw == pytest.approx(eq.plant.online_rated_mw) and eq.curtail_request_kw == 0.0
    run(eq, 1, demand())
    status, meters = eq.status("t"), eq.meter_reading("t")
    assert isinstance(status, GridStatus) and isinstance(meters, MeterReading)
    assert len(status.flywheels) == 3 and set(status.breakers_closed) == set(AREAS)
    assert sum(meters.area_kw.values()) == pytest.approx(meters.total_demand_kw - meters.rooftop_solar_kw)


def test_curtailment_switches_off_rooftop_solar():
    eq = equipment()
    sunny = {area: 300.0 for area in SOLAR}
    eq.apply(Command(curtail_kw=1_000.0))
    eq.substep(demand(), sunny)
    assert eq.curtailed_kw == pytest.approx(1_000.0)
    assert eq.breakers.connected_solar_kw == pytest.approx(300.0 * len(SOLAR) - 1_000.0)


def test_one_module_trip_fires_only_the_module_scheme():
    """Two modules at the peak: one trips. The module scheme fires (if armed); the plant's doesn't."""
    peak = demand(data_center=25_000.0, **{area: 400.0 for area in AREAS if area.startswith("homes_")})
    eq = GridEquipment(SHEETS, nuclear_mw=sum(peak.values()) / 1000, nuclear_modules=2)
    eq.apply(Command(arm_on_module_trip=("mall",), arm_on_reactor_trip=("data_center",)))
    run(eq, 1, peak)
    eq.trip_reactor("test", module="module_1")
    assert not eq.breakers.closed["mall"] and eq.breakers.dc_mode == "normal"
    lowest, _ = run(eq, 5, peak)
    assert lowest > SHEETS["grid"]["frequency_hz"]["safe_band"][0]          # storage + the other module hold it
    status = eq.status("t")
    assert [m.state for m in status.modules] == ["tripped", "running"] and not status.nuclear_tripped


def test_the_planner_s_module_count_reaches_the_plant():
    eq = equipment()                                                        # ~24.7 MW: one module
    assert eq.status("t").modules_target == 1
    eq.apply(Command(nuclear_modules=2))
    assert [m.state for m in eq.plant.modules] == ["running", "starting"]
