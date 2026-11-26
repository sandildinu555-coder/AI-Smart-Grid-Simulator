"""Algorithm 2: the brain in control of the simulated equipment, second by second.

The brain only ever sees MeterReading / GridStatus and answers with a Command;
these tests wire it to the world-side equipment (grid_assets) the way the
stress tests do. Every rule from the brief has a test here.
"""

import numpy as np
import pandas as pd
import pytest

from smart_grid.grid_assets.datasheets import load_datasheets
from smart_grid.grid_assets.grid import GridEquipment
from smart_grid.grid_assets.world import run
from smart_grid.grid_brain.brain_data import load_brain_config, load_grid_datasheets
from smart_grid.grid_brain.control_algorithm import GridBrain, area_label

SHEETS = load_datasheets()
TILES = [f"homes_{i:02d}" for i in range(1, 21)]
FACILITIES = {"hospital": 330.0, "police": 15.0, "school": 60.0, "town_hall": 30.0, "mall": 280.0}
NEVER_SHED = {"hospital", "police", "town_hall", "school"}
START = pd.Timestamp("2024-06-10 05:00", tz="UTC")        # 00:00 Houston (CDT)


def town(tile_kw=300.0, dc_kw=20_000.0, sun_kw=0.0, faults=None, cloud=None):
    """A made-up town: demand per area and rooftop solar per tile, at any moment.
    faults: area -> (start, extra kW) or (start, extra kW, end when the crew fixes it);
    cloud: (start, end) when the sun drops 80 %."""
    faults = faults or {}

    def city_at(t):
        demand = {tile: tile_kw for tile in TILES} | dict(FACILITIES) | {"data_center": dc_kw}
        for area, (start, kw, *end) in faults.items():
            if t >= start and (not end or t < end[0]):
                demand[area] += kw
        sun = sun_kw
        if cloud and cloud[0] <= t < cloud[1]:
            sun = sun_kw * 0.2
        return demand, {tile: sun for tile in TILES}
    return city_at


def normals(tile_kw=300.0, dc_kw=20_000.0):
    return {t: np.full(24, tile_kw) for t in TILES} | {a: np.full(24, kw) for a, kw in FACILITIES.items()} \
        | {"data_center": np.full(24, dc_kw)}


def brain(need_mw, config=None, **normal_kwargs):
    return GridBrain(config or load_brain_config(), load_grid_datasheets(),
                     forecast_fn=lambda issue: np.full(24, need_mw * 1000.0),
                     normal_fn=lambda issue: normals(**normal_kwargs))


class Watch:
    """Records what the tests check: frequency, speeds, state of charge, every opened area."""
    def __init__(self):
        self.hz, self.speeds, self.soc, self.opened = [], [], [], []

    def __call__(self, t, equipment, meters, status, command):
        self.hz.append(status.frequency_hz)
        self.speeds += [bank.speed for bank in status.flywheels]
        self.soc.append(status.battery_soc)
        self.opened += [(t, area) for area in command.open_breakers]


def simulate(city_at, seconds, need_mw, events=None, start=START, soc=None, config=None, **normal_kwargs):
    demand, solar = city_at(start)
    equipment = GridEquipment(SHEETS, nuclear_mw=(sum(demand.values()) - sum(solar.values())) / 1000, battery_soc=soc)
    the_brain = brain(need_mw, config, **normal_kwargs)
    watch = Watch()
    run(equipment, the_brain.step, start, seconds, city_at, events=events, record=watch)
    return equipment, the_brain, watch


def opened_areas(watch):
    return {area for _, area in watch.opened}


def at(seconds):
    return START + pd.Timedelta(seconds=seconds)


# ---------------------------------------------------------------- LOCATE and ISOLATE

def test_a_fault_in_a_house_tile_is_isolated_within_two_seconds_and_logged():
    eq, b, watch = simulate(town(faults={"homes_07": (at(60), 5_000.0)}), 120, 26.7)
    assert opened_areas(watch) == {"homes_07"}
    when = [t for t, area in watch.opened if area == "homes_07"][0]
    assert (when - at(60)).total_seconds() <= 2
    line = next(line for line in b.log if "isolated house tile 7" in line)
    assert line.startswith("00:01:01 isolated house tile 7: +5.0 MW jump,") and "x normal" in line
    assert min(watch.hz) > SHEETS["grid"]["frequency_hz"]["safe_band"][0]


def test_a_fault_inside_the_hospital_isolates_the_hospital_and_its_generators_take_over():
    eq, b, watch = simulate(town(faults={"hospital": (at(60), 3_000.0)}), 120, 26.7)
    assert opened_areas(watch) == {"hospital"}                  # protected, but it IS the source
    assert eq.breakers.on_backup()["hospital"]
    assert "backup generators" in next(line for line in b.log if "isolated hospital" in line)


def test_a_fault_inside_the_school_isolates_only_the_school():
    eq, b, watch = simulate(town(faults={"school": (at(60), 2_000.0)}), 90, 26.7)
    assert opened_areas(watch) == {"school"}


def test_a_passing_cloud_is_not_a_fault():
    cloud = town(tile_kw=300.0, sun_kw=500.0, cloud=(at(60), at(180)))
    eq, b, watch = simulate(cloud, 240, 20.7, start=pd.Timestamp("2024-06-10 18:00", tz="UTC"))
    assert not {area for area in opened_areas(watch) if area.startswith("homes_")}   # no tile treated as a fault


# ---------------------------------------------------------------- who may be cut, and in which order

def test_after_a_reactor_trip_the_never_shed_buildings_stay_on():
    eq, b, watch = simulate(town(), 900, 26.7, events={60: [lambda e: e.trip_reactor("test")]})
    assert opened_areas(watch) and not opened_areas(watch) & NEVER_SHED
    assert any("shed house tile" in line for line in b.log)


def test_the_data_center_is_cut_before_any_homes():
    """No armed scheme here: the brain itself must reach for the data center first.
    (21.7 MW of load: small enough for the 24 MW of flywheels to hold the first
    second after the trip, so the brain gets to act. With more, see test_grid.py.)"""
    config = load_brain_config()
    config["controller"]["priorities"]["arm_on_reactor_trip"] = []
    eq, b, watch = simulate(town(dc_kw=15_000.0), 900, 21.7, events={60: [lambda e: e.trip_reactor("test")]},
                            config=config, dc_kw=15_000.0)
    actions = [r for r in b.records if r["action"] in ("data center", "shed")]
    assert actions[0]["action"] == "data center"                         # first the data center...
    first_home = next(i for i, r in enumerate(actions) if (r["area"] or "").startswith("homes_"))
    assert first_home > 0                                                # ...then, only if needed, homes
    assert not opened_areas(watch) & NEVER_SHED


def test_a_shortage_the_data_center_can_cover_cuts_no_homes():
    """Demand above what the reactor (40.6 MW) and battery (3 MW) can ever give: pausing
    or moving the data center is enough, so no house tile is touched."""
    eq, b, watch = simulate(town(tile_kw=1_000.0, dc_kw=23_000.0), 600, 44.0)
    assert any(r["action"] == "data center" for r in b.records)
    assert not {area for area in opened_areas(watch) if area.startswith("homes_")}


# ---------------------------------------------------------------- the safety limits

@pytest.mark.parametrize("case", ["trip", "fault", "surplus"])
def test_flywheels_never_pass_their_maximum_and_the_battery_stays_inside_10_to_90(case):
    if case == "trip":
        eq, b, watch = simulate(town(), 1_200, 26.7, events={60: [lambda e: e.trip_reactor("test")]})
    elif case == "fault":
        eq, b, watch = simulate(town(faults={"homes_03": (at(30), 6_000.0)}), 600, 26.7)
    else:
        eq, b, watch = simulate(town(sun_kw=700.0), 1_800, 12.7, start=pd.Timestamp("2024-06-10 18:00", tz="UTC"), soc=0.85)
    low, high = SHEETS["flywheels"]["speed_band"]
    soc_low, soc_high = SHEETS["battery"]["soc_limits"]
    assert max(watch.speeds) <= high + 1e-9 and min(watch.speeds) >= low - 1e-9
    assert min(watch.soc) >= soc_low - 1e-9 and max(watch.soc) <= soc_high + 1e-9


# ---------------------------------------------------------------- the surplus ladder

def test_a_surplus_charges_the_battery_first_and_curtails_only_the_rest():
    eq, b, watch = simulate(town(sun_kw=550.0), 600, 15.7, start=pd.Timestamp("2024-06-10 18:00", tz="UTC"), soc=0.5)
    assert eq.battery.output_mw < -0.9 * SHEETS["battery"]["power_mw"]        # charging at its rating
    assert 0 < eq.curtailed_kw < 4_000                                         # only what's left over
    floor = SHEETS["nuclear_plant"]["rated_mw"] * SHEETS["nuclear_plant"]["min_fraction"]
    assert eq.plant.reactor_mw == pytest.approx(floor, abs=0.2)               # the reactor sits at its floor


def test_when_the_battery_is_full_more_is_curtailed():
    eq, b, watch = simulate(town(sun_kw=550.0), 300, 15.7, start=pd.Timestamp("2024-06-10 18:00", tz="UTC"), soc=0.9)
    assert abs(eq.battery.output_mw) < 0.05 and eq.curtailed_kw > 3_000


# ---------------------------------------------------------------- restore

def test_an_isolated_tile_waits_for_the_repair_crew_then_comes_back():
    fault = {"homes_07": (at(60), 5_000.0, at(300))}                        # the crew fixes it at 300 s
    events = {300: [lambda e: e.report_repaired("homes_07")]}
    eq, b, watch = simulate(town(faults=fault), 420, 26.7, events=events)
    restored = [r for r in b.records if r["action"] == "restore" and r["area"] == "homes_07"]
    assert restored and restored[0]["time_utc"] >= at(300)                 # never before the repair
    assert eq.breakers.closed["homes_07"]


def test_an_isolated_tile_stays_off_without_a_repair():
    eq, b, watch = simulate(town(faults={"homes_07": (at(60), 5_000.0)}), 400, 26.7)
    assert not eq.breakers.closed["homes_07"]


def surge(t):
    """An evening surge: every tile climbs from 0.3 to 2.2 MW over 20 minutes (slower than the
    reactor can ramp), holds 10 minutes, then eases back. The data center is small (2 MW)."""
    s = (t - START).total_seconds()
    tile_kw = float(np.interp(s, [60, 1_260, 1_860, 2_460], [300.0, 2_200.0, 2_200.0, 300.0]))
    return ({tile: tile_kw for tile in TILES} | dict(FACILITIES) | {"data_center": 2_000.0},
            {tile: 0.0 for tile in TILES})


def test_after_a_surge_shed_tiles_come_back_one_at_a_time():
    eq, b, watch = simulate(surge, 3_600, 8.7, dc_kw=2_000.0)
    shed = [r for r in b.records if r["action"] == "shed" and r["area"].startswith("homes_")]
    restores = [r["time_utc"] for r in b.records if r["action"] == "restore"]
    gaps = np.diff([t.value for t in restores]) / 1e9
    assert shed and len(restores) >= len(shed)                          # everyone shed came back...
    assert (gaps >= load_brain_config()["controller"]["restore"]["gap_seconds"] - 1e-6).all()   # ...one at a time
    assert all(eq.breakers.closed[tile] for tile in TILES)
    assert not opened_areas(watch) & NEVER_SHED
    # The most important first: every home before the mall, the mall before the data center.
    order = [r["area"] for r in b.records if r["action"] == "restore"]
    homes = [i for i, area in enumerate(order) if area.startswith("homes_")]
    assert max(homes) < order.index("mall") < order.index("data_center")


def test_after_a_reactor_trip_nothing_is_restored_only_rotated():
    eq, b, watch = simulate(town(), 1_500, 26.7, events={60: [lambda e: e.trip_reactor("test")]})
    actions = {r["action"] for r in b.records}
    assert "restore" not in actions and "rotate" in actions             # storage is draining: swap, never add


# ---------------------------------------------------------------- the planner

def test_the_plan_charges_the_battery_before_the_peak_and_keeps_the_reactor_inside_its_limits():
    b = brain(25.0)
    need = 20_000 + 10_000 * np.exp(-((np.arange(24) - 18) / 3.0) ** 2)      # an evening peak at 18:00
    plan = b.plan_day(START, forecast_kw=need)
    assert plan.soc_target[18] == pytest.approx(0.8) and plan.soc_target[10] == pytest.approx(0.5)
    assert plan.battery_mw[15:19].sum() < 0                                  # charging before the peak
    floor = SHEETS["nuclear_plant"]["rated_mw"] * SHEETS["nuclear_plant"]["min_fraction"]
    assert (plan.nuclear_mw >= floor - 1e-9).all() and (plan.nuclear_mw <= SHEETS["nuclear_plant"]["rated_mw"]).all()
    assert "plan:" in b.log[-1]


def test_area_labels_read_like_the_brief():
    assert area_label("homes_07") == "house tile 7" and area_label("town_hall") == "town hall"


def test_a_tired_flywheel_bank_rests_until_it_is_well_above_its_warning():
    """Hysteresis: at 55 % a bank stops giving, and it gives again only above 60 %;
    without the gap it would flip on and off every second at the edge."""
    from smart_grid.core.grid_interface import FlywheelStatus
    from smart_grid.grid_brain.control_algorithm import Measured

    b = brain(26.7)

    def rooms_at(speed):
        bank = FlywheelStatus(name="lead", role="lead", speed=speed, power_mw=0.0, energy_mwh=1.0, rated_mw=4.0,
                              warning=False)
        m = Measured(hz=60.0, net_load=0.0, curtailed=0.0, solar_fed=0.0, nuclear=0.0, tripped=False, battery=0.0,
                     soc=0.5, banks=(bank,))
        return b._rooms(m).bank_out["lead"]

    assert rooms_at(0.70) == 4.0
    assert rooms_at(0.549) == 0.0                     # reached its low warning: rests
    assert rooms_at(0.57) == 0.0                      # still resting just above it
    assert rooms_at(0.61) == 4.0                      # well clear again: back in service
