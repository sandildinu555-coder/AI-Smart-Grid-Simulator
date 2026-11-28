"""Algorithm 2: the brain in control of the simulated equipment, second by second.

The brain only ever sees MeterReading / GridStatus and answers with a Command;
these tests wire it to the world-side equipment (dream_city/power_equipment) the way the
stress tests do. Every rule from the brief has a test here.
"""

import numpy as np
import pandas as pd
import pytest

from dream_city.power_equipment.datasheet_reader import load_datasheets
from dream_city.power_equipment.grid_physics import GridEquipment
from dream_city.power_equipment.world_simulation import run
from smart_grid_ai.ai_data_loader import load_brain_config, load_grid_datasheets
from smart_grid_ai.control_algorithm.control_algorithm import GridBrain, area_label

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


def flat_with_evening_peak(need_mw, peak_hour=18):
    """A flat forecast whose (tiny) peak is at 18:00, like a real day's: so the battery
    rests in its 50-60 % band until the afternoon instead of charging at 00:00."""
    kw = np.full(24, need_mw * 1000.0)
    kw[peak_hour] += 1.0
    return kw


def brain(need_mw, config=None, peak_hour=18, **normal_kwargs):
    return GridBrain(config or load_brain_config(), load_grid_datasheets(),
                     forecast_fn=lambda issue: flat_with_evening_peak(need_mw, peak_hour),
                     normal_fn=lambda issue: normals(**normal_kwargs))


class Watch:
    """Records what the tests check: frequency, speeds, state of charge, every opened area, the modes."""
    def __init__(self):
        self.hz, self.speeds, self.soc, self.opened = [], [], [], []
        self.battery_modes, self.brain_modes = [], []
        self.battery_cmd, self.lead_speed, self.setpoint, self.need = [], [], [], []

    def __call__(self, t, equipment, meters, status, command):
        self.hz.append(status.frequency_hz)
        self.speeds += [bank.speed for bank in status.flywheels]
        self.soc.append(status.battery_soc)
        self.opened += [(t, area) for area in command.open_breakers]
        self.battery_modes.append(command.battery_mode)
        self.brain_modes.append(command.brain_mode)
        self.battery_cmd.append(command.battery_mw)
        self.lead_speed.append(next(b.speed for b in status.flywheels if b.role == "lead"))
        self.setpoint.append(command.nuclear_setpoint_mw)
        self.need.append((sum(meters.area_kw.values()) + status.curtailed_kw) / 1000.0)


def simulate(city_at, seconds, need_mw, events=None, start=START, soc=None, config=None, speeds=None,
             peak_hour=18, **normal_kwargs):
    demand, solar = city_at(start)
    the_brain = brain(need_mw, config, peak_hour, **normal_kwargs)
    the_brain.plan_day(start)
    # WHY the plan's module count: the planner decides it a day ahead (a start takes hours).
    equipment = GridEquipment(SHEETS, nuclear_mw=(sum(demand.values()) - sum(solar.values())) / 1000, battery_soc=soc,
                              flywheel_speeds=speeds, nuclear_modules=the_brain.plan.modules)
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
    # WHY soc 0.4: with more, the 10 MW battery alone carries the 6.7 MW town past the test's end.
    eq, b, watch = simulate(town(), 900, 26.7, events={60: [lambda e: e.trip_reactor("test")]}, soc=0.4)
    assert opened_areas(watch) and not opened_areas(watch) & NEVER_SHED
    assert any("shed house tile" in line for line in b.log)


def test_the_data_center_is_cut_before_any_homes():
    """No armed scheme here: the brain itself must reach for the data center first.
    (21.7 MW of load: small enough for the 26 MW of flywheels to hold the first
    second after the trip, so the brain gets to act. With more, see test_grid.py.)"""
    config = load_brain_config()
    config["controller"]["priorities"]["arm_on_reactor_trip"] = []
    eq, b, watch = simulate(town(dc_kw=15_000.0), 900, 21.7, events={60: [lambda e: e.trip_reactor("test")]},
                            config=config, dc_kw=15_000.0, soc=0.4)
    actions = [r for r in b.records if r["action"] in ("data center", "shed")]
    assert actions[0]["action"] == "data center"                         # first the data center...
    first_home = next(i for i, r in enumerate(actions) if (r["area"] or "").startswith("homes_"))
    assert first_home > 0                                                # ...then, only if needed, homes
    assert not opened_areas(watch) & NEVER_SHED


def test_a_shortage_the_data_center_can_cover_cuts_no_homes():
    """Demand above what both modules (56.4 MW) can ever give, a gap the battery could carry
    for only ~30 minutes: pausing or moving the data center is enough, so no house tile is touched."""
    eq, b, watch = simulate(town(tile_kw=1_500.0, dc_kw=35_000.0), 600, 65.7, dc_kw=35_000.0)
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

NOON = pd.Timestamp("2024-06-10 18:00", tz="UTC")                       # 13:00 Houston
MODULE_FLOOR = SHEETS["nuclear_plant"]["module_rated_mw"] * SHEETS["nuclear_plant"]["min_fraction"]


def test_a_surplus_charges_the_battery_first_and_curtails_only_the_rest():
    """1.7 MW of net load at noon, one module at its 14.1 MW floor: 12.4 MW too much.
    The battery takes its 10 MW; only the rest of the rooftop solar is switched off."""
    eq, b, watch = simulate(town(sun_kw=550.0, dc_kw=6_000.0), 600, 1.7, start=NOON, soc=0.5, dc_kw=6_000.0)
    assert b.plan.modules == 1
    assert eq.battery.output_mw < -0.9 * SHEETS["battery"]["power_mw"]        # charging at its rating
    assert 0 < eq.curtailed_kw < 4_000                                         # only what's left over
    assert eq.plant.reactor_mw == pytest.approx(MODULE_FLOOR, abs=0.2)        # the module sits at its floor


def test_above_80_percent_the_battery_takes_no_more_surplus_and_more_is_curtailed():
    """WHY 80 %: lithium-ion ages fastest sitting full; the hard 90 % is for emergencies."""
    eq, b, watch = simulate(town(sun_kw=550.0, dc_kw=6_000.0), 300, 1.7, start=NOON, soc=0.81, dc_kw=6_000.0)
    assert eq.battery.output_mw > -0.05 and eq.curtailed_kw > 10_000
    assert max(watch.soc) <= 0.81 + 1e-6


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
    eq, b, watch = simulate(town(), 1_500, 26.7, events={60: [lambda e: e.trip_reactor("test")]}, soc=0.4)
    actions = {r["action"] for r in b.records}
    assert "restore" not in actions and "rotate" in actions             # storage is draining: swap, never add


# ---------------------------------------------------------------- the planner

def test_the_plan_charges_the_battery_before_the_peak_and_keeps_the_reactor_inside_its_limits():
    b = brain(25.0)
    need = 20_000 + 10_000 * np.exp(-((np.arange(24) - 18) / 3.0) ** 2)      # an evening peak at 18:00
    plan = b.plan_day(START, forecast_kw=need)
    assert plan.soc_target[18] == pytest.approx(0.8) and plan.soc_target[10] == pytest.approx(0.5)
    assert plan.soc_high[10] == pytest.approx(0.6)                           # resting: 50-60 %
    assert plan.soc_high[13] == pytest.approx(0.8)                           # keep what midday solar adds for the peak
    assert plan.battery_mw[15:19].sum() < 0                                  # charging before the peak
    assert plan.modules == 2                                                 # 30 MW x 1.1 > one 28.2 MW module
    floor, rated = 2 * MODULE_FLOOR, 2 * SHEETS["nuclear_plant"]["module_rated_mw"]
    assert (plan.nuclear_mw >= floor - 1e-9).all() and (plan.nuclear_mw <= rated + 1e-9).all()
    assert "plan:" in b.log[-1]


def test_the_planner_runs_one_module_when_the_peak_fits_in_one():
    module = SHEETS["nuclear_plant"]["module_rated_mw"]
    margin = 1 + load_brain_config()["controller"]["planner"]["one_module_margin"]
    assert brain(20.0).plan_day(START, forecast_kw=np.full(24, 1000 * module / margin - 100)).modules == 1
    assert brain(20.0).plan_day(START, forecast_kw=np.full(24, 1000 * module / margin + 100)).modules == 2


def test_area_labels_read_like_the_brief():
    assert area_label("homes_07") == "house tile 7" and area_label("town_hall") == "town hall"


def test_a_tired_flywheel_bank_rests_until_it_is_well_above_its_warning():
    """Hysteresis: at 55 % a bank stops giving, and it gives again only above 60 %;
    without the gap it would flip on and off every second at the edge."""
    from bridge.city_ai_messages import FlywheelStatus
    from smart_grid_ai.control_algorithm.control_algorithm import Measured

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


# ---------------------------------------------------------------- the battery's rules and the energy chain

def measured(soc=0.5, banks=(), modules=(), hz=60.0):
    from smart_grid_ai.control_algorithm.control_algorithm import Measured
    return Measured(hz=hz, net_load=0.0, curtailed=0.0, solar_fed=0.0, nuclear=0.0, tripped=False, battery=0.0,
                    soc=soc, banks=banks, modules=modules)


def test_the_battery_keeps_its_last_30_percent_for_emergencies():
    b = brain(26.7)
    b.emergency = False
    assert b._rooms(measured(soc=0.31)).battery_out == SHEETS["battery"]["power_mw"]
    assert b._rooms(measured(soc=0.30)).battery_out == 0.0                 # the normal floor
    b.emergency = True
    assert b._rooms(measured(soc=0.30)).battery_out == SHEETS["battery"]["power_mw"]   # only in an emergency
    assert b._rooms(measured(soc=0.10)).battery_out == 0.0                 # the hard limit, always


def test_the_battery_refills_a_slow_flywheel_bank():
    """THE ENERGY CHAIN: after an event the lead bank sits at 67 % (inside its 65-75 % band);
    when calm, the BATTERY refills it. (A one-module night with no surplus.)"""
    eq, b, watch = simulate(town(dc_kw=15_000.0), 400, 21.7, soc=0.55, speeds={"lead": 0.67}, dc_kw=15_000.0)
    assert b.plan.modules == 1
    assert eq.flywheels.lead.speed > 0.68                                  # on its way back to 70 %
    assert eq.battery.discharged_mwh > 0.02                                # the battery paid for it
    assert any(mode == "refilling flywheels" for mode in watch.battery_modes)


def test_below_its_30_percent_floor_the_battery_refills_no_flywheel():
    """Below 30 % the battery gives the flywheels nothing: the grid refills the BATTERY first."""
    eq, b, watch = simulate(town(dc_kw=15_000.0), 400, 21.7, soc=0.29, speeds={"lead": 0.67}, dc_kw=15_000.0)
    assert "refilling flywheels" not in watch.battery_modes
    assert eq.battery.discharged_mwh < 0.01 and watch.soc[-1] > 0.29      # it only charges, from the reactor


def test_a_flywheel_never_charges_the_battery():
    """The lead at 74 % (inside its band) while the battery charges a surplus: the lead
    keeps its energy (it gives it back only once the battery stops charging)."""
    eq, b, watch = simulate(town(sun_kw=550.0, dc_kw=6_000.0), 400, 1.7, start=NOON, soc=0.5, speeds={"lead": 0.74},
                            dc_kw=6_000.0)
    assert eq.battery.output_mw < -1.0                                     # the battery is charging...
    assert eq.flywheels.lead.speed > 0.735                                 # ...and the lead bank didn't feed it


# ---------------------------------------------------------------- the lead band and no parking

def test_a_lead_above_its_band_comes_back_through_the_grid_not_into_the_battery():
    """The lead at 80 % during a surplus the battery is soaking up: the lead gives its extra
    back (the reactor and the curtailment take it), and in every second it does, the
    battery is NOT charging: no flywheel -> battery transfer."""
    band = load_brain_config()["controller"]["dispatcher"]["lead_band"]
    eq, b, watch = simulate(town(sun_kw=550.0, dc_kw=6_000.0), 900, 1.7, start=NOON, soc=0.5, speeds={"lead": 0.80},
                            dc_kw=6_000.0)
    speeds, battery = np.array(watch.lead_speed), np.array(watch.battery_cmd)
    assert speeds[-1] <= band[1] + 0.005                                   # back inside 65-75 %
    above = speeds > band[1]
    assert above.any() and (battery[above] >= -1e-9).all()                 # never charging while it gives back
    assert eq.battery.output_mw < -1.0                                     # then the battery soaks up the surplus again


def test_a_lead_below_its_band_is_refilled_by_the_reactor_not_the_battery():
    band = load_brain_config()["controller"]["dispatcher"]["lead_band"]
    eq, b, watch = simulate(town(dc_kw=15_000.0), 900, 21.7, soc=0.55, speeds={"lead": 0.60}, dc_kw=15_000.0)
    speeds, battery = np.array(watch.lead_speed), np.array(watch.battery_cmd)
    assert speeds[-1] >= band[0] - 0.005                                   # back inside 65-75 %
    below = speeds[10:] < band[0]
    assert below.any() and (battery[10:][below] < 0.1).all()               # the battery didn't pay for it...
    assert max(sp - need for sp, need in zip(watch.setpoint[60:120], watch.need[60:120])) > 0.5   # ...the reactor did


def test_a_battery_at_its_target_takes_no_parked_surplus():
    """An hour before the peak the plan charges the battery toward 80 %. Below the target it
    charges (the reactor makes extra); at or above it, the reactor is trimmed to the need."""
    town_peak = town(dc_kw=25_000.0)                                       # 31.7 MW: above two modules' floor
    low, b_low, watch_low = simulate(town_peak, 300, 31.7, soc=0.60, peak_hour=1, dc_kw=25_000.0)
    full, b_full, watch_full = simulate(town_peak, 300, 31.7, soc=0.81, peak_hour=1, dc_kw=25_000.0)
    assert np.mean(watch_low.battery_cmd[60:]) < -0.5                      # below its target: a planned charge
    assert np.mean(watch_full.battery_cmd[60:]) > -0.05                    # at its target: nothing parked...
    excess = np.array(watch_full.setpoint[60:]) - np.array(watch_full.need[60:])
    holding = SHEETS["flywheels"]["standby_loss_fraction"] * sum(
        bank["units"] for bank in SHEETS["flywheels"]["banks"]) * SHEETS["flywheels"]["unit"]["power_kw"] / 1000
    assert np.mean(excess) < holding + 0.1                                 # ...the reactor runs at the need
                                                                           # (+ the flywheels' standby loss)



def test_the_module_trip_scheme_is_armed_only_when_storage_cannot_cover_a_module():
    from bridge.city_ai_messages import ModuleStatus
    from smart_grid_ai.control_algorithm.control_algorithm import Rooms

    b = brain(26.7)
    b.plan_day(START)
    status = type("S", (), {"armed_on_module_trip": ()})()
    big = tuple(ModuleStatus(name=f"module_{i}", state="running", output_mw=25.0, setpoint_mw=25.0, rated_mw=28.2)
                for i in (1, 2))
    plenty = Rooms(battery_out=10.0, battery_in=10.0, bank_out={"lead": 4.0, "reserve_1": 11.0, "reserve_2": 11.0},
                   bank_in={}, nuclear_max=56.4, battery_floor=0.3)
    spent = Rooms(battery_out=0.0, battery_in=10.0, bank_out={"lead": 4.0, "reserve_1": 0.0, "reserve_2": 11.0},
                  bank_in={}, nuclear_max=56.4, battery_floor=0.3)
    assert b._module_scheme(START, measured(modules=big), plenty, status) is None      # 25 MW < 26 + 10 + 2.8: keep it off
    assert b._module_scheme(START, measured(modules=big), spent, status) == ("data_center",)
    assert "if one reactor module trips" in b.log[-1]


def test_one_module_trip_at_the_peak_keeps_everyone_on():
    """Two modules share 33.7 MW; one trips. Storage and the other module cover it: nobody is cut."""
    peak = town(tile_kw=400.0, dc_kw=25_000.0)
    eq, b, watch = simulate(peak, 600, 33.7, events={60: [lambda e: e.trip_reactor("test", module="module_1")]},
                            soc=0.8, tile_kw=400.0, dc_kw=25_000.0)
    assert b.plan.modules == 2
    assert not opened_areas(watch)
    assert min(watch.hz) > SHEETS["grid"]["frequency_hz"]["safe_band"][0]
    assert any("REACTOR MODULE 1 TRIPPED" in line for line in b.log)
    assert "emergency" in watch.brain_modes


def test_a_bank_holding_its_speed_takes_its_standby_loss_from_the_grid():
    """All banks at 70 %, nothing happening: each holds its speed by drawing its ~2 % standby
    loss, and that comes from the reactor, not from the battery."""
    eq, b, watch = simulate(town(dc_kw=15_000.0), 600, 21.7, soc=0.55, dc_kw=15_000.0)
    assert eq.battery.discharged_mwh < 0.01                                # the battery pays nothing...
    assert all(abs(bank.speed - 0.70) < 0.002 for bank in eq.flywheels)    # ...and every bank holds 70 %
