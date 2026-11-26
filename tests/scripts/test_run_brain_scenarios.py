"""scripts/run_brain_scenarios.py: the city second by second, and each scenario's event."""

import numpy as np
import pandas as pd
import pytest

from scripts.run_brain_scenarios import (
    CLOUD_DOWN_S, CLOUD_TO, DC_DROP_TO, REPAIR_MIN, SCENARIOS, TILE_FAULT_KW, apply_event, cut_text, ramp,
    smooth_noise, to_seconds,
)

START = pd.Timestamp("2024-08-20 22:00", tz="UTC")
BY_KEY = {s.key: s for s in SCENARIOS}


def test_there_are_the_eight_scenarios_of_the_brief_plus_a_module_trip():
    assert [s.key for s in SCENARIOS] == list("abcdefgh") + ["h2"]
    assert all((s.event_at is None) == (s.key in "ab") for s in SCENARIOS)


def test_hourly_values_sit_in_the_middle_of_their_hour():
    hours = pd.date_range(START - pd.Timedelta(hours=1), periods=4, freq="h")
    hourly = pd.DataFrame({"x": [10.0, 20.0, 30.0, 40.0]}, index=hours)
    x = to_seconds(hourly, START, 7200)["x"]
    assert x[1800] == pytest.approx(20.0)           # the middle of the first hour of the window
    assert x[3600] == pytest.approx(25.0)           # half-way between two middles
    assert x[0] == pytest.approx(15.0)


def test_the_meter_noise_is_about_one_percent_and_smooth():
    z = smooth_noise(np.random.default_rng(0), 200_000, 0.01, 30.0)
    assert z.std() == pytest.approx(0.01, rel=0.05)
    assert np.corrcoef(z[:-1], z[1:])[0, 1] == pytest.approx(np.exp(-1 / 30), abs=0.01)


def test_ramp_goes_through_its_points_and_stays_flat_outside():
    f = ramp(100, [(10, 1.0), (20, 0.0)])
    assert f[0] == 1.0 and f[15] == pytest.approx(0.5) and f[99] == 0.0


def city(seconds=7200):
    demand = {area: np.full(seconds, 300.0) for area in ("homes_07", "hospital", "school", "data_center")}
    demand["data_center"][:] = 20_000.0
    solar = {"homes_07": np.full(seconds, 500.0)}
    return demand, solar


def test_a_fault_is_kept_apart_from_demand_and_the_crew_reports_the_repair():
    demand, solar = city()
    faults = {}
    events = apply_event(BY_KEY["c"], demand, solar, faults, 7200, 600)
    assert (demand["homes_07"] == 300.0).all()                          # customers' use is unchanged
    assert faults["homes_07"][599] == 0 and faults["homes_07"][600] == TILE_FAULT_KW
    repair = 600 + REPAIR_MIN * 60
    assert faults["homes_07"][repair] == 0 and repair in events


def test_the_data_center_drops_to_10_percent_and_comes_back():
    demand, solar = city(10_000)
    apply_event(BY_KEY["d"], demand, solar, {}, 10_000, 600)
    dc = demand["data_center"]
    assert dc[599] == pytest.approx(20_000) and dc[600] == pytest.approx(20_000 * DC_DROP_TO)
    assert dc[-1] == pytest.approx(20_000)


def test_the_cloud_takes_80_percent_of_the_sun_in_60_seconds():
    demand, solar = city()
    apply_event(BY_KEY["e"], demand, solar, {}, 7200, 600)
    sun = solar["homes_07"]
    assert sun[600] == pytest.approx(500.0) and sun[600 + CLOUD_DOWN_S] == pytest.approx(500.0 * CLOUD_TO)
    assert sun[-1] == pytest.approx(500.0)


def test_the_reactor_trip_is_an_equipment_event():
    demand, solar = city()
    events = apply_event(BY_KEY["h"], demand, solar, {}, 7200, 600)
    tripped = []

    class Equipment:
        def trip_reactor(self, why, module=None):
            tripped.append(module)

    for happen in events[600]:
        happen(Equipment())
    assert tripped == [None]                                    # h: the whole plant


def test_h2_trips_only_one_module():
    demand, solar = city()
    events = apply_event(BY_KEY["h2"], demand, solar, {}, 7200, 600)
    tripped = []

    class Equipment:
        def trip_reactor(self, why, module=None):
            tripped.append(module)

    for happen in events[600]:
        happen(Equipment())
    assert tripped == ["module_1"]


def test_cut_text_says_who_why_and_how_long():
    card = {"cut": {"homes_07": {"seconds": 1800.0, "why": "isolate"}, "data_center": {"seconds": 60, "why": "x"}},
            "dc_backup_min": 0.0, "dc_paused_min": 0.0}
    assert cut_text(card) == "house tile 7 (isolated) 30 min"
    assert cut_text({"cut": {}, "dc_backup_min": 0.0, "dc_paused_min": 0.0}) == "nobody"
