"""The what-if (Stage 7B): a COPY of the world and the brain, re-run with other weather.

The promise to keep: the REAL simulation never changes. The first test runs the
real grid twice, once alone and once while what-ifs are made and run from it every
hour, and compares every second's meter readings byte for byte.

By default the "test day" is a 3-hour window (each run costs ~2 ms per simulated
second, so a full day twice takes ~6 minutes). Set SMART_GRID_FULL_DAY=1 to run
the whole 24 hours.
"""

import io
import os

import numpy as np
import pandas as pd
import pytest

from smart_grid.control_room.live_grid import LiveGrid
from smart_grid.control_room.what_if import WhatIfGrid, WhatIfWeather, engine_copy
from smart_grid.grid_assets.datasheets import load_datasheets
from smart_grid.grid_assets.grid import GridEquipment
from smart_grid.grid_brain.brain_data import load_brain_config
from smart_grid.virtual_city_engine.engine import DATASET_CSV, DEMAND_MODEL

NEEDS_DATA = pytest.mark.skipif(not DATASET_CSV.exists() or not DEMAND_MODEL.exists(),
                                reason="needs the dataset and the demand model")
HOUSTON = "America/Chicago"
# 20 Aug 2024, the 2024 peak day: from 14:00 Houston the reactor runs above its floor
# and the roofs still make a lot, so clouds and heat must move it.
AFTERNOON = pd.Timestamp("2024-08-20 14:00", tz=HOUSTON).tz_convert("UTC")


@pytest.fixture(scope="module")
def engine():
    from smart_grid.virtual_city_engine.engine import VirtualCityEngine
    return VirtualCityEngine(mode="replay")


@pytest.fixture(scope="module")
def tables():
    from smart_grid.control_room.brain_feed import replay_data
    return replay_data(load_brain_config())


class RecordingGrid(LiveGrid):
    """A live grid that writes every second's meter reading as text (the 'meter log')."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.log = io.StringIO()

    def _second(self):
        super()._second()
        m, st = self.meters, self.status
        areas = ",".join(f"{area}={kw!r}" for area, kw in sorted(m.area_kw.items()))
        self.log.write(f"{self.t},{m.total_demand_kw!r},{m.rooftop_solar_kw!r},{st.frequency_hz!r},"
                       f"{st.nuclear_mw!r},{st.battery_soc!r},{areas}\n")


def run_real(engine, tables, start, hours, with_what_ifs):
    grid = RecordingGrid(engine, lambda t: tables)
    grid.advance(start)
    made = []
    for hour in range(1, hours + 1):
        grid.advance(start + pd.Timedelta(hours=hour))
        if with_what_ifs:
            # Every hour: a what-if from the copy saved ~24 h back (here: the start), run to now.
            what_if = WhatIfGrid(grid, WhatIfWeather(cloud_pct=100.0, temperature_c=40.0, snow_cm_h=1.0), grid.t)
            what_if.advance(grid.t)
            made.append(what_if)
    return grid, made


@pytest.fixture(scope="module")
def afternoon(engine, tables):
    """The real grid over a 3 h afternoon (shared by the tests below)."""
    grid = LiveGrid(engine, lambda t: tables)
    grid.advance(AFTERNOON)
    for quarter in range(1, 13):
        grid.advance(AFTERNOON + pd.Timedelta(minutes=15 * quarter))
    return grid


def series(grid, name):
    return np.array(grid.history.series[name], dtype=float)


# ═══════════════════════════════════════════════════════════════════════════
# 1. The real simulation never changes
# ═══════════════════════════════════════════════════════════════════════════

@NEEDS_DATA
def test_the_real_meter_log_is_identical_with_and_without_what_ifs(engine, tables):
    hours = 24 if os.environ.get("SMART_GRID_FULL_DAY") == "1" else 3
    start = pd.Timestamp("2024-08-20 09:00", tz=HOUSTON).tz_convert("UTC")
    alone, _ = run_real(engine, tables, start, hours, with_what_ifs=False)
    beside, made = run_real(engine, tables, start, hours, with_what_ifs=True)
    assert len(made) == hours and all(w.caught_up for w in made)
    assert alone.log.getvalue() == beside.log.getvalue()                   # byte for byte
    assert alone.brain.log == beside.brain.log
    assert engine.overrides == {}                                          # the real engine never got one


@NEEDS_DATA
def test_a_what_if_leaves_the_real_graphs_alone(afternoon):
    before = {name: series(afternoon, name) for name in ("nuclear", "solar", "soc", "hz")}
    what_if = WhatIfGrid(afternoon, WhatIfWeather(cloud_pct=100.0), afternoon.t)
    what_if.advance(afternoon.t)
    for name, values in before.items():
        assert np.array_equal(series(afternoon, name), values)


# ═══════════════════════════════════════════════════════════════════════════
# 2. APPLY changes the graphs' data; RESET (dropping the copy) shows the real data
# ═══════════════════════════════════════════════════════════════════════════

def run_what_if(grid, **weather):
    what_if = WhatIfGrid(grid, WhatIfWeather(**weather), grid.t)
    assert what_if.advance(grid.t) and what_if.caught_up and what_if.progress == 1.0
    return what_if


@NEEDS_DATA
def test_with_no_change_the_copy_follows_the_real_grid(afternoon):
    """The 30 s steps and the settled physics are an approximation: check it is a close one."""
    copy = run_what_if(afternoon)
    n = min(len(copy.history), len(afternoon.history))
    gap = np.abs(series(copy, "nuclear")[:n] - series(afternoon, "nuclear")[:n]).mean()
    assert gap < 0.5                                                       # MW, on a ~30 MW town
    assert abs(series(copy, "soc")[-1] - series(afternoon, "soc")[-1]) < 0.05
    assert np.all(np.abs(series(copy, "hz") - 60.0) < 0.5)                 # never near the safe band's edge


@NEEDS_DATA
def test_more_clouds_less_solar_and_nuclear_rises(afternoon):
    cloudy = run_what_if(afternoon, cloud_pct=100.0)
    assert series(cloudy, "solar").mean() < 0.6 * series(afternoon, "solar").mean()
    assert series(cloudy, "nuclear").mean() > series(afternoon, "nuclear").mean() + 0.3
    assert np.all(series(cloudy, "cloud_pct") > 99.0)                      # the weather row shows the what-if


@NEEDS_DATA
def test_fewer_clouds_more_solar_and_nuclear_falls(afternoon):
    clear = run_what_if(afternoon, cloud_pct=0.0)
    assert series(clear, "solar").mean() + series(clear, "curtailed").mean() > \
        series(afternoon, "solar").mean() + series(afternoon, "curtailed").mean()
    assert series(clear, "nuclear").mean() < series(afternoon, "nuclear").mean()


@NEEDS_DATA
def test_hotter_means_more_air_conditioning_and_data_center_cooling(afternoon):
    real_now = float(afternoon.engine.state_at(afternoon.t).weather["temp_c"])
    hot = run_what_if(afternoon, temperature_c=real_now + 8.0)
    assert series(hot, "houses").mean() > series(afternoon, "houses").mean()
    assert series(hot, "data_center").mean() > series(afternoon, "data_center").mean()
    assert series(hot, "demand").mean() > series(afternoon, "demand").mean() + 0.5
    # The temperature keeps its afternoon shape, shifted by the same +8 C.
    assert np.allclose(series(hot, "temp_c")[-60:] - series(afternoon, "temp_c")[-60:], 8.0, atol=0.01)


@NEEDS_DATA
def test_snow_covers_the_panels_and_rain_does_not(afternoon):
    snowy = run_what_if(afternoon, snow_cm_h=2.0, temperature_c=-3.0, real_temperature_c=None)
    assert series(snowy, "snow_cm_h").max() > 1.5 and series(snowy, "rain_mm_h").max() < 0.5
    assert series(snowy, "solar").mean() < 0.1 * series(afternoon, "solar").mean()      # buried panels
    rainy = run_what_if(afternoon, rain_mm_h=5.0)
    assert series(rainy, "snow_cm_h").max() == 0.0 and series(rainy, "rain_mm_h").min() > 4.9


@NEEDS_DATA
def test_a_real_restart_makes_the_what_if_stale(engine, tables):
    grid = LiveGrid(engine, lambda t: tables)
    grid.advance(AFTERNOON)
    grid.advance(AFTERNOON + pd.Timedelta(minutes=20))
    what_if = WhatIfGrid(grid, WhatIfWeather(cloud_pct=50.0), grid.t)
    assert not what_if.stale
    grid.advance(AFTERNOON + pd.Timedelta(days=3))                         # a jump: the grid starts afresh
    assert what_if.stale


# ═══════════════════════════════════════════════════════════════════════════
# 3. The pieces
# ═══════════════════════════════════════════════════════════════════════════

@NEEDS_DATA
def test_the_engine_copy_has_its_own_overrides(engine):
    twin = engine_copy(engine)
    twin.set_override("cloud", 100.0, since_utc=AFTERNOON)
    assert engine.overrides == {} and twin.overrides
    assert twin.state_at(AFTERNOON).weather["cloud_pct"] == 100.0
    assert engine.state_at(AFTERNOON).weather["cloud_pct"] != 100.0


@NEEDS_DATA
def test_sunlight_follows_the_clouds(engine):
    """Sunlight is not a slider: more cloud, less light (Kasten & Czeplak), and none at night."""
    noon = pd.Timestamp("2024-08-20 13:00", tz=HOUSTON).tz_convert("UTC")
    light = []
    for cover in (0.0, 40.0, 80.0, 100.0):
        twin = engine_copy(engine)
        twin.set_override("cloud", cover, since_utc=noon)
        light.append(twin.state_at(noon).weather["solar_w_m2"])
    assert light == sorted(light, reverse=True) and light[0] > 800 and light[-1] < 0.3 * light[0]
    night = pd.Timestamp("2024-08-20 02:00", tz=HOUSTON).tz_convert("UTC")
    twin = engine_copy(engine)
    twin.set_override("cloud", 0.0, since_utc=night)
    assert twin.state_at(night).weather["solar_w_m2"] == pytest.approx(0.0, abs=1.0)


@NEEDS_DATA
def test_snow_on_a_hot_day_falls_as_rain(engine):
    """Pushback, physics: the snow slider is snow only where it is cold enough."""
    twin = engine_copy(engine)
    twin.set_override("snow", 3.0, since_utc=AFTERNOON)
    hot = twin.state_at(AFTERNOON).weather                                 # ~36 C in Houston in August
    assert hot["snow_cm_h"] == 0.0 and hot["rain_mm_h"] == pytest.approx(3.0) and hot["panel_snow"] == 0.0


def test_the_settled_physics_holds_a_steady_frequency():
    """A 30 s step solves for the frequency where droop + governors + damping close the gap.
    With the governor inside the solve, step after step gives the SAME frequency (no swinging)."""
    sheets = load_datasheets()
    equipment = GridEquipment(sheets, nuclear_mw=30.0, nuclear_modules=2)
    demand = {"data_center": 27_000.0}                                     # 3 MW less than the reactor
    frequencies = [equipment.coarse_step(30.0, demand, {}) for _ in range(6)]
    assert all(60.0 < hz < 60.3 for hz in frequencies)
    assert max(frequencies[1:]) - min(frequencies[1:]) < 0.01
    # The balance: what is left is exactly what the load's damping takes at that frequency.
    f0, base = equipment.frequency.f0, equipment.base_mw
    assert equipment.imbalance_mw == pytest.approx(equipment.frequency.damping * (frequencies[-1] - f0) / f0 * base,
                                                   abs=1e-4)


def test_the_banner_names_only_what_changed():
    assert WhatIfWeather().describe() == "no change" and not WhatIfWeather().changed
    weather = WhatIfWeather(cloud_pct=80.0, temperature_c=40.0, real_temperature_c=32.0, snow_cm_h=2.0)
    assert weather.describe() == "clouds 80 %, temp +8.0 °C, snow 2.0 cm/h"
