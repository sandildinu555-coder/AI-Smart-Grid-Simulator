"""The app's live grid: the city, the equipment and the brain, second by second.

The two long tests run a whole simulated day (86,400 brain seconds, 0.1 s physics)
in REPLAY and in LIVE, and check the grid balances all day: what the sources give
equals what the town draws, except for the tiny difference the spinning mass
covers (the swing equation's imbalance), and the frequency never leaves its safe band.
"""

import numpy as np
import pandas as pd
import pytest

from smart_grid.control_room.city_signal import CitySignal
from smart_grid.control_room.live_grid import History, LiveGrid
from smart_grid.grid_assets.datasheets import load_datasheets
from smart_grid.grid_brain.brain_data import load_brain_config
from smart_grid.virtual_city_engine.engine import DATASET_CSV, DEMAND_MODEL
from smart_grid.virtual_city_engine.weather_generator import WEATHER_LSTM

SHEETS = load_datasheets()
NEEDS_DATA = pytest.mark.skipif(not DATASET_CSV.exists(), reason="build the dataset first")


@pytest.fixture(scope="module")
def replay_engine():
    from smart_grid.virtual_city_engine.engine import VirtualCityEngine
    return VirtualCityEngine(mode="replay")


@pytest.fixture(scope="module")
def replay_tables():
    from smart_grid.control_room.brain_feed import replay_data
    return replay_data(load_brain_config())


# ═══════════════════════════════════════════════════════════════════════════
# The city signal
# ═══════════════════════════════════════════════════════════════════════════

@NEEDS_DATA
def test_the_city_signal_sits_on_each_hour_s_middle(replay_engine):
    from smart_grid.control_room.city_signal import city_hour

    quiet = dict(SHEETS["meters"], noise_fraction=0.0)
    signal = CitySignal(replay_engine, quiet)
    hour = pd.Timestamp("2024-08-20 22:00", tz="UTC")
    demand, solar = signal.at(hour + pd.Timedelta(minutes=30))                # the hour's middle
    expected, _ = city_hour(replay_engine.state_at(hour))
    assert demand["data_center"] == pytest.approx(expected["data_center"])
    halfway, _ = signal.at(hour + pd.Timedelta(minutes=60))                    # between two middles
    after, _ = city_hour(replay_engine.state_at(hour + pd.Timedelta(hours=1)))
    assert halfway["data_center"] == pytest.approx((expected["data_center"] + after["data_center"]) / 2)


@NEEDS_DATA
def test_the_meters_wiggle_by_about_one_percent(replay_engine):
    signal = CitySignal(replay_engine, SHEETS["meters"])
    t = pd.Timestamp("2024-08-20 22:30", tz="UTC")
    values = np.array([signal.at(t)[0]["hospital"] for _ in range(2000)])
    assert 0.002 < values.std() / values.mean() < 0.03


def test_the_history_keeps_one_point_a_minute():
    history = History(hours=1)
    t0 = pd.Timestamp("2024-01-01", tz="UTC")
    point = {name: 1.0 for name in ("nuclear", "solar", "battery", "flywheels", "backup", "demand", "data_center", "soc",
                                    "speed_lead", "speed_reserve_1", "speed_reserve_2")}
    for k in range(3 * 60 + 1):
        history.add(t0 + pd.Timedelta(seconds=k), dict(point, hz=60.0 + 0.01 * (k % 60 == 30), hz_low=0, hz_high=0))
    assert len(history) == 3
    assert max(history.series["hz_high"]) == pytest.approx(60.01) and min(history.series["hz_low"]) == pytest.approx(60.0)


@NEEDS_DATA
def test_the_graphs_and_the_control_panel_get_their_numbers(replay_engine, replay_tables):
    """Stage 7A: every Graphs series is recorded, the three demand lines add up to the
    total, the weather row follows the engine's hour, and today's counters run."""
    from smart_grid.control_room.live_grid import SERIES

    grid = LiveGrid(replay_engine, lambda t: replay_tables)
    start = pd.Timestamp("2024-04-10 15:00", tz="UTC")                       # 10:00 in Houston: sunny
    grid.advance(start)
    grid.advance(start + pd.Timedelta(minutes=10))
    s = {name: np.array(values) for name, values in grid.history.series.items()}
    assert set(s) == set(SERIES) and len(grid.history) >= 9
    assert np.allclose(s["houses"] + s["utilities"] + s["data_center"], s["demand"])
    assert np.all(s["nuclear_floor"] <= s["nuclear_rated"])
    weather = replay_engine.state_at(start).weather
    assert s["temp_c"][0] == pytest.approx(weather["temp_c"], abs=2.0)
    assert s["sunlight"].max() > 0 and np.all(s["snow_cm_h"] == 0)            # a warm April morning
    # Ten minutes of nuclear: about its average output x 1/6 h.
    assert grid.energy.mwh["nuclear"] == pytest.approx(s["nuclear"].mean() / 6, rel=0.05)
    assert grid.plan_report().modules_today in (1, 2)


# ═══════════════════════════════════════════════════════════════════════════
# Keeping up with the clock
# ═══════════════════════════════════════════════════════════════════════════

@NEEDS_DATA
def test_a_tight_budget_stops_early_and_says_so(replay_engine, replay_tables):
    grid = LiveGrid(replay_engine, lambda t: replay_tables)
    start = pd.Timestamp("2024-08-20 05:00", tz="UTC")
    grid.advance(start)
    assert grid.advance(start + pd.Timedelta(hours=1), frame_seconds=0.001) is False
    assert grid.brain_limited and start < grid.t < start + pd.Timedelta(minutes=5)


@NEEDS_DATA
def test_a_big_jump_starts_the_grid_afresh(replay_engine, replay_tables):
    grid = LiveGrid(replay_engine, lambda t: replay_tables)
    grid.advance(pd.Timestamp("2024-08-20 05:00", tz="UTC"))
    later = pd.Timestamp("2024-08-25 05:00", tz="UTC")
    grid.advance(later)
    assert grid.t == later and len(grid.history) == 0
    assert "plan:" in grid.brain.log[0]


@NEEDS_DATA
def test_the_first_replay_day_has_no_history_and_the_brain_still_plans(replay_engine, replay_tables):
    grid = LiveGrid(replay_engine, lambda t: replay_tables)
    grid.advance(pd.Timestamp("2022-01-01 06:00", tz="UTC"))                  # REPLAY's very first hour
    assert "no forecast yet" in grid.brain.log[0]
    grid.advance(pd.Timestamp("2022-01-01 06:10", tz="UTC"))
    assert 59.9 < grid.status.frequency_hz < 60.1


# ═══════════════════════════════════════════════════════════════════════════
# A whole simulated day: the grid balances, in REPLAY and in LIVE
# ═══════════════════════════════════════════════════════════════════════════

def run_a_day(grid, start):
    """Advance second by second for 24 h; returns (sources - demand, imbalance, frequency) per second."""
    grid.advance(start)
    gaps, imbalances, hz = [], [], []
    t = start
    for _ in range(24 * 60):
        t = t + pd.Timedelta(minutes=1)
        grid.advance(t)
        gaps.append(grid.sources_mw - grid.flows["demand"])
        imbalances.append(grid.flows["imbalance"])
        hz.append(grid.status.frequency_hz)
    return np.array(gaps), np.array(imbalances), np.array(hz)


def check_balance(gaps, imbalances, hz):
    safe = SHEETS["grid"]["frequency_hz"]["safe_band"]
    # Sources - demand IS the swing equation's imbalance: nothing appears or vanishes.
    np.testing.assert_allclose(gaps, imbalances, atol=1e-6)
    # ...and that imbalance stays tiny: the spinning mass only covers what the machines haven't yet.
    assert np.abs(imbalances).mean() < 0.15 and np.percentile(np.abs(imbalances), 99) < 1.0
    assert safe[0] < hz.min() and hz.max() < safe[1]


@NEEDS_DATA
def test_a_whole_replay_day_balances(replay_engine, replay_tables):
    grid = LiveGrid(replay_engine, lambda t: replay_tables)
    check_balance(*run_a_day(grid, pd.Timestamp("2024-04-03 05:00", tz="UTC")))     # the sunniest noon of 2024
    assert len(grid.history) >= 24 * 60 - 1


@pytest.mark.skipif(not DATASET_CSV.exists() or not DEMAND_MODEL.exists() or not WEATHER_LSTM.exists(),
                    reason="LIVE needs the dataset, the demand model and the weather LSTM")
def test_a_whole_live_day_balances():
    from smart_grid.control_room.brain_feed import LiveFeed
    from smart_grid.virtual_city_engine.engine import VirtualCityEngine
    from smart_grid.virtual_city_engine.weather_generator import load_weather_generator

    engine = VirtualCityEngine(mode="replay")
    generator = load_weather_generator(engine.table, engine.site, kind="lstm", clear_w_m2=engine.replay.clear_w_m2)
    engine.use_generator(generator)
    engine.set_mode("generate")
    feed = LiveFeed(engine, load_brain_config())
    grid = LiveGrid(engine, feed.update)
    start = pd.Timestamp("2026-07-15 05:00", tz="UTC")                               # a LIVE summer day
    check_balance(*run_a_day(grid, start))
    assert "no forecast yet" not in grid.brain.log[0]                              # the forecaster had its week
    assert len(feed.log) >= 8 * 24                                                 # 8 days of meters, kept up to date
