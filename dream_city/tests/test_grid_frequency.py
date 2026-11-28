"""The swing equation: RoCoF by hand, the damping's steady state, and the bands."""

import pytest

from dream_city.power_equipment.datasheet_reader import load_datasheets
from dream_city.power_equipment.grid_frequency import GridFrequency, swing_step

GRID = load_datasheets()["grid"]
BASE = 40.6


def test_rocof_right_after_a_loss_matches_the_hand_calculation():
    # Losing 5 MW with H = 6 s on a 40.6 MW base: 5 / (2 x 6 x 40.6) x 60 = 0.616 Hz/s
    _, rocof = swing_step(0.0, -5.0, 6.0, 0.1, BASE, damping=1.0)
    assert rocof == pytest.approx(-5 / (2 * 6 * BASE) * 60)


def test_less_inertia_falls_faster():
    _, heavy = swing_step(0.0, -5.0, 5.0, 0.1, BASE, 1.0)
    _, light = swing_step(0.0, -5.0, 2.0, 0.1, BASE, 1.0)
    assert light / heavy == pytest.approx(2.5)


def test_with_damping_alone_the_frequency_settles_where_the_motors_balance_it():
    f = GridFrequency(GRID, BASE)
    for _ in range(3000):
        f.step(0.1, -0.2, 4.0)
    # D x (df / f0) x base = 0.2 MW  ->  df = 0.2 / (1 x 40.6) x 60 = 0.296 Hz below 60
    assert f.hz == pytest.approx(60 - 0.2 / (GRID["load_damping"] * BASE) * 60, abs=1e-3)


def test_balance_keeps_60_hz_and_the_records_work():
    f = GridFrequency(GRID, BASE)
    for _ in range(100):
        f.step(0.1, 0.0, 4.0)
    assert f.hz == 60.0 and f.zone() == "normal" and f.unsafe_s == 0.0
    for _ in range(50):
        f.step(0.1, -10.0, 4.0)
    assert f.lowest_hz < 59.5 and f.unsafe_s > 0 and f.worst_rocof_hz_s < 0


def test_windowed_rocof_reads_a_steady_slope_and_ignores_an_instant():
    steady = GridFrequency(GRID, BASE)
    for _ in range(5):
        steady.step(0.1, -5.0, 6.0)                       # the first 0.5 s of a 5 MW shortage
    # The hand calculation (0.616 Hz/s), a little less: the motors' damping already eases it.
    assert steady.rocof_window_hz_s == pytest.approx(-5 / (2 * 6 * BASE) * 60, rel=0.05)
    blip = GridFrequency(GRID, BASE)
    blip.step(0.005, -40.0, 0.3)                          # one very steep 5 ms step...
    for _ in range(10):
        blip.step(0.1, 0.0, 6.0)                          # ...then calm
    assert abs(blip.worst_rocof_hz_s) < abs(-40 / (2 * 0.3 * BASE) * 60) / 20   # a relay sees far less


@pytest.mark.parametrize("hz, zone", [(60.0, "normal"), (59.9, "alert"), (60.7, "unsafe"), (58.0, "trip")])
def test_zones(hz, zone):
    f = GridFrequency(GRID, BASE)
    f.df_hz = hz - 60.0
    assert f.zone() == zone


def test_no_inertia_is_refused():
    with pytest.raises(ValueError):
        swing_step(0.0, 1.0, 0.0, 0.1, BASE, 1.0)
