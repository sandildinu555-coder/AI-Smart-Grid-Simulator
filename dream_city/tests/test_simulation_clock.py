"""The simulation clock: real dates, US Central time (Houston), daylight saving."""

from datetime import datetime, timedelta, timezone

import pytest

from dream_city.time_and_sky.simulation_clock import SimulationClock, short_zone_name


def test_starts_at_the_given_local_time():
    clock = SimulationClock("2026-06-21 05:30")
    assert clock.time_text == "05:30:00"
    assert clock.date_text == "Sun 21 Jun 2026"
    assert clock.zone_text == "CDT"
    assert clock.day == 1


def test_winter_shows_standard_time():
    assert SimulationClock("2026-12-21 12:00").zone_text == "CST"


def test_default_speed_is_one_sim_hour_per_real_minute():
    clock = SimulationClock("2026-06-21 05:30")
    clock.update(60.0)                      # one real minute
    assert clock.time_text == "06:30:00"


def test_pause_stops_time():
    clock = SimulationClock("2026-06-21 05:30")
    clock.toggle_pause()
    clock.update(60.0)
    assert clock.time_text == "05:30:00"


def test_spring_forward_skips_an_hour():
    # 8 March 2026: US clocks jump from 02:00 CST to 03:00 CDT.
    clock = SimulationClock("2026-03-08 01:30")
    clock.update(60.0)                      # one real minute = one sim hour
    assert clock.time_text == "03:30:00"
    assert clock.zone_text == "CDT"


def test_shift_days_keeps_the_wall_clock_time_across_dst():
    clock = SimulationClock("2026-03-07 12:00")
    clock.shift_days(1)
    assert clock.now.replace(tzinfo=None) == datetime(2026, 3, 8, 12, 0)
    clock.shift_days(-1)
    assert clock.now.replace(tzinfo=None) == datetime(2026, 3, 7, 12, 0)


def test_shift_months_clamps_the_day():
    clock = SimulationClock("2026-01-31 09:00")
    clock.shift_months(1)
    assert clock.now.replace(tzinfo=None) == datetime(2026, 2, 28, 9, 0)
    clock.shift_months(11)
    assert clock.now.replace(tzinfo=None) == datetime(2027, 1, 28, 9, 0)


def test_speed_steps():
    clock = SimulationClock()
    assert clock.speed == 60
    clock.faster()
    assert clock.speed == 600
    for _ in range(10):
        clock.slower()
    assert clock.speed == 1


def test_reset_goes_back_to_the_start():
    clock = SimulationClock("2026-06-21 05:30")
    clock.update(3600)
    clock.reset()
    assert clock.time_text == "05:30:00"


def test_the_default_is_houston_in_summer_2024():
    clock = SimulationClock()
    assert clock.zone.key == "America/Chicago"
    assert clock.date_text == "Fri 21 Jun 2024" and clock.zone_text == "CDT"


def test_the_clock_stays_inside_the_replayed_data():
    clock = SimulationClock("2024-12-31 22:30", earliest="2022-01-01 00:00", latest="2024-12-31 23:59")
    clock.update(3600.0)                    # an hour of real time = 60 sim hours: past the end
    assert clock.now.replace(tzinfo=None) == datetime(2024, 12, 31, 23, 59)
    assert clock.paused                     # time stops at the end of the data
    clock.jump_to(datetime(2021, 6, 1, 12, 0))
    assert clock.now.replace(tzinfo=None) == datetime(2022, 1, 1, 0, 0)


def test_restart_moves_the_start_and_the_limits():
    clock = SimulationClock("2022-01-01 00:00", earliest="2022-01-01 00:00", latest="2024-12-31 23:59")
    clock.faster()
    clock.paused = True
    clock.restart(datetime(2026, 11, 25, 18, 0, tzinfo=timezone.utc))     # LIVE: no limits
    assert clock.now_utc == datetime(2026, 11, 25, 18, 0, tzinfo=timezone.utc)
    assert clock.latest_utc is None and clock.earliest_utc is None
    assert clock.speed == 60 and not clock.paused                         # back to the defaults
    clock.update(60.0)
    clock.reset()                                                         # RESET: this new start
    assert clock.now_utc == datetime(2026, 11, 25, 18, 0, tzinfo=timezone.utc)


def test_at_latest_once_the_end_is_reached():
    clock = SimulationClock("2024-12-31 22:00", latest="2024-12-31 23:00")
    assert not clock.at_latest
    clock.update(3600.0)
    assert clock.at_latest and clock.paused


def test_short_zone_names():
    windows = timezone(timedelta(hours=-5), "Eastern Standard Time")     # what Windows reports
    assert short_zone_name(datetime(2026, 11, 25, tzinfo=windows)) == "EST"
    assert short_zone_name(datetime(2026, 7, 1, tzinfo=SimulationClock().zone)) == "CDT"
    assert short_zone_name(datetime(2026, 7, 1, tzinfo=timezone(timedelta(hours=5, minutes=30)))) == "UTC+05:30"
