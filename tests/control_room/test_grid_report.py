"""What the Control Panel reports about today: energy since midnight, forecast vs actual, the plan.

Small made-up inputs, so these run without any data files.
"""

import numpy as np
import pandas as pd
import pytest

from smart_grid.control_room.grid_report import EnergyToday, ForecastCheck, plan_report, step_hour

ZONE = "America/Chicago"
MIDNIGHT = pd.Timestamp("2024-04-10 00:00", tz=ZONE).tz_convert("UTC")      # 05:00 UTC (CDT)


class Plan:
    """A stand-in for the brain's DayPlan: the same fields the report reads."""

    def __init__(self, need, low=None, high=None, modules=2):
        self.issue_utc = MIDNIGHT
        self.need_mw = np.asarray(need, dtype=float)
        self.soc_target = np.full(24, 0.5) if low is None else np.asarray(low, dtype=float)
        self.soc_high = None if high is None else np.asarray(high, dtype=float)
        self.modules = modules

    def at(self, t):
        hour = min(int((pd.Timestamp(t) - self.issue_utc) / pd.Timedelta(hours=1)), 23)
        high = self.soc_target if self.soc_high is None else self.soc_high
        return self.need_mw[hour], 0.0, 0.0, self.soc_target[hour], high[hour]


class Module:
    def __init__(self, state):
        self.state = state


class Status:
    modules = (Module("running"), Module("standby"))


def test_the_step_ending_at_midnight_belongs_to_yesterday():
    assert step_hour(MIDNIGHT, 1.0, ZONE) == (pd.Timestamp("2024-04-09").date(), 23)
    assert step_hour(MIDNIGHT + pd.Timedelta(seconds=1), 1.0, ZONE) == (pd.Timestamp("2024-04-10").date(), 0)


def test_energy_today_integrates_power_and_starts_again_at_midnight():
    energy = EnergyToday(ZONE)
    t = MIDNIGHT - pd.Timedelta(hours=1)
    # Yesterday's last hour: 30 MW of nuclear for 3,600 one-second steps = 30 MWh.
    for k in range(1, 3601):
        energy.add(t + pd.Timedelta(seconds=k), 1.0, 30.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    assert energy.mwh["nuclear"] == pytest.approx(30.0)
    # Today: 600 s steps (a what-if's coarse steps work the same way).
    for k in range(1, 7):
        energy.add(MIDNIGHT + pd.Timedelta(seconds=600 * k), 600.0, 20.0, 2.0, -3.0, 1.0, 0.1 * k, 0.0)
    m = energy.mwh
    assert m["nuclear"] == pytest.approx(20.0)                 # yesterday's 30 MWh are gone
    assert m["solar"] == pytest.approx(2.0) and m["curtailed"] == pytest.approx(1.0)
    assert m["battery_in"] == pytest.approx(3.0) and m["battery_out"] == 0.0
    assert m["steam_dumped"] == pytest.approx(0.6)             # a running total 0.0 -> 0.6 grew by 0.6


def test_forecast_check_measures_the_error_of_whole_hours_only():
    check = ForecastCheck(ZONE)
    need = np.full(24, 20.0)
    for k in range(60, 2 * 3600 + 1800 + 1, 60):              # 00:00 to 02:30, one-minute steps
        t = MIDNIGHT + pd.Timedelta(seconds=k)
        hour = (k - 1) // 3600
        check.add(t, 60.0, 21.0 if hour == 0 else 18.0)      # 1 MW above, then 2 MW below
    report = check.report(Plan(need), MIDNIGHT + pd.Timedelta(hours=2, minutes=30))
    assert report.hours_done == 2
    assert report.mae_mw == pytest.approx(1.5)
    assert report.bias_mw == pytest.approx(-0.5)               # on average the need ran below the forecast
    assert report.forecast_peak_mw == 20.0 and report.forecast_mwh == pytest.approx(480.0)
    assert report.now_actual_mw == pytest.approx(18.0)


def test_no_report_without_todays_plan():
    yesterday = Plan(np.full(24, 20.0))
    assert ForecastCheck(ZONE).report(yesterday, MIDNIGHT + pd.Timedelta(days=1, hours=3)) is None
    assert plan_report(None, Status(), MIDNIGHT, ZONE) is None


def test_the_plan_report_finds_the_next_change_of_the_battery_band():
    low = np.full(24, 0.5)
    low[15:20] = [0.56, 0.62, 0.68, 0.74, 0.8]                # charging toward a 19:00 peak
    report = plan_report(Plan(np.full(24, 25.0), low=low, high=np.maximum(low, 0.6), modules=1),
                         Status(), MIDNIGHT + pd.Timedelta(hours=9), ZONE)
    assert report.modules_today == 1 and report.modules_online == 1 and report.modules_total == 2
    assert report.top_target == pytest.approx(0.8) and report.top_target_hour == 19
    assert report.next_change == "15:00: battery band 56%-60%"
    late = plan_report(Plan(np.full(24, 25.0)), Status(), MIDNIGHT + pd.Timedelta(hours=22), ZONE)
    assert late.next_change.startswith("00:00")
