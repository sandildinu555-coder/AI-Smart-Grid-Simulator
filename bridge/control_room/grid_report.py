"""What the Control Panel reports about the grid today (Stage 7A), engine side.

Three read-outs, all from what the control room already sees every second:

  EnergyToday     the energy since local midnight (MWh): nuclear, rooftop solar,
                  battery out and in, solar curtailed, steam dumped, energy not
                  delivered (customers in the dark)
  ForecastCheck   the brain's forecast of today's nuclear need against the need
                  the meters actually showed, hour by hour, and the error so far
  plan_report     the day plan: modules today, the battery's target band, the
                  next planned change

The control room is the wiring between the world and the brain (it imports both),
so reading the brain's day plan here is allowed; the brain itself still talks to
the world only through bridge/city_ai_messages.py. Never imports Pygame.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

ENERGY_NAMES = ("nuclear", "solar", "battery_out", "battery_in", "curtailed", "steam_dumped", "not_delivered")


_LOCAL_HOURS = {}


def step_hour(t_utc, seconds: float, zone: str) -> tuple:
    """(local date, local hour) of the middle of the step that just ENDED at t.
    WHY the middle: the value recorded at t covers the step before t, so the step
    ending at 00:00:00 still belongs to yesterday's 23:00 hour.
    WHY a cache by UTC hour: converting time zones every second is slow, and
    Houston's offset from UTC is a whole number of hours."""
    middle = pd.Timestamp(t_utc) - pd.Timedelta(seconds=seconds / 2.0)
    key = (int(middle.timestamp() // 3600), zone)
    if key not in _LOCAL_HOURS:
        if len(_LOCAL_HOURS) > 1000:
            _LOCAL_HOURS.clear()
        local = middle.tz_convert(zone)
        _LOCAL_HOURS[key] = (local.date(), local.hour)
    return _LOCAL_HOURS[key]


# ═══════════════════════════════════════════════════════════════════════════
# Energy today
# ═══════════════════════════════════════════════════════════════════════════

class EnergyToday:
    """The energy since local midnight, in MWh. add() every simulated step.

    Power flows (MW) are integrated: energy += power x seconds / 3600.
    Steam dumped and energy not delivered are running totals the equipment keeps
    itself; we add how much each grew since the last step.
    """

    def __init__(self, zone: str):
        self.zone = zone
        self.day = None
        self.mwh = dict.fromkeys(ENERGY_NAMES, 0.0)
        self._totals = None                       # (dumped MWh, not delivered MWh) at the last step

    def add(self, t_utc, seconds: float, nuclear_mw: float, solar_mw: float, battery_mw: float,
            curtailed_mw: float, dumped_mwh_total: float, unserved_mwh_total: float):
        day, _ = step_hour(t_utc, seconds, self.zone)
        if day != self.day:                       # a new day: start counting from zero
            self.day = day
            self.mwh = dict.fromkeys(ENERGY_NAMES, 0.0)
        hours = seconds / 3600.0
        m = self.mwh
        m["nuclear"] += nuclear_mw * hours
        m["solar"] += solar_mw * hours
        m["battery_out"] += max(battery_mw, 0.0) * hours            # + = discharging into the grid
        m["battery_in"] += max(-battery_mw, 0.0) * hours
        m["curtailed"] += curtailed_mw * hours
        if self._totals is not None:
            m["steam_dumped"] += max(dumped_mwh_total - self._totals[0], 0.0)
            m["not_delivered"] += max(unserved_mwh_total - self._totals[1], 0.0)
        self._totals = (dumped_mwh_total, unserved_mwh_total)


# ═══════════════════════════════════════════════════════════════════════════
# The brain's forecast against what happened
# ═══════════════════════════════════════════════════════════════════════════

@dataclass(frozen=True)
class ForecastReport:
    forecast_peak_mw: float          # today's forecast peak need
    forecast_mwh: float              # today's forecast need, summed over 24 h
    hours_done: int                  # whole hours already measured today
    mae_mw: float | None             # mean absolute error over those hours (None before the first)
    bias_mw: float | None            # mean (actual - forecast): + = the forecast was too low
    now_forecast_mw: float           # this hour's forecast
    now_actual_mw: float | None      # this hour's average need so far


class ForecastCheck:
    """The need the meters show, averaged per local hour of today (MW).

    "Need" is what the brain forecasts: the town's net draw (demand minus rooftop
    solar) plus any solar it curtailed, i.e. what nuclear and storage must cover
    (the same definition as the brain's measured need).
    """

    def __init__(self, zone: str):
        self.zone = zone
        self.day = None
        self.sums = np.zeros(24)
        self.seconds = np.zeros(24)

    def add(self, t_utc, seconds: float, need_mw: float):
        day, hour = step_hour(t_utc, seconds, self.zone)
        if day != self.day:
            self.day = day
            self.sums[:], self.seconds[:] = 0.0, 0.0
        self.sums[hour] += need_mw * seconds
        self.seconds[hour] += seconds

    def report(self, plan, t_utc) -> ForecastReport | None:
        """None if there is no plan for today yet."""
        local = pd.Timestamp(t_utc).tz_convert(self.zone)
        if plan is None or plan.issue_utc.tz_convert(self.zone).date() != local.date():
            return None
        forecast = np.asarray(plan.need_mw, dtype=float)[:24]
        done = [h for h in range(min(local.hour, len(forecast))) if self.seconds[h] > 0]
        if done:
            actual = self.sums[done] / self.seconds[done]
            errors = actual - forecast[done]
            mae, bias = float(np.mean(np.abs(errors))), float(np.mean(errors))
        else:
            mae = bias = None
        h = min(local.hour, len(forecast) - 1)
        now_actual = float(self.sums[h] / self.seconds[h]) if self.seconds[h] > 0 else None
        return ForecastReport(float(forecast.max()), float(forecast.sum()), len(done), mae, bias,
                              float(forecast[h]), now_actual)


# ═══════════════════════════════════════════════════════════════════════════
# The plan
# ═══════════════════════════════════════════════════════════════════════════

@dataclass(frozen=True)
class PlanReport:
    modules_today: int               # what the planner chose at 00:00
    modules_total: int
    modules_online: int              # running, loading or unloading right now
    band_now: tuple                  # (bottom, top) of the battery's band now (fractions)
    top_target: float                # the highest bottom of the band today (charge before the peak)
    top_target_hour: int             # the local hour it is reached
    next_change: str                 # the next planned change, in words


def plan_report(plan, status, t_utc, zone: str) -> PlanReport | None:
    """The brain's plan for today, in numbers (None before the first plan)."""
    if plan is None or status is None:
        return None
    local = pd.Timestamp(t_utc).tz_convert(zone)
    _, _, _, low_now, high_now = plan.at(t_utc)
    low = np.asarray(plan.soc_target, dtype=float)
    high = low if plan.soc_high is None else np.asarray(plan.soc_high, dtype=float)
    top_hour = int(np.argmax(low))
    online = sum(m.state in ("running", "loading", "unloading") for m in status.modules)
    hour = min(local.hour, len(low) - 1)
    change = "00:00: the next day plan (tomorrow's forecast arrives then)"
    for h in range(hour + 1, len(low)):
        # ASSUMPTION: a change smaller than half a percentage point is just the band's straight line.
        if abs(low[h] - low[hour]) > 0.005 or abs(high[h] - high[hour]) > 0.005:
            change = f"{h:02d}:00: battery band {low[h]:.0%}-{high[h]:.0%}"
            break
    return PlanReport(int(plan.modules), len(status.modules), online, (low_now, high_now),
                      float(low[top_hour]), top_hour, change)
