"""The app's live grid: the city, the equipment and the brain, one second at a time.

Every simulated second (the same loop as grid_assets/world.py):

  1. CITY     each area's demand and each tile's rooftop solar (city_signal)
  2. PHYSICS  the equipment moves in its 0.1 s sub-steps (grid_assets)
  3. BRAIN    the meters and the equipment's status go to the grid brain; the
              Command it returns is applied for the next second

The app calls advance(now) once per frame. At 60x that is 60 brain seconds per
real second. If one frame can't do them all within its budget (a high speed on
a slow laptop), advance stops early and says so: the app then holds the clock
where the grid is ("brain-limited speed") instead of skipping physics.

A jump of the clock (RESET, a mode change, a date picker) starts the grid afresh
at the new moment: the brain plans that day, the equipment starts in step with it.

It also keeps the last 24 simulated hours, one point a minute, for the Graphs tab.
Engine side: never imports Pygame. The wiring: it imports both the world and the
brain, and passes only grid_interface messages between them.
"""

from __future__ import annotations

import time
from collections import deque

import numpy as np
import pandas as pd

from smart_grid.control_room.city_signal import CitySignal
from smart_grid.core.grid_interface import Command

SECOND = pd.Timedelta(seconds=1)

# The Graphs tab's series, one value per simulated minute.
SERIES = ("hz", "hz_low", "hz_high", "nuclear", "solar", "battery", "flywheels", "backup", "demand", "data_center",
          "soc", "speed_lead", "speed_reserve_1", "speed_reserve_2")


class History:
    """The last `hours` simulated hours, one point per minute (the minute's average;
    the frequency also keeps the minute's lowest and highest)."""

    def __init__(self, hours: float):
        n = int(hours * 60)
        self.times = deque(maxlen=n)
        self.series = {name: deque(maxlen=n) for name in SERIES}
        self._minute = None
        self._sums, self._count, self._low, self._high = {}, 0, np.inf, -np.inf

    def clear(self):
        self.times.clear()
        for values in self.series.values():
            values.clear()
        self._minute, self._sums, self._count = None, {}, 0

    def add(self, t: pd.Timestamp, values: dict):
        minute = t.floor("min")
        if self._minute is not None and minute != self._minute and self._count:
            self.times.append(self._minute)
            for name in SERIES:
                if name == "hz_low":
                    self.series[name].append(self._low)
                elif name == "hz_high":
                    self.series[name].append(self._high)
                else:
                    self.series[name].append(self._sums.get(name, 0.0) / self._count)
            self._sums, self._count, self._low, self._high = {}, 0, np.inf, -np.inf
        self._minute = minute
        for name, value in values.items():
            self._sums[name] = self._sums.get(name, 0.0) + value
        self._count += 1
        self._low, self._high = min(self._low, values["hz"]), max(self._high, values["hz"])

    def __len__(self):
        return len(self.times)


class LiveGrid:
    """The city + the equipment + the brain, kept in step with the app's clock.

    engine        the VirtualCityEngine (REPLAY or LIVE)
    data_for(t)   the brain's data at moment t (brain_feed: replay_data or LiveFeed.update)
    sheets        config/grid.yaml (default: load it)
    brain_config  config/brain.yaml (default: load it)
    """

    def __init__(self, engine, data_for, sheets: dict | None = None, brain_config: dict | None = None):
        from smart_grid.grid_assets.datasheets import load_datasheets
        from smart_grid.grid_brain.brain_data import load_brain_config

        self.engine = engine
        self.data_for = data_for
        self.sheets = sheets or load_datasheets()
        self.brain_config = brain_config or load_brain_config()
        app = self.sheets["app"]
        self.budget_fraction = float(app["brain_budget_fraction"])
        self.restart_after = pd.Timedelta(hours=float(app["restart_after_jump_h"]))
        self.history = History(float(app["history_hours"]))
        self.t = None                    # the grid's own clock (UTC): the last second simulated
        self.brain = self.equipment = None
        self.meters = self.status = None
        self.command = Command()
        self.flows = {}
        self.brain_limited = False
        self._reactor_past = deque(maxlen=61)        # (second, reactor MW): for the ramp rate
        self._data_hour = None

    # ═══════════════════════════════════════════════════════════════════
    # Start (or start again) at a moment
    # ═══════════════════════════════════════════════════════════════════

    def restart(self, t_utc):
        """A fresh grid at `t_utc`: the brain plans the day, the equipment starts in step with it."""
        from smart_grid.grid_assets.grid import GridEquipment
        from smart_grid.grid_brain.brain_data import load_grid_datasheets
        from smart_grid.grid_brain.control_algorithm import GridBrain

        t = pd.Timestamp(t_utc).tz_convert("UTC").floor("s")
        zone = self.brain_config["site"]["timezone"]
        self.signal = CitySignal(self.engine, self.sheets["meters"])
        self.brain = GridBrain(self.brain_config, load_grid_datasheets(), data=self.data_for(t))
        self._data_hour = t.floor("h")
        demand, solar = self.signal.at(t)
        need_kw = sum(demand.values()) - sum(solar.values())
        self.brain.measured_need_kw = need_kw
        plan = self.brain.plan_day(t.tz_convert(zone).normalize().tz_convert("UTC"))
        low, high = plan.at(t)[3:5]
        soc = float(np.clip(self.sheets["battery"]["initial_soc"], low, high))
        # WHY the plan's module count: the planner decided it a day ahead (a start takes hours).
        self.equipment = GridEquipment(self.sheets, nuclear_mw=need_kw / 1000.0, battery_soc=soc,
                                       nuclear_modules=plan.modules)
        self.t = t
        self.meters, self.status = self.equipment.meter_reading(t), self.equipment.status(t)
        self.command = Command()
        self.history.clear()
        self._reactor_past.clear()
        self._measure(demand)

    # ═══════════════════════════════════════════════════════════════════
    # Keep up with the app's clock
    # ═══════════════════════════════════════════════════════════════════

    def advance(self, to_utc, frame_seconds: float | None = None) -> bool:
        """Simulate every second up to `to_utc`. frame_seconds: the frame's length;
        the grid may use brain_budget_fraction of it. Returns True if it caught up
        (False = brain-limited: the app should hold its clock at self.t)."""
        target = pd.Timestamp(to_utc).tz_convert("UTC")
        if self.t is None or target < self.t - SECOND or target - self.t > self.restart_after:
            self.restart(target)
            return True
        budget = None if frame_seconds is None else self.budget_fraction * frame_seconds
        started = time.perf_counter()
        while self.t + SECOND <= target:
            self._second()
            if budget is not None and time.perf_counter() - started > budget:
                self.brain_limited = self.t + SECOND <= target
                return not self.brain_limited
        self.brain_limited = False
        return True

    def _second(self):
        """One simulated second: city -> physics -> meters -> brain -> command."""
        demand, solar = self.signal.at(self.t)
        for _ in range(max(1, round(1.0 / self.equipment.dt))):
            self.equipment.substep(demand, solar)
        self.t = self.t + SECOND
        if self.t.floor("h") != self._data_hour:                 # LIVE: one more hour of meters for the brain
            self._data_hour = self.t.floor("h")
            self.brain._data = self.data_for(self.t)
        self.meters, self.status = self.equipment.meter_reading(self.t), self.equipment.status(self.t)
        self.command = self.brain.step(self.meters, self.status)
        self.equipment.apply(self.command)
        self._measure(demand)

    # ═══════════════════════════════════════════════════════════════════
    # What the screens show
    # ═══════════════════════════════════════════════════════════════════

    def _measure(self, demand: dict):
        """This second's flows (MW) and a point for the graphs."""
        st, meters = self.status, self.meters
        solar = meters.rooftop_solar_kw / 1000.0
        backup = sum(demand.get(area, 0.0) for area, on in st.on_backup.items() if on) / 1000.0
        self.flows = {
            "nuclear": st.nuclear_mw, "solar": solar, "battery": st.battery_mw,
            "flywheels": sum(bank.power_mw for bank in st.flywheels), "backup": backup,
            "demand": sum(meters.area_kw.values()) / 1000.0 + solar,
            "data_center": meters.area_kw.get("data_center", 0.0) / 1000.0,
            "imbalance": self.equipment.imbalance_mw,
        }
        self._reactor_past.append((self.t, self.equipment.plant.reactor_mw))
        point = {name: self.flows[name] for name in ("nuclear", "solar", "battery", "flywheels", "backup", "demand",
                                                      "data_center")}
        point.update(hz=st.frequency_hz, hz_low=st.frequency_hz, hz_high=st.frequency_hz, soc=st.battery_soc)
        for bank in st.flywheels:
            point[f"speed_{bank.name}"] = bank.speed
        self.history.add(self.t, point)

    @property
    def sources_mw(self) -> float:
        """Everything feeding the grid now (backup generators feed only their own building)."""
        f = self.flows
        return f["nuclear"] + f["solar"] + f["battery"] + f["flywheels"]

    @property
    def ramp_mw_per_min(self) -> float:
        """How fast the reactors themselves move (over the last minute)."""
        if len(self._reactor_past) < 2:
            return 0.0
        (t0, mw0), (t1, mw1) = self._reactor_past[0], self._reactor_past[-1]
        seconds = (t1 - t0).total_seconds()
        return 0.0 if seconds <= 0 else (mw1 - mw0) / seconds * 60.0

    @property
    def brain_mode(self) -> str:
        return self.command.brain_mode or "normal"

    @property
    def battery_mode(self) -> str:
        return self.command.battery_mode or "resting"

    def decisions(self, n: int = 5) -> list[str]:
        """The brain's last n decisions, newest last."""
        return list(self.brain.log[-n:]) if self.brain is not None else []

    def bank_state(self, name: str) -> str:
        """A flywheel bank's status in words: normal / warning / resting."""
        bank = next(b for b in self.status.flywheels if b.name == name)
        if name in self.brain.resting:
            return "resting"
        return "warning" if bank.warning else "normal"
