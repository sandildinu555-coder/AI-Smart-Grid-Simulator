"""The WHAT-IF: "what would the last 24 hours have looked like with other weather?" (Stage 7B)

The REAL simulation (the City tab, the Control Panel, the brain log) is never
touched. A what-if is a COPY of the world plus a COPY of the brain:

  1. START   from the live grid's snapshot taken ~24 h ago (equipment, brain,
             meters, today's counters: deep copies)
  2. WEATHER a copy of the city engine with its own overrides, from that moment on:
               temperature   the chosen value for the CURRENT hour; every hour is
                             shifted by the same difference, so nights stay
                             cooler than afternoons
               clouds, rain, snow, wind   held at the chosen values
             Only the sliders that were moved become overrides.
  3. CATCH UP re-run the hours up to now in 30 s steps (bridge/settings/grid.yaml
             app.what_if_step_s): the brain decides every 30 s, the physics takes
             the fast loop's settled value (GridEquipment.coarse_step). ~5 s.
  4. FOLLOW  then keep running forward with the real clock.

The brain keeps its REAL day plan and data. WHY: the day-ahead forecast was
issued before this weather happened; the what-if weather is a surprise it did
not see, so it is the second-by-second dispatcher that reacts (the battery
first, then the reactor follows the forecast miss). Its data is only read:
LIVE's feed is never asked to update (that would rebuild the real brain's meter
log), the copy reads whatever the real brain has.

It looks like a LiveGrid to the Graphs tab (history, sheets, brain_config, ...).
Engine side: never imports Pygame.
"""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass

import pandas as pd

from bridge.control_room.live_grid import SERIES, History, LiveGrid

WEATHER_NAMES = ("temperature_c", "cloud_pct", "wind_m_s", "rain_mm_h", "snow_cm_h")


@dataclass(frozen=True)
class WhatIfWeather:
    """The chosen weather. None = not changed (the real weather stays).

    temperature_c  the temperature for the CURRENT hour (C)
    real_temperature_c   the real temperature it replaces (what the window showed); the
                   difference is added to every hour. None = the engine's value this hour
    cloud_pct      cloud cover held (%)
    wind_m_s       wind held (m/s)
    rain_mm_h      rain held (mm/h)
    snow_cm_h      snowfall held (cm of snow per hour)
    """
    temperature_c: float | None = None
    cloud_pct: float | None = None
    wind_m_s: float | None = None
    rain_mm_h: float | None = None
    snow_cm_h: float | None = None
    real_temperature_c: float | None = None

    @property
    def changed(self) -> bool:
        return any(getattr(self, name) is not None for name in WEATHER_NAMES)

    def describe(self) -> str:
        """'clouds 80 %, temp +8.0 °C, snow 2.0 cm/h' (only what changed)."""
        parts = []
        if self.cloud_pct is not None:
            parts.append(f"clouds {self.cloud_pct:.0f} %")
        if self.temperature_c is not None:
            if self.real_temperature_c is None:
                parts.append(f"temp {self.temperature_c:.1f} °C")
            else:
                parts.append(f"temp {self.temperature_c - self.real_temperature_c:+.1f} °C")
        if self.rain_mm_h is not None:
            parts.append(f"rain {self.rain_mm_h:.1f} mm/h")
        if self.snow_cm_h is not None:
            parts.append(f"snow {self.snow_cm_h:.1f} cm/h")
        if self.wind_m_s is not None:
            parts.append(f"wind {self.wind_m_s:.1f} m/s")
        return ", ".join(parts) if parts else "no change"


def engine_copy(engine):
    """A copy of the city engine that shares its big READ-ONLY parts (the dataset, the
    demand model, the weather generator, the solar fleet) but has its OWN overrides
    and cache. WHY: setting an override on the copy must never reach the real city.
    The demand model is loaded on the real engine first (it is only ever read), so
    every copy shares one instead of each loading its own (~3 s)."""
    engine.demand_model                       # load it once (a no-op after the first time)
    twin = copy.copy(engine)
    twin.overrides, twin.override_since, twin._cache = {}, {}, {}
    return twin


class WhatIfGrid(LiveGrid):
    """A copy of the live grid, re-run with other weather.

    real      the live grid (only READ: its snapshots, its brain's data, its datasheets)
    weather   a WhatIfWeather
    now_utc   the real clock now: the what-if covers [about now - 24 h, now] and then follows
    """

    def __init__(self, real: LiveGrid, weather: WhatIfWeather, now_utc):
        now = pd.Timestamp(now_utc).tz_convert("UTC")
        hours = float(real.sheets["app"]["history_hours"])
        snap = real.snapshot_from(now - pd.Timedelta(hours=hours))
        if snap is None:
            raise ValueError("the live grid has no snapshot yet")
        engine = engine_copy(real.engine)
        super().__init__(engine, self._data_now, sheets=real.sheets, brain_config=real.brain_config)
        self.real, self.chosen = real, weather       # chosen: WHY not .weather: LiveGrid uses that for this second's weather
        self.real_restarts = real.restarts
        self.step_s = float(real.sheets["app"]["what_if_step_s"])
        self.budget_fraction = float(real.sheets["app"]["what_if_budget_fraction"])

        # ═══ 1. START: fresh copies of the snapshot (the saved ones stay clean for the next what-if) ═══
        memo = {id(real.engine): engine}
        data = snap.brain._data
        if data is not None:
            memo[id(data)] = data
            memo.update({id(table): table for table in data.values()})
        self.equipment, self.brain, self.signal, self.energy, self.forecast_check = copy.deepcopy(
            (snap.equipment, snap.brain, snap.signal, snap.energy, snap.forecast_check), memo)
        self.signal.engine = engine
        self.signal._hours = {}
        self.t = self.start = snap.t
        self.meters, self.status = self.equipment.meter_reading(self.t), self.equipment.status(self.t)

        # ═══ 2. WEATHER: overrides on the COPY of the engine, from the hour BEFORE the snapshot ═══
        # WHY the hour before: between hours the city follows a straight line through the hours'
        # middles, so the copy's first half hour also reads the previous hour. Held weather must
        # be there from the copy's very first second.
        since = snap.t.floor("h") - pd.Timedelta(hours=1)
        if weather.temperature_c is not None:
            real_now = weather.real_temperature_c
            if real_now is None:
                real_now = float(real.engine.state_at(now).weather["temp_c"])
            engine.set_override("temperature_offset", weather.temperature_c - real_now, since_utc=since)
        for name, value in (("cloud", weather.cloud_pct), ("wind", weather.wind_m_s), ("rain", weather.rain_mm_h),
                            ("snow", weather.snow_cm_h)):
            if value is not None:
                engine.set_override(name, float(value), since_utc=since)

        # The graphs before the snapshot are the real ones (the two worlds were the same then).
        for t, *values in zip(real.history.times, *(real.history.series[n] for n in SERIES)):
            if t < snap.t.floor("min"):
                self.history.times.append(t)
                for name, value in zip(SERIES, values):
                    self.history.series[name].append(value)
        self.target = now
        self.caught_up = False

    def _data_now(self, t=None):
        """The brain's data: whatever the REAL brain has now (read only, never updated)."""
        return self.real.brain._data

    # ═══════════════════════════════════════════════════════════════════
    # Run: catch up, then follow the real clock
    # ═══════════════════════════════════════════════════════════════════

    @property
    def progress(self) -> float:
        """0..1: how far the catch-up has got."""
        span = (self.target - self.start).total_seconds()
        return 1.0 if span <= 0 else min(1.0, (self.t - self.start).total_seconds() / span)

    @property
    def stale(self) -> bool:
        """The real grid started afresh (a mode change, RESET, a jump): this copy no longer belongs to it."""
        return self.real.restarts != self.real_restarts

    def advance(self, to_utc, frame_seconds: float | None = None) -> bool:
        """Run 30 s steps up to `to_utc` (the real grid's clock) within a share of the frame.
        Returns True once it has caught up."""
        self.target = max(self.target, pd.Timestamp(to_utc).tz_convert("UTC"))
        step = pd.Timedelta(seconds=self.step_s)
        budget = None if frame_seconds is None else self.budget_fraction * frame_seconds
        started = time.perf_counter()
        while self.t + step <= self.target:
            self._step(step)
            if budget is not None and time.perf_counter() - started > budget:
                break
        self.caught_up = self.caught_up or self.t + step > self.target
        return self.t + step > self.target

    def _step(self, step: pd.Timedelta):
        """One 30 s step: city -> settled physics -> meters -> brain -> command."""
        dt = self.step_s
        # WHY the step's middle: the city's values are straight lines, so the middle is the step's average.
        demand, solar = self.signal.at(self.t + step / 2, step_s=dt)
        self.equipment.coarse_step(dt, demand, solar)
        self.t = self.t + step
        if self.t.floor("h") != self._data_hour:
            self._data_hour = self.t.floor("h")
            self.brain._data = self._data_now()
        self.meters, self.status = self.equipment.meter_reading(self.t), self.equipment.status(self.t)
        self.command = self.brain.step(self.meters, self.status)
        self.equipment.apply(self.command)
        self._measure(demand, seconds=dt)

    def _take_snapshot(self):
        """A what-if keeps no snapshots of its own."""

    def restart(self, t_utc):
        raise RuntimeError("a what-if never restarts: make a new one from the live grid")
