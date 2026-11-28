"""The nuclear plant (world side): two small modular reactors that follow the brain within their limits.

The brain can only REQUEST things: a total electric output (MW) and, once a day,
how many modules should run. This file decides what is physically possible.
Every number is in bridge/settings/grid.yaml, nuclear_plant: (one module's datasheet).

ONE MODULE (ReactorModule) changes its electric output in five ways:

  1. RAMP      the reactor's own power moves at most 5 % of ITS rating per
               minute, and stays between 50 % (minimum stable power) and 100 %.
  2. STEP      the turbine valves can borrow stored steam for a quick step of
               up to 10 % of its rating (time constant ~5 s). It is a loan: the
               reactor ramps behind it, and as it catches up the loan shrinks
               back to zero, ready for the next step.
  3. BYPASS    for fast CUTS bigger than a step, steam is dumped to the
               condenser (up to 40 % of its rating, in ~2 s). The reactor keeps
               making the heat and ramps down behind it; the dumped steam is
               wasted energy, and it is counted.
  4. OVERSPEED the turbine's own governor: above 60.036 Hz it closes its
               valves, -100 % of its rating per +3 Hz (5 % droop). It only ever
               lowers output: protection, not the brain's control.
  5. TRIP      protection takes the module off the grid at once (output 0). A
               tripped module stays off: a restart takes hours.

    electric output = reactor + step loan - bypass - governor cut,
                      never below 0, never above its rating

A module also has a LIFE CYCLE, because starting or stopping one takes hours:

    standby --start--> starting (start_hours) --> loading (0 -> floor at the ramp)
            --> running (follows its share of the setpoint)
    running --stop--> unloading (floor -> 0 at the ramp) --> standby
    any synchronised state --trip--> tripped (stays off)

Each synchronised module's turbine-generator gives the grid INERTIA (H = 4 s on
its own rating): spinning mass that resists every change in frequency.

THE PLANT (NuclearPlant) shares the brain's total setpoint equally between the
RUNNING modules (loading and unloading modules follow their own ramp; the
running ones make up the rest).
World side: the grid brain never imports this file.
"""

from __future__ import annotations

from dream_city.power_equipment.datasheet_reader import clamp, follow

OVERSPEED_TIME_CONSTANT_S = 0.3     # ASSUMPTION: a governor closes its valves within a fraction of a second

# A module's life cycle.
STANDBY, STARTING, LOADING, RUNNING, UNLOADING, TRIPPED = (
    "standby", "starting", "loading", "running", "unloading", "tripped")
SYNCHRONISED = (LOADING, RUNNING, UNLOADING)      # connected to the grid: spinning in step with it
COMMITTED = (STARTING, LOADING, RUNNING)          # counted as "running tomorrow" by the planner


# ═══════════════════════════════════════════════════════════════════════════
# ONE MODULE
# ═══════════════════════════════════════════════════════════════════════════

class ReactorModule:
    """One small modular reactor and its turbine-generator.

    name        e.g. "module_1"
    sheet       bridge/settings/grid.yaml nuclear_plant: (one module's datasheet)
    initial_mw  where it starts if running (the reactor and the setpoint)
    state       RUNNING (default) or STANDBY
    """

    def __init__(self, name: str, sheet: dict, initial_mw: float = 0.0, state: str = RUNNING):
        self.name = name
        self.rated_mw = float(sheet["module_rated_mw"])
        self.min_mw = self.rated_mw * float(sheet["min_fraction"])
        self.ramp_mw_s = self.rated_mw * float(sheet["ramp_fraction_per_min"]) / 60.0
        self.step_mw = self.rated_mw * float(sheet["step_fraction"])
        self.bypass_max_mw = self.rated_mw * float(sheet["bypass_fraction"])
        self.step_tau = float(sheet["step_time_constant_s"])
        self.bypass_tau = float(sheet["bypass_time_constant_s"])
        self.droop = float(sheet["overspeed_droop"])
        self.nominal_hz = 60.0          # set by the plant's step; the what-if's settled governor reads it
        self.deadband_hz = float(sheet["overspeed_deadband_hz"])
        self.h_s = float(sheet["inertia_h_s"])
        self.start_s = float(sheet["start_hours"]) * 3600.0

        self.state = state
        running = state == RUNNING
        self.reactor_mw = clamp(initial_mw, self.min_mw, self.rated_mw) if running else 0.0
        self.setpoint_mw = clamp(initial_mw, self.lowest_setpoint_mw, self.rated_mw) if running else 0.0
        self.loan_mw = 0.0             # the quick step, borrowed from stored steam
        self.bypass_mw = 0.0           # steam dumped to the condenser
        self.governor_mw = 0.0         # the over-speed governor's cut
        self.output_mw = self.reactor_mw
        self.start_left_s = 0.0        # while STARTING: seconds until it synchronises
        # Counters for the scorecard.
        self.dumped_mwh = 0.0          # steam wasted: bypass + governor cuts + valves held below the reactor
        self.ramped_mw = 0.0           # how far the reactor moved, in total (MW up + MW down)

    # ------------------------------------------------------------------ what can be asked

    @property
    def lowest_setpoint_mw(self) -> float:
        """The lowest output it can hold: the reactor at its minimum with the bypass wide open."""
        return max(self.min_mw - self.bypass_max_mw, 0.0)

    @property
    def synchronised(self) -> bool:
        return self.state in SYNCHRONISED

    @property
    def tripped(self) -> bool:
        return self.state == TRIPPED

    def start(self):
        """From standby: synchronise in start_hours, then load up to the floor."""
        if self.state == STANDBY:
            self.state, self.start_left_s = STARTING, self.start_s

    def stop(self):
        """Unload from wherever it is down to 0, then wait in standby. A module still
        STARTING just goes back to standby."""
        if self.state == STARTING:
            self.state = STANDBY
        elif self.state in (LOADING, RUNNING):
            self.state = UNLOADING
            self.loan_mw = 0.0

    def trip(self):
        """Protection: off the grid at once. A tripped module stays off, and it has
        no setpoint any more (requests are ignored until a restart, hours away)."""
        self.state = TRIPPED
        self.reactor_mw = self.loan_mw = self.bypass_mw = self.governor_mw = 0.0
        self.output_mw = self.setpoint_mw = 0.0

    @property
    def inertia_mws(self) -> float:
        """Its stored rotating energy as H x rating (MW s), only while synchronised."""
        return self.h_s * self.rated_mw if self.synchronised else 0.0

    # ------------------------------------------------------------------ one physics sub-step

    def step(self, dt: float, frequency_hz: float, nominal_hz: float = 60.0) -> float:
        """Move dt seconds; returns the electric output (MW)."""
        self.nominal_hz = nominal_hz
        if self.state in (STANDBY, TRIPPED):
            self.output_mw = 0.0
            return 0.0
        if self.state == STARTING:
            self.start_left_s -= dt
            if self.start_left_s <= 0:
                self.state, self.reactor_mw = LOADING, 0.0      # synchronised at 0 MW
            self.output_mw = 0.0
            return 0.0
        if self.state in (LOADING, UNLOADING):
            # ═══ LOADING / UNLOADING: the reactor ramps between 0 and its floor ═══
            target = self.min_mw if self.state == LOADING else 0.0
            move = clamp(target - self.reactor_mw, -self.ramp_mw_s * dt, self.ramp_mw_s * dt)
            self.reactor_mw += move
            self.ramped_mw += abs(move)
            if self.state == LOADING and self.reactor_mw >= self.min_mw - 1e-9:
                self.state, self.setpoint_mw = RUNNING, self.min_mw
            elif self.state == UNLOADING and self.reactor_mw <= 1e-9:
                self.state, self.reactor_mw = STANDBY, 0.0
        else:
            # ═══ 1. RAMP: the reactor itself, slowly, inside [min, rated] ═══
            target = clamp(self.setpoint_mw, self.min_mw, self.rated_mw)
            move = clamp(target - self.reactor_mw, -self.ramp_mw_s * dt, self.ramp_mw_s * dt)
            self.reactor_mw += move
            self.ramped_mw += abs(move)

        # ═══ 2-3. STEP and BYPASS: the turbine covers the gap to the setpoint quickly ═══
        # WHY the loan shrinks by itself: as the reactor ramps toward the setpoint,
        # the gap (and so the loan target) goes to zero. Only a RUNNING module follows a setpoint.
        gap = self.setpoint_mw - self.reactor_mw if self.state == RUNNING else 0.0
        loan_target = clamp(gap, -self.step_mw, self.step_mw)
        bypass_target = clamp(-gap - self.step_mw, 0.0, self.bypass_max_mw)   # only a cut bigger than a step
        self.loan_mw = clamp(follow(self.loan_mw, loan_target, dt, self.step_tau), -self.step_mw, self.step_mw)
        self.bypass_mw = clamp(follow(self.bypass_mw, bypass_target, dt, self.bypass_tau), 0.0, self.bypass_max_mw)

        # ═══ 4. OVERSPEED: the turbine protects itself when the frequency runs high ═══
        excess_hz = frequency_hz - nominal_hz - self.deadband_hz
        cut_target = clamp(excess_hz / nominal_hz / self.droop * self.rated_mw, 0.0, self.rated_mw) if excess_hz > 0 else 0.0
        self.governor_mw = follow(self.governor_mw, cut_target, dt, OVERSPEED_TIME_CONSTANT_S)

        raw = self.reactor_mw + self.loan_mw - self.bypass_mw - self.governor_mw
        self.output_mw = clamp(raw, 0.0, self.rated_mw)
        # WHY a negative loan counts as dumped steam too: the reactor at its floor makes the
        # heat anyway; valves held part-closed for hours waste it exactly like the bypass.
        self.dumped_mwh += (self.bypass_mw + self.governor_mw + max(-self.loan_mw, 0.0)) * dt / 3600.0
        return self.output_mw


    # ------------------------------------------------------------------ the what-if's long steps

    def overspeed_cut_mw(self, df_hz: float) -> float:
        """The over-speed governor's SETTLED cut (MW) at a frequency error df_hz: the same
        droop rule as in step(), without the 0.3 s lag (a long step outlasts it)."""
        if self.state not in SYNCHRONISED:
            return 0.0
        excess_hz = df_hz - self.deadband_hz
        if excess_hz <= 0:
            return 0.0
        cut = clamp(excess_hz / self.nominal_hz / self.droop * self.rated_mw, 0.0, self.rated_mw)
        return min(cut, self.output_mw)                 # it can't cut more than it is making

    def settle_governor(self, df_hz: float, dt: float):
        """After a long step taken at nominal frequency: apply the governor's settled cut."""
        cut = self.overspeed_cut_mw(df_hz)
        self.governor_mw = cut
        self.output_mw -= cut
        self.dumped_mwh += cut * dt / 3600.0


# ═══════════════════════════════════════════════════════════════════════════
# THE PLANT: the modules together
# ═══════════════════════════════════════════════════════════════════════════

class NuclearPlant:
    """Every module of the plant, sharing one setpoint.

    sheet       bridge/settings/grid.yaml nuclear_plant: (modules + one module's datasheet)
    initial_mw  the plant's starting output (shared by the running modules)
    running     how many modules run at the start (default: as few as can carry initial_mw)
    """

    def __init__(self, sheet: dict, initial_mw: float, running: int | None = None):
        n = int(sheet["modules"])
        rated = float(sheet["module_rated_mw"])
        if running is None:
            running = int(clamp(-(-initial_mw // rated), 1, n))      # ceil(initial / one module), 1..n
        running = int(clamp(running, 1, n))
        share = initial_mw / running
        self.modules = [ReactorModule(f"module_{i + 1}", sheet, share, RUNNING if i < running else STANDBY)
                        for i in range(n)]
        self.module_rated_mw = rated
        self.rated_mw = rated * n                      # installed: the swing equation's base
        self.setpoint_mw = self.output_mw = sum(m.output_mw for m in self.modules)
        self.target_modules = running                  # what the planner last asked for

    # ------------------------------------------------------------------ what the brain can ask

    def set_modules(self, count: int):
        """The daily planner: run `count` modules. Starts standby modules (the lowest
        number first) or stops running ones (the highest number first). Takes hours."""
        available = [m for m in self.modules if not m.tripped]
        count = int(clamp(count, 0, len(available)))
        self.target_modules = count
        committed = [m for m in available if m.state in COMMITTED]
        for module in available:
            if len(committed) >= count:
                break
            if module.state == STANDBY:
                module.start()
                committed.append(module)
        for module in reversed(committed):
            if len([m for m in available if m.state in COMMITTED]) <= count:
                break
            module.stop()

    def request(self, setpoint_mw: float) -> float:
        """The brain asks for a total electric output. Clipped to what the running
        modules can ever hold (plus what loading/unloading modules make); returns it."""
        low, high = self.setpoint_range_mw
        self.setpoint_mw = clamp(float(setpoint_mw), low, high)
        return self.setpoint_mw

    @property
    def setpoint_range_mw(self) -> tuple[float, float]:
        """(lowest, highest) total it can hold right now."""
        fixed = sum(m.output_mw for m in self.modules if m.state in (LOADING, UNLOADING))
        running = self.running
        return (fixed + sum(m.lowest_setpoint_mw for m in running), fixed + sum(m.rated_mw for m in running))

    def trip(self, module: str | None = None):
        """Protection trips one module (by name) or, with None, every synchronised module."""
        for m in self.modules:
            if (module is None and m.state not in (STANDBY, TRIPPED)) or m.name == module:
                m.trip()
        if self.tripped:
            self.setpoint_mw = 0.0

    # ------------------------------------------------------------------ what it is doing

    @property
    def running(self) -> list[ReactorModule]:
        return [m for m in self.modules if m.state == RUNNING]

    @property
    def synchronised(self) -> list[ReactorModule]:
        return [m for m in self.modules if m.synchronised]

    @property
    def tripped(self) -> bool:
        """The whole plant is out: a module has tripped and none is left on the grid."""
        return any(m.tripped for m in self.modules) and not self.synchronised

    @property
    def online_rated_mw(self) -> float:
        """The most the plant can make now: the running modules' ratings (+ loading/unloading ones' output)."""
        return self.setpoint_range_mw[1]

    @property
    def min_mw(self) -> float:
        """The running modules' floors together."""
        return sum(m.min_mw for m in self.running)

    @property
    def reactor_mw(self) -> float:
        return sum(m.reactor_mw for m in self.modules)

    @property
    def bypass_mw(self) -> float:
        return sum(m.bypass_mw for m in self.modules)

    @property
    def governor_mw(self) -> float:
        return sum(m.governor_mw for m in self.modules)

    @property
    def loan_mw(self) -> float:
        return sum(m.loan_mw for m in self.modules)

    @property
    def inertia_mws(self) -> float:
        return sum(m.inertia_mws for m in self.modules)

    @property
    def dumped_mwh(self) -> float:
        return sum(m.dumped_mwh for m in self.modules)

    @property
    def ramped_mw(self) -> float:
        return sum(m.ramped_mw for m in self.modules)

    def module(self, name: str) -> ReactorModule:
        for m in self.modules:
            if m.name == name:
                return m
        raise KeyError(f"no reactor module called {name!r}")

    # ------------------------------------------------------------------ one physics sub-step

    def step(self, dt: float, frequency_hz: float, nominal_hz: float = 60.0) -> float:
        """Share the setpoint between the running modules, move every module dt seconds;
        returns the plant's electric output (MW)."""
        # WHY clip again here: a module may have tripped or stopped since the request.
        self.setpoint_mw = clamp(self.setpoint_mw, *self.setpoint_range_mw)
        running = self.running
        if running:
            fixed = sum(m.output_mw for m in self.modules if m.state in (LOADING, UNLOADING))
            share = (self.setpoint_mw - fixed) / len(running)
            for m in running:
                m.setpoint_mw = clamp(share, m.lowest_setpoint_mw, m.rated_mw)
        self.output_mw = sum(m.step(dt, frequency_hz, nominal_hz) for m in self.modules)
        return self.output_mw

    def overspeed_cut_mw(self, df_hz: float) -> float:
        """Every module's settled over-speed cut at a frequency error (the what-if's long steps)."""
        return sum(m.overspeed_cut_mw(df_hz) for m in self.modules)

    def settle_governors(self, df_hz: float, dt: float) -> float:
        """Apply the settled cut to every module; returns the plant's new output (MW)."""
        for m in self.modules:
            m.settle_governor(df_hz, dt)
        self.output_mw = sum(m.output_mw for m in self.modules)
        return self.output_mw
