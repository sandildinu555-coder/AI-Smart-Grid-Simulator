"""The small modular reactor (world side): it follows the brain's setpoint within its limits.

The brain can only REQUEST a setpoint (MW of electric output). This class
decides what is physically possible. The plant has five ways its electric
output changes (every number in config/grid.yaml, nuclear_plant:):

  1. RAMP      the reactor's own power moves at most 5 % of rated per minute,
               and stays between 50 % (minimum stable power) and 100 %.
  2. STEP      the turbine valves can borrow stored steam for a quick step of
               up to 10 % of rated (time constant ~5 s). It is a loan: the
               reactor ramps behind it, and as it catches up the loan shrinks
               back to zero, ready for the next step.
  3. BYPASS    for fast CUTS bigger than a step, steam is dumped to the
               condenser (up to 40 % of rated, in ~2 s). The reactor keeps
               making the heat and ramps down behind it; the dumped steam is
               wasted energy, and it is counted.
  4. OVERSPEED the turbine's own governor: above 60.036 Hz it closes its
               valves, -100 % of rated per +3 Hz (5 % droop). It only ever
               lowers output: protection, not the brain's control.
  5. TRIP      protection takes the plant off the grid at once (output 0). A
               tripped reactor stays off: a restart takes hours.

    electric output = reactor + step loan - bypass - governor cut,
                      never below 0, never above rated

Its turbine-generator also gives the grid INERTIA (H = 4 s on its rating):
spinning mass that resists every change in frequency, until it trips.
World side: the grid brain never imports this file.
"""

from __future__ import annotations

from smart_grid.grid_assets.datasheets import clamp, follow

OVERSPEED_TIME_CONSTANT_S = 0.3     # ASSUMPTION: a governor closes its valves within a fraction of a second


class NuclearPlant:
    """One small modular reactor and its turbine-generator.

    sheet       config/grid.yaml nuclear_plant: (the datasheet)
    initial_mw  where it starts (the reactor and the setpoint)
    """

    def __init__(self, sheet: dict, initial_mw: float):
        self.rated_mw = float(sheet["rated_mw"])
        self.min_mw = self.rated_mw * float(sheet["min_fraction"])
        self.ramp_mw_s = self.rated_mw * float(sheet["ramp_fraction_per_min"]) / 60.0
        self.step_mw = self.rated_mw * float(sheet["step_fraction"])
        self.bypass_max_mw = self.rated_mw * float(sheet["bypass_fraction"])
        self.step_tau = float(sheet["step_time_constant_s"])
        self.bypass_tau = float(sheet["bypass_time_constant_s"])
        self.droop = float(sheet["overspeed_droop"])
        self.deadband_hz = float(sheet["overspeed_deadband_hz"])
        self.h_s = float(sheet["inertia_h_s"])

        self.reactor_mw = clamp(initial_mw, self.min_mw, self.rated_mw)
        self.setpoint_mw = clamp(initial_mw, self.lowest_setpoint_mw, self.rated_mw)
        self.loan_mw = 0.0             # the quick step, borrowed from stored steam
        self.bypass_mw = 0.0           # steam dumped to the condenser
        self.governor_mw = 0.0         # the over-speed governor's cut
        self.output_mw = self.reactor_mw
        self.tripped = False
        # Counters for the scorecard.
        self.dumped_mwh = 0.0          # steam wasted: bypass + governor cuts
        self.ramped_mw = 0.0           # how far the reactor moved, in total (MW up + MW down)

    # ------------------------------------------------------------------ what the brain can ask

    @property
    def lowest_setpoint_mw(self) -> float:
        """The lowest output it can hold: the reactor at its minimum with the bypass wide open."""
        return max(self.min_mw - self.bypass_max_mw, 0.0)

    def request(self, setpoint_mw: float) -> float:
        """The brain asks for an electric output. Clipped to what the plant can
        ever hold; returns the setpoint it accepted."""
        if not self.tripped:
            self.setpoint_mw = clamp(float(setpoint_mw), self.lowest_setpoint_mw, self.rated_mw)
        return self.setpoint_mw

    def trip(self):
        """Protection: off the grid at once. A tripped reactor stays off, and it has
        no setpoint any more (requests are ignored until a restart, hours away)."""
        self.tripped = True
        self.reactor_mw = self.loan_mw = self.bypass_mw = self.governor_mw = 0.0
        self.output_mw = self.setpoint_mw = 0.0

    @property
    def inertia_mws(self) -> float:
        """Its stored rotating energy as H x rating (MW s); 0 once tripped."""
        return 0.0 if self.tripped else self.h_s * self.rated_mw

    # ------------------------------------------------------------------ one physics sub-step

    def step(self, dt: float, frequency_hz: float, nominal_hz: float = 60.0) -> float:
        """Move dt seconds toward the setpoint within every limit; returns the electric output (MW)."""
        if self.tripped:
            return 0.0
        # ═══ 1. RAMP: the reactor itself, slowly, inside [min, rated] ═══
        target = clamp(self.setpoint_mw, self.min_mw, self.rated_mw)
        move = clamp(target - self.reactor_mw, -self.ramp_mw_s * dt, self.ramp_mw_s * dt)
        self.reactor_mw += move
        self.ramped_mw += abs(move)

        # ═══ 2-3. STEP and BYPASS: the turbine covers the gap to the setpoint quickly ═══
        # WHY the loan shrinks by itself: as the reactor ramps toward the setpoint,
        # the gap (and so the loan target) goes to zero.
        gap = self.setpoint_mw - self.reactor_mw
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
        self.dumped_mwh += (self.bypass_mw + self.governor_mw) * dt / 3600.0
        return self.output_mw
