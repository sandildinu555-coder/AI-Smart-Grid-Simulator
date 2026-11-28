"""How the whole grid's frequency moves: the swing equation (world side).

Every spinning generator on the grid turns in step with its frequency. When
supply and demand differ by P (MW), that spinning mass speeds up (surplus) or
slows down (shortage):

    2H d(Δf/f0)/dt = P / S_base - D Δf/f0

    Δf      frequency deviation from f0 = 60 Hz
    H       inertia constant (s): stored rotating energy / S_base. Each
            reactor module's turbine has 4 s on its own rating (28.2 MW), the
            lead flywheel bank adds 81 MW s of synthetic inertia, the motors in
            the town 12 MW s. Rooftop solar has none: inverters don't spin.
    S_base  the per-unit base: the plant's installed rating (2 x 28.2 = 56.4 MW)
    D       load damping: motors draw ~1 % less per 1 % lower frequency

Right after a sudden change, before anything responds, the rate of change of
frequency (RoCoF) is
    RoCoF = P / (2 H S_base) x f0
e.g. losing 5 MW with H = 6 s: 5 / (2 x 6 x 56.4) x 60 = 0.44 Hz/s. A grid with
less spinning mass falls faster: that is why solar-heavy grids need flywheels.

Solved with one Euler step per physics sub-step (0.1 s). The fast responders
(the flywheels' droop) make the grid "stiffer"; with the numbers in
bridge/settings/grid.yaml the 0.1 s step stays stable even after a reactor trip
(stable while dt < 4H / (D + K), K = the flywheels' droop gain in per unit).

Bands (bridge/settings/grid.yaml grid.frequency_hz):
    normal    59.95-60.05 Hz  where the brain aims
    safe      59.50-60.50 Hz  a SAFETY LIMIT: never leave it
    shedding  < 59.3 Hz       where ERCOT's automatic load shedding would start
    trip      < 58.5 or > 61.5 Hz: generator protection trips the reactor
World side: the grid brain never imports this file.
"""

from __future__ import annotations

from collections import deque


def swing_step(df_hz: float, p_mw: float, h_s: float, dt: float, base_mw: float, damping: float,
               f0: float = 60.0) -> tuple[float, float]:
    """One Euler step of the swing equation; returns (new Δf in Hz, RoCoF in Hz/s).

    p_mw  supply minus demand (MW): + surplus (frequency rises), - shortage
    h_s   the inertia constant on base_mw (s); must be > 0
    """
    if h_s <= 0:
        raise ValueError("the swing equation needs some inertia (h_s > 0)")
    df_pu = df_hz / f0
    rocof_pu = (p_mw / base_mw - damping * df_pu) / (2.0 * h_s)
    return (df_pu + rocof_pu * dt) * f0, rocof_pu * f0


class GridFrequency:
    """The grid's frequency and the records the scorecard needs.

    grid_sheet  bridge/settings/grid.yaml grid: (nominal_hz, load_damping, frequency_hz bands)
    base_mw     the per-unit base (the reactor's rating)
    """

    def __init__(self, grid_sheet: dict, base_mw: float):
        self.f0 = float(grid_sheet["nominal_hz"])
        self.base_mw = float(base_mw)
        self.damping = float(grid_sheet["load_damping"])
        bands = grid_sheet["frequency_hz"]
        self.normal_band = tuple(float(x) for x in bands["normal_band"])
        self.safe_band = tuple(float(x) for x in bands["safe_band"])
        self.shedding_below = float(bands["load_shedding_below"])
        self.trip_band = tuple(float(x) for x in bands["trip_band"])
        self.df_hz = 0.0
        self.rocof_hz_s = 0.0                   # this physics step's slope (Hz/s)
        # RoCoF as a protection relay measures it: the change over the last window_s.
        # WHY: one 5 ms physics step right at a trip can be steep for an instant; a relay
        # (and the grid's equipment) responds to the slope over a few hundred ms.
        self.window_s = float(grid_sheet.get("rocof_window_s", 0.5))
        self._clock = 0.0
        self._window = deque([(0.0, self.f0)])
        self.rocof_window_hz_s = 0.0
        # Records for the scorecard.
        self.lowest_hz = self.highest_hz = self.f0
        self.worst_rocof_hz_s = 0.0             # the worst windowed RoCoF (what a relay would see)
        self.unsafe_s = 0.0                     # time spent outside the safe band (a safety break)

    @property
    def hz(self) -> float:
        return self.f0 + self.df_hz

    def rocof_now(self, p_mw: float, h_s: float) -> float:
        """The RoCoF (Hz/s) this imbalance would cause right now, without stepping."""
        return (p_mw / self.base_mw - self.damping * self.df_hz / self.f0) / (2.0 * h_s) * self.f0

    def step(self, dt: float, p_mw: float, h_s: float) -> float:
        """Advance dt seconds with imbalance p_mw and inertia h_s; returns the new frequency (Hz)."""
        self.df_hz, self.rocof_hz_s = swing_step(self.df_hz, p_mw, h_s, dt, self.base_mw, self.damping, self.f0)
        hz = self.hz
        self.lowest_hz, self.highest_hz = min(self.lowest_hz, hz), max(self.highest_hz, hz)
        self._clock += dt
        self._window.append((self._clock, hz))
        while len(self._window) > 1 and self._window[1][0] <= self._clock - self.window_s:
            self._window.popleft()                       # keep exactly the last window_s of history
        start, start_hz = self._window[0]
        if self._clock - start >= self.window_s - 1e-9:
            self.rocof_window_hz_s = (hz - start_hz) / (self._clock - start)
            if abs(self.rocof_window_hz_s) > abs(self.worst_rocof_hz_s):
                self.worst_rocof_hz_s = self.rocof_window_hz_s
        if not self.safe_band[0] <= hz <= self.safe_band[1]:
            self.unsafe_s += dt
        return hz

    def settle(self, df_hz: float, dt: float) -> float:
        """A long step (the what-if's) that ENDS at a settled frequency: the frequency
        error df_hz that the flywheels' droop and the load's damping hold for dt seconds
        (GridEquipment.coarse_step finds it). No slope is left, so RoCoF is 0.
        Returns the new frequency (Hz)."""
        self.df_hz, self.rocof_hz_s, self.rocof_window_hz_s = float(df_hz), 0.0, 0.0
        hz = self.hz
        self.lowest_hz, self.highest_hz = min(self.lowest_hz, hz), max(self.highest_hz, hz)
        self._clock += dt
        self._window = deque([(self._clock, hz)])
        if not self.safe_band[0] <= hz <= self.safe_band[1]:
            self.unsafe_s += dt
        return hz

    def zone(self) -> str:
        """'normal', 'alert' (outside normal, inside safe), 'unsafe', or 'trip'."""
        hz = self.hz
        if not self.trip_band[0] <= hz <= self.trip_band[1]:
            return "trip"
        if not self.safe_band[0] <= hz <= self.safe_band[1]:
            return "unsafe"
        if not self.normal_band[0] <= hz <= self.normal_band[1]:
            return "alert"
        return "normal"
