"""All the utility's equipment wired together, one physics sub-step at a time (world side).

Every sub-step (bridge/settings/grid.yaml grid.physics_step_s = 0.1 s):

  1. CURTAIL    switch off the rooftop solar the brain asked for (shared over the tiles)
  2. BREAKERS   who is connected, and the net kW each area draws from the grid
  3. SLOW       the reactor modules and the battery follow their setpoints
  4. FAST       each flywheel bank's own controller answers the frequency (droop);
                the lead bank's synthetic inertia is solved together with step 5
  5. FREQUENCY  the swing equation: supply - demand moves the frequency
  6. PROTECT    outside the trip band every reactor module trips, and the actions
                the brain armed for that moment fire at once (a remedial action
                scheme); far outside it, the grid collapses (blackout)

WHY step 4-5 sometimes takes smaller steps: an explicit swing-equation step is
only stable while dt < 4H / (D + K) (K = the flywheels' droop gain, per unit).
With the modules online one 0.1 s step needs a few parts; after both modules
trip H is tiny, so it takes as many small steps as it needs, like watching a
fast moment in slow motion.

INERTIA in MW s (stored rotating energy): each synchronised module's H x its
rating, plus the town's motors, plus the lead flywheel bank's synthetic
inertia. Divided by the base (the plant's installed rating) it is the H of
the swing equation.

The brain talks to this class only through Command (in) and GridStatus /
MeterReading (out): bridge.city_ai_messages.
World side: the grid brain never imports this file.
"""

from __future__ import annotations

import math

from bridge.city_ai_messages import DC_BACKUP, Command, FlywheelStatus, GridStatus, MeterReading, ModuleStatus
from dream_city.power_equipment.battery import Battery
from dream_city.power_equipment.breakers import DATA_CENTER, Breakers
from dream_city.power_equipment.datasheet_reader import clamp
from dream_city.power_equipment.flywheels import FlywheelFleet
from dream_city.power_equipment.grid_frequency import GridFrequency
from dream_city.power_equipment.nuclear_plant import NuclearPlant

COLLAPSE_HZ = (55.0, 65.0)   # ASSUMPTION: beyond this every inverter and motor has tripped off: blackout


class GridEquipment:
    """The reactor, battery, flywheels, breakers and the grid's frequency.

    sheets           bridge/settings/grid.yaml (datasheet_reader.load_datasheets())
    nuclear_mw       the plant's starting output (and setpoint)
    nuclear_modules  how many modules run at the start (default: as few as can carry nuclear_mw)
    battery_soc      the battery's starting state of charge (default: the datasheet's)
    flywheel_speeds  bank name -> starting speed (default: the normal 70 %)
    """

    def __init__(self, sheets: dict, nuclear_mw: float, battery_soc: float | None = None,
                 flywheel_speeds: dict | None = None, nuclear_modules: int | None = None):
        grid = sheets["grid"]
        self.dt = float(grid["physics_step_s"])
        self.plant = NuclearPlant(sheets["nuclear_plant"], nuclear_mw, nuclear_modules)
        self.battery = Battery(sheets["battery"], battery_soc)
        self.flywheels = FlywheelFleet(sheets["flywheels"], flywheel_speeds)
        self.base_mw = self.plant.rated_mw              # installed: every module
        self.frequency = GridFrequency(grid, base_mw=self.base_mw)
        self.breakers = Breakers(sheets["breakers"])
        self.motor_mws = float(grid["motor_inertia_mws"])
        f0 = self.frequency.f0
        # The flywheels' total droop gain in per unit (power per frequency): for the step-size rule.
        self.k_max = sum((bank.rated_mw / self.base_mw) / (bank.full_at_hz / f0) for bank in self.flywheels)
        self.curtail_request_kw = 0.0
        self.curtailed_kw = 0.0
        self.curtailed_kwh = 0.0
        self.armed = ()                        # fires if the whole plant trips
        self.armed_module = ()                 # fires if one module trips and another keeps running
        self.blackout = False
        self.events = []                       # (what, detail) protection did by itself
        self.repaired = set()                  # areas the repair crew has fixed (the brain may reconnect them)
        self.imbalance_mw = 0.0                # the last sub-step's supply - demand (MW)

    # ═══════════════════════════════════════════════════════════════════
    # The brain's requests (clipped by each machine to what it can do)
    # ═══════════════════════════════════════════════════════════════════

    def apply(self, command: Command):
        if command.nuclear_modules is not None and command.nuclear_modules != self.plant.target_modules:
            self.plant.set_modules(command.nuclear_modules)
        if command.nuclear_setpoint_mw is not None:
            self.plant.request(command.nuclear_setpoint_mw)
        if command.battery_mw is not None:
            self.battery.request(command.battery_mw)
        for name, mw in (command.flywheel_mw or {}).items():
            self.flywheels.bank(name).request(mw)
        if command.curtail_kw is not None:
            self.curtail_request_kw = max(0.0, float(command.curtail_kw))
        for area in command.open_breakers:
            self.breakers.open(area)
        for area in command.close_breakers:
            self.breakers.close(area)
            self.repaired.discard(area)        # the crew's report is used up once it is back on
        if command.data_center is not None:
            self.breakers.set_data_center(command.data_center)
        if command.arm_on_reactor_trip is not None:
            self.armed = tuple(command.arm_on_reactor_trip)
        if command.arm_on_module_trip is not None:
            self.armed_module = tuple(command.arm_on_module_trip)

    def report_repaired(self, area: str):
        """The repair crew says this area's fault is fixed (the brain sees it in GridStatus)."""
        self.breakers._check(area)
        self.repaired.add(area)

    def trip_reactor(self, why: str = "trip", module: str | None = None):
        """A module (by name) or, with None, the whole plant leaves the grid at once.
        In the same instant the armed actions fire: the plant's scheme if nothing is
        left on the grid, the module scheme if another module keeps running."""
        if module is None:
            if not self.plant.synchronised:
                return
        elif not self.plant.module(module).synchronised:
            return
        self.plant.trip(module)
        self.events.append(("reactor trip" if module is None else f"{module} trip", why))
        for area in (self.armed if self.plant.tripped else self.armed_module):
            if area == DATA_CENTER:
                self.breakers.set_data_center(DC_BACKUP)
            else:
                self.breakers.open(area)
            self.events.append(("armed action", area))

    # ═══════════════════════════════════════════════════════════════════
    # One physics sub-step
    # ═══════════════════════════════════════════════════════════════════

    def substep(self, demand_kw: dict, solar_kw: dict, fault_kw: dict | None = None) -> float:
        """Advance one physics step. demand_kw: each area's gross use; solar_kw:
        each house tile's rooftop solar; fault_kw: a fault's draw, live only while
        its area is connected (kW). Returns the frequency (Hz)."""
        dt = self.dt
        # ═══ 1. CURTAIL: switch off rooftop solar evenly over the tiles ═══
        available = sum(solar_kw.values())
        curtail = clamp(self.curtail_request_kw, 0.0, available)
        keep = 1.0 - curtail / available if available > 0 else 1.0
        solar_after = {area: kw * keep for area, kw in solar_kw.items()}

        # ═══ 2. BREAKERS: what each connected area draws, net of its own solar ═══
        flows = self.breakers.step(dt, demand_kw, solar_after, grid_up=not self.blackout, fault_kw=fault_kw)
        connected_tiles = [a for a in solar_kw if self.breakers.closed.get(a, False)]
        self.curtailed_kw = sum(solar_kw[a] - solar_after[a] for a in connected_tiles) if not self.blackout else 0.0
        self.curtailed_kwh += self.curtailed_kw * dt / 3600.0
        if self.blackout:
            return self.frequency.hz
        load_mw = sum(flows.values()) / 1000.0

        # ═══ 3. SLOW: the reactor and the battery ═══
        nuclear = self.plant.step(dt, self.frequency.hz, self.frequency.f0)
        battery = self.battery.step(dt)

        # ═══ 4-5. FAST + FREQUENCY ═══
        self._fast_and_frequency(dt, nuclear + battery - load_mw)

        # ═══ 6. PROTECT ═══
        hz = self.frequency.hz
        low, high = self.frequency.trip_band
        if self.plant.synchronised and not low <= hz <= high:
            self.trip_reactor(f"frequency {hz:.2f} Hz outside {low}-{high} Hz")
        if not COLLAPSE_HZ[0] <= hz <= COLLAPSE_HZ[1]:
            self.blackout = True
            self.events.append(("blackout", f"frequency {hz:.2f} Hz"))
        return hz

    def _fast_and_frequency(self, dt: float, p_slow_mw: float):
        """Flywheels (droop + the lead's synthetic inertia) and the swing equation,
        in as many equal small steps as stability needs."""
        f0, damping = self.frequency.f0, self.frequency.damping
        h_phys = (self.plant.inertia_mws + self.motor_mws) / self.base_mw   # real spinning mass, per unit
        steps = max(1, math.ceil(dt * (damping + self.k_max) / (2.0 * h_phys)))
        h = dt / steps
        lead = self.flywheels.lead
        h_lead = lead.inertia_mws / self.base_mw                              # its synthetic inertia, per unit
        for _ in range(steps):
            df = self.frequency.df_hz
            powers = {}
            for bank in self.flywheels:
                low, high = bank.limits_mw(h)
                powers[bank.name] = clamp(bank.setpoint_mw + bank.droop_mw(df), low, high)
            p = p_slow_mw + sum(powers.values())
            # The lead bank's synthetic inertia: power against the rate of change of
            # frequency, solved WITH the swing equation (as if its 2 s were real mass).
            rocof_pu = (p / self.base_mw - damping * df / f0) / (2.0 * (h_phys + h_lead))
            low, high = lead.limits_mw(h)
            with_inertia = clamp(powers[lead.name] - 2.0 * lead.inertia_mws * rocof_pu, low, high)
            p += with_inertia - powers[lead.name]
            powers[lead.name] = with_inertia
            self.frequency.step(h, p, h_phys)
            self.imbalance_mw = p              # supply - demand: what the spinning mass (and damping) covers
            for bank in self.flywheels:
                bank.step(h, powers[bank.name])

    # ═══════════════════════════════════════════════════════════════════
    # One LONG step: the what-if's quasi-steady physics (Stage 7B)
    # ═══════════════════════════════════════════════════════════════════

    def coarse_step(self, dt: float, demand_kw: dict, solar_kw: dict) -> float:
        """Advance one long step (the what-if's 30 s) and return the frequency (Hz).

        QUASI-STEADY STATE, the standard trick of long-term power-system studies:
        when the time step is far longer than a loop's time constant, take that
        loop's SETTLED value instead of following it.
          - SLOW machines (reactor ramp, battery, flywheel energy, breakers, backup
            generators) move with their normal formulas. They are already safe for
            big steps: ramps are clipped per step and lags use exp(-dt / tau).
          - The FAST loop (flywheel droop, the turbines' over-speed governors and the
            swing equation) settles in ~0.1-0.3 s: 2H / (D + K) = 2 x 4.2 s / (1 + 92)
            = 0.09 s. So instead of 300 tiny steps we solve for the frequency where it
            comes to rest:
                supply - demand + flywheel droop(df) - governor cut(df) = load damping x df
            The synthetic inertia adds nothing there (a settled frequency has no slope).
            WHY the governor goes INSIDE the solve: following last step's frequency, it
            over-corrected every 30 s step and the grid swung 59.8 <-> 60.2 Hz.
        WHY not just use substep() with a long dt: its explicit swing equation would
        need ~350 small steps per 30 s to stay stable, the very cost we are avoiding.
        The real grid never calls this: it keeps its 0.1 s substep().
        """
        # ═══ 1. CURTAIL and 2. BREAKERS: exactly as in substep ═══
        available = sum(solar_kw.values())
        curtail = clamp(self.curtail_request_kw, 0.0, available)
        keep = 1.0 - curtail / available if available > 0 else 1.0
        solar_after = {area: kw * keep for area, kw in solar_kw.items()}
        flows = self.breakers.step(dt, demand_kw, solar_after, grid_up=not self.blackout)
        connected_tiles = [a for a in solar_kw if self.breakers.closed.get(a, False)]
        self.curtailed_kw = sum(solar_kw[a] - solar_after[a] for a in connected_tiles) if not self.blackout else 0.0
        self.curtailed_kwh += self.curtailed_kw * dt / 3600.0
        if self.blackout:
            return self.frequency.hz
        load_mw = sum(flows.values()) / 1000.0

        # ═══ 3. SLOW: the reactor and the battery ═══
        f0, damping = self.frequency.f0, self.frequency.damping
        # The reactor at nominal frequency: its governor's cut is part of the settle below.
        p_slow = self.plant.step(dt, f0, f0) + self.battery.step(dt) - load_mw

        # ═══ 4-5. SETTLE: the frequency where droop + damping close the gap ═══
        banks = list(self.flywheels)
        limits = [bank.limits_mw(dt) for bank in banks]

        def powers(df):
            return [clamp(bank.setpoint_mw + bank.droop_mw(df), low, high) for bank, (low, high) in zip(banks, limits)]

        def gap_pu(df):
            """Per unit: what is left over at frequency error df (falls as df rises)."""
            return (p_slow + sum(powers(df)) - self.plant.overspeed_cut_mw(df)) / self.base_mw - damping * df / f0

        low_df, high_df = COLLAPSE_HZ[0] - f0, COLLAPSE_HZ[1] - f0
        if gap_pu(low_df) <= 0.0 or gap_pu(high_df) >= 0.0:
            df = low_df if gap_pu(low_df) <= 0.0 else high_df             # nothing can hold it: collapse
        else:
            for _ in range(30):                                            # bisection: 10 Hz / 2^30 = 1e-8 Hz
                middle = 0.5 * (low_df + high_df)
                if gap_pu(middle) > 0.0:
                    low_df = middle
                else:
                    high_df = middle
            df = 0.5 * (low_df + high_df)
        settled = powers(df)
        for bank, mw in zip(banks, settled):
            bank.step(dt, mw)
        cut = self.plant.overspeed_cut_mw(df)
        self.plant.settle_governors(df, dt)
        self.imbalance_mw = p_slow + sum(settled) - cut    # what the load's damping covers
        hz = self.frequency.settle(df, dt)

        # ═══ 6. PROTECT: as in substep ═══
        low, high = self.frequency.trip_band
        if self.plant.synchronised and not low <= hz <= high:
            self.trip_reactor(f"frequency {hz:.2f} Hz outside {low}-{high} Hz")
        if not COLLAPSE_HZ[0] <= hz <= COLLAPSE_HZ[1]:
            self.blackout = True
            self.events.append(("blackout", f"frequency {hz:.2f} Hz"))
        return hz

    # ═══════════════════════════════════════════════════════════════════
    # What the brain gets to see
    # ═══════════════════════════════════════════════════════════════════

    def meter_reading(self, time_utc) -> MeterReading:
        return MeterReading(time_utc=time_utc, area_kw=dict(self.breakers.flows_kw),
                            total_demand_kw=self.breakers.connected_demand_kw if not self.blackout else 0.0,
                            rooftop_solar_kw=self.breakers.connected_solar_kw if not self.blackout else 0.0)

    def status(self, time_utc) -> GridStatus:
        plant = self.plant
        banks = tuple(FlywheelStatus(name=b.name, role=b.role, speed=b.speed, power_mw=b.output_mw,
                                     energy_mwh=b.energy_mwh, rated_mw=b.rated_mw, warning=b.warning, rpm=b.rpm)
                      for b in self.flywheels)
        modules = tuple(ModuleStatus(name=m.name, state=m.state, output_mw=m.output_mw, setpoint_mw=m.setpoint_mw,
                                     rated_mw=m.rated_mw) for m in plant.modules)
        return GridStatus(
            time_utc=time_utc, frequency_hz=self.frequency.hz, rocof_hz_s=self.frequency.rocof_window_hz_s,
            nuclear_mw=plant.output_mw, nuclear_setpoint_mw=plant.setpoint_mw, nuclear_reactor_mw=plant.reactor_mw,
            nuclear_bypass_mw=plant.bypass_mw + plant.governor_mw, nuclear_tripped=plant.tripped,
            battery_mw=self.battery.output_mw, battery_soc=self.battery.soc, flywheels=banks,
            breakers_closed=dict(self.breakers.closed), on_backup=self.breakers.on_backup(),
            data_center_mode=self.breakers.dc_mode, curtailed_kw=self.curtailed_kw,
            armed_on_reactor_trip=self.armed, blackout=self.blackout, repaired_areas=tuple(sorted(self.repaired)),
            modules=modules, modules_target=plant.target_modules, armed_on_module_trip=self.armed_module)
