"""The flywheels (world side): seconds of storage in spinning rotors. All banks spin all the time.

A flywheel stores energy in its spin:

    E = 1/2 I w^2

so its energy goes with the SQUARE of its speed. With s = w / w_max (the speed
as a fraction of the maximum), E = E_full x s^2. Slowing from full speed to
half speed releases 1 - 0.5^2 = 75 % of the full-speed energy. That's why a
Beacon Gen4 unit's 25 kWh "usable" (50-100 % speed) means 33.3 kWh at full speed.

The speed band (bridge/settings/grid.yaml, flywheels:):
    50 %   the floor: below it the motor-generator can't deliver its rated power
    55 %   low warning (ASSUMPTION): release tapers to zero toward the floor
    70 %   normal operating point: room to speed up AND to slow down
    95 %   warning: absorbing tapers to zero toward the maximum
    100 %  the hard maximum, set below the rotor's burst limit: NEVER exceeded

At 70 % a bank holds 0.49 E_full. It can absorb 0.4125 E_full before the 95 %
warning, but release only 0.24 E_full before the 50 % floor. The two rooms would
be equal at about 76 %.

Each bank has its OWN fast controller, which acts inside the second before the
brain does, like a turbine governor:
    droop: when the frequency is off by more than the deadband, it pushes
           power against the error, reaching full power 0.30 Hz beyond it.
           The lead bank's deadband is 0.02 Hz (it answers almost every
           wiggle); the reserves' is 0.20 Hz (big events only).
    synthetic inertia (lead bank only): power against the rate of change
           of frequency, as if it were extra spinning mass (solved together
           with the swing equation in grid_physics.py).
On top of that, the brain sets each bank's power setpoint every second.
Standby loss: about 2 % of rated power, always (bearings, vacuum pump, electronics).
World side: the grid brain never imports this file.
"""

from __future__ import annotations

import math

from dream_city.power_equipment.datasheet_reader import clamp

RPM_TO_RAD_S = 2.0 * math.pi / 60.0     # one turn = 2 pi radians, one minute = 60 s


class FlywheelBank:
    """One bank of identical flywheels.

    name, role   e.g. "lead" / "lead" or "reserve_1" / "reserve"
    units        how many flywheels (each: unit.power_kw, unit.usable_energy_kwh)
    sheet        bridge/settings/grid.yaml flywheels: (the datasheet)
    response     its fast controller: deadband_hz, full_power_at_hz (+ synthetic_inertia_mws)
    """

    def __init__(self, name: str, role: str, units: int, sheet: dict, response: dict, speed: float | None = None):
        self.name, self.role, self.units = name, role, int(units)
        unit = sheet["unit"]
        self.rated_mw = self.units * float(unit["power_kw"]) / 1000.0
        self.low, self.high = (float(x) for x in sheet["speed_band"])
        usable_mwh = self.units * float(unit["usable_energy_kwh"]) / 1000.0
        # WHY divide by (high^2 - low^2): the usable energy is E_full x (1.0^2 - 0.5^2).
        self.full_mwh = usable_mwh / (self.high ** 2 - self.low ** 2)
        self.normal = float(sheet["normal_speed"])
        self.warn_high = float(sheet["warning_speed"])
        self.warn_low = float(sheet["low_warning_speed"])
        self.loss_mw = self.rated_mw * float(sheet["standby_loss_fraction"])
        self.deadband_hz = float(response["deadband_hz"])
        self.full_at_hz = float(response["full_power_at_hz"])
        self.inertia_mws = float(response.get("synthetic_inertia_mws", 0.0))   # emulated, MW s
        self.max_rpm = float(unit["max_rpm"])
        self.speed = clamp(self.normal if speed is None else float(speed), self.low, self.high)
        self.setpoint_mw = 0.0
        self.output_mw = 0.0                     # + discharging into the grid
        self.delivered_mwh = 0.0                 # to the grid
        self.absorbed_mwh = 0.0                  # from the grid
        self.loss_mwh = 0.0                      # standby losses

    # ------------------------------------------------------------------ energy and speed

    def energy_at(self, speed: float) -> float:
        """E = E_full x s^2 (MWh)."""
        return self.full_mwh * speed * speed

    @property
    def energy_mwh(self) -> float:
        return self.energy_at(self.speed)

    @property
    def rpm(self) -> float:
        """Its physical speed: s x 16,000 rpm (Beacon Gen4's maximum)."""
        return self.speed * self.max_rpm

    @property
    def rad_s(self) -> float:
        """Its angular speed w (rad/s), the w in E = 1/2 I w^2."""
        return self.rpm * RPM_TO_RAD_S

    @property
    def usable_mwh(self) -> float:
        """Energy it can still release before its 50 % floor."""
        return self.energy_mwh - self.energy_at(self.low)

    @property
    def warning(self) -> bool:
        return self.speed >= self.warn_high or self.speed <= self.warn_low

    def request(self, mw: float) -> float:
        """The brain's setpoint for this bank (+ discharge), clipped to the rating."""
        self.setpoint_mw = clamp(float(mw), -self.rated_mw, self.rated_mw)
        return self.setpoint_mw

    # ═══════════════════════════════════════════════════════════════════
    # Its own fast controller: droop on the frequency error
    # ═══════════════════════════════════════════════════════════════════

    def droop_mw(self, df_hz: float) -> float:
        """Power against the frequency error (+ = discharge when the frequency is LOW).
        Zero inside the deadband, full power full_at_hz beyond it."""
        beyond = abs(df_hz) - self.deadband_hz
        if beyond <= 0:
            return 0.0
        share = min(1.0, beyond / self.full_at_hz)
        return -math.copysign(share * self.rated_mw, df_hz)

    # ═══════════════════════════════════════════════════════════════════
    # The HARD limits: what power is allowed for the next dt seconds
    # ═══════════════════════════════════════════════════════════════════

    def limits_mw(self, dt: float) -> tuple[float, float]:
        """(lowest, highest) power for the next dt seconds (+ discharge).

        Three things limit it:
          - the rating (MW);
          - a taper near the edges: absorbing fades to zero between the 95 %
            warning and 100 %, releasing between 55 % and 50 %;
          - the energy itself: the speed may never cross 50 % or 100 % within
            this step. At the floor it must even draw its standby loss from
            the grid, so `highest` can be negative there.
        """
        hours = dt / 3600.0
        taper_in = clamp((self.high - self.speed) / (self.high - self.warn_high), 0.0, 1.0)
        taper_out = clamp((self.speed - self.low) / (self.warn_low - self.low), 0.0, 1.0)
        room_out = (self.energy_mwh - self.energy_at(self.low)) / hours - self.loss_mw
        room_in = (self.energy_at(self.high) - self.energy_mwh) / hours + self.loss_mw
        highest = min(self.rated_mw * taper_out, room_out)
        lowest = -min(self.rated_mw * taper_in, room_in)
        return min(lowest, highest), highest

    # ═══════════════════════════════════════════════════════════════════
    # One physics sub-step: the energy follows the power
    # ═══════════════════════════════════════════════════════════════════

    def step(self, dt: float, power_mw: float) -> float:
        """Deliver `power_mw` (+ discharge; already inside limits_mw) for dt seconds.
        dE = -(P + standby loss) dt."""
        hours = dt / 3600.0
        low, high = self.limits_mw(dt)
        self.output_mw = clamp(power_mw, low, high)
        energy = self.energy_mwh - (self.output_mw + self.loss_mw) * hours
        # WHY clamp: rounding only; limits_mw already keeps it inside the band.
        energy = clamp(energy, self.energy_at(self.low), self.energy_at(self.high))
        self.speed = math.sqrt(energy / self.full_mwh)
        if self.output_mw >= 0:
            self.delivered_mwh += self.output_mw * hours
        else:
            self.absorbed_mwh -= self.output_mw * hours
        self.loss_mwh += self.loss_mw * hours
        return self.output_mw


class FlywheelFleet:
    """The three banks: one lead (inertia + small corrections), two reserves (big events)."""

    def __init__(self, sheet: dict, speeds: dict | None = None):
        speeds = speeds or {}
        self.banks = []
        for spec in sheet["banks"]:
            response = sheet["lead_response"] if spec["role"] == "lead" else sheet["reserve_response"]
            self.banks.append(FlywheelBank(spec["name"], spec["role"], spec["units"], sheet, response,
                                           speeds.get(spec["name"])))

    def __iter__(self):
        return iter(self.banks)

    def bank(self, name: str) -> FlywheelBank:
        for bank in self.banks:
            if bank.name == name:
                return bank
        raise KeyError(f"no flywheel bank called {name!r}")

    @property
    def lead(self) -> FlywheelBank:
        return next(bank for bank in self.banks if bank.role == "lead")

    @property
    def rated_mw(self) -> float:
        return sum(bank.rated_mw for bank in self.banks)

    @property
    def output_mw(self) -> float:
        return sum(bank.output_mw for bank in self.banks)
