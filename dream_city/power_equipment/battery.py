"""The battery (world side): minutes of storage, dispatched by the brain.

Datasheet (bridge/settings/grid.yaml, battery:): power rating (MW), energy (MWh),
round-trip efficiency, and the state of charge it may use: 10-90 %.

The physics, every sub-step dt (power P > 0 = discharging into the grid):

    discharging:  stored energy falls by  P x dt / eta     (it gives out less than it uses)
    charging:     stored energy rises by |P| x dt x eta    (it keeps less than it takes)

with eta = sqrt(round-trip efficiency), so a full charge-then-discharge cycle
returns eta x eta = 88 % of what went in. Everything else is losses (heat).

The limits are HARD: the battery's own controller clips every request so the
power never exceeds its rating and the state of charge never leaves 10-90 %,
whatever the brain asks for. WHY not trust the brain: a real battery
management system protects its cells by itself; the brain is a separate layer.
World side: the grid brain never imports this file.
"""

from __future__ import annotations

import math

from dream_city.power_equipment.datasheet_reader import clamp, follow


class Battery:
    """A grid battery: one power rating, one energy store, hard 10-90 % limits.

    sheet  bridge/settings/grid.yaml battery: (the datasheet)
    soc    where it starts (default: the datasheet's initial_soc)
    """

    def __init__(self, sheet: dict, soc: float | None = None):
        self.power_mw = float(sheet["power_mw"])
        self.capacity_mwh = float(sheet["energy_mwh"])
        self.round_trip = float(sheet["round_trip_efficiency"])
        self.eta = math.sqrt(self.round_trip)              # each way
        self.soc_min, self.soc_max = (float(x) for x in sheet["soc_limits"])
        self.tau = float(sheet["response_time_constant_s"])
        self.soc = clamp(float(sheet["initial_soc"]) if soc is None else float(soc), self.soc_min, self.soc_max)
        self.request_mw = 0.0
        self.output_mw = 0.0                                # + discharging
        # Counters: energy through the inverter and energy lost as heat.
        self.charged_mwh = 0.0                              # taken from the grid
        self.discharged_mwh = 0.0                           # given to the grid
        self.loss_mwh = 0.0

    @property
    def energy_mwh(self) -> float:
        """Energy stored now."""
        return self.soc * self.capacity_mwh

    def request(self, mw: float) -> float:
        """The brain asks for a power (+ discharge, - charge). Clipped to the rating."""
        self.request_mw = clamp(float(mw), -self.power_mw, self.power_mw)
        return self.request_mw

    # ═══════════════════════════════════════════════════════════════════
    # The hard limits: how much it can give or take in the next dt seconds
    # ═══════════════════════════════════════════════════════════════════

    def max_discharge_mw(self, dt: float) -> float:
        """The most it can deliver for dt seconds without going below soc_min."""
        room_mwh = (self.soc - self.soc_min) * self.capacity_mwh
        return min(self.power_mw, room_mwh * self.eta / (dt / 3600.0))

    def max_charge_mw(self, dt: float) -> float:
        """The most it can take for dt seconds without going above soc_max."""
        room_mwh = (self.soc_max - self.soc) * self.capacity_mwh
        return min(self.power_mw, room_mwh / self.eta / (dt / 3600.0))

    # ═══════════════════════════════════════════════════════════════════
    # One physics sub-step
    # ═══════════════════════════════════════════════════════════════════

    def step(self, dt: float) -> float:
        """Follow the request (inverter lag ~0.2 s) inside the hard limits; returns the power (MW)."""
        low, high = -self.max_charge_mw(dt), self.max_discharge_mw(dt)
        self.output_mw = clamp(follow(self.output_mw, clamp(self.request_mw, low, high), dt, self.tau), low, high)
        hours = dt / 3600.0
        if self.output_mw >= 0:                             # discharging: the store pays a bit extra
            drawn = self.output_mw * hours / self.eta
            self.discharged_mwh += self.output_mw * hours
            self.loss_mwh += drawn - self.output_mw * hours
            stored_change = -drawn
        else:                                               # charging: the store keeps a bit less
            taken = -self.output_mw * hours
            self.charged_mwh += taken
            self.loss_mwh += taken * (1.0 - self.eta)
            stored_change = taken * self.eta
        # WHY clamp again: floating-point rounding must not push it a hair past a limit.
        self.soc = clamp(self.soc + stored_change / self.capacity_mwh, self.soc_min, self.soc_max)
        return self.output_mw
