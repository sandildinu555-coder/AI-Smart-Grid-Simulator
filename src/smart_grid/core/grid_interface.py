"""The brain <-> world messages: plain data and nothing else.

The grid brain (smart_grid.grid_brain) and the world (the city and the
simulated equipment in smart_grid.grid_assets) never import each other. Every
second the world sends the brain a MeterReading and a GridStatus, and the
brain answers with a Command. These three kinds of message are the whole
conversation, so this module imports nothing from either side.

Units: kW for the city's meters (like the meter log), MW and MWh for the
grid's equipment (like its datasheets, config/grid.yaml), Hz, seconds, and
fractions 0..1. Signs: storage power is + when it DISCHARGES into the grid.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Mapping

# The data center's three ways of running (Command.data_center, GridStatus.data_center_mode).
DC_NORMAL, DC_PAUSED, DC_BACKUP = "normal", "pause_training", "backup"


@dataclass(frozen=True)
class MeterReading:
    """What the utility's meters show this second.

    area_kw            net power through each area's breaker, kW (+ = drawn
                       from the grid; a house tile goes negative when its
                       roofs export). 0.0 while the breaker is open.
    total_demand_kw    everything the connected customers use now (gross)
    rooftop_solar_kw   rooftop solar feeding the grid now (after curtailment)
    """
    time_utc: datetime
    area_kw: Mapping[str, float]
    total_demand_kw: float
    rooftop_solar_kw: float


@dataclass(frozen=True)
class FlywheelStatus:
    """One flywheel bank this second. speed is a fraction of its maximum speed."""
    name: str
    role: str                       # "lead" or "reserve"
    speed: float
    power_mw: float                 # + discharging into the grid
    energy_mwh: float               # stored now (E = 1/2 I w^2)
    rated_mw: float
    warning: bool                   # above its warning speed (or below its low warning)


@dataclass(frozen=True)
class GridStatus:
    """The utility's own equipment this second."""
    time_utc: datetime
    frequency_hz: float
    rocof_hz_s: float
    nuclear_mw: float               # electric output now
    nuclear_setpoint_mw: float      # what the brain last asked for
    nuclear_reactor_mw: float       # the reactor's own (slow) power
    nuclear_bypass_mw: float        # steam dumped to the condenser now
    nuclear_tripped: bool
    battery_mw: float               # + discharging
    battery_soc: float              # 0..1
    flywheels: tuple                # FlywheelStatus for every bank
    breakers_closed: Mapping[str, bool]
    on_backup: Mapping[str, bool]   # areas their own backup generators carry now
    data_center_mode: str           # DC_NORMAL, DC_PAUSED or DC_BACKUP
    curtailed_kw: float             # rooftop solar switched off by the brain
    armed_on_reactor_trip: tuple = ()   # what protection will do by itself if the reactor trips
    blackout: bool = False          # the grid has collapsed: nobody has grid power
    repaired_areas: tuple = ()      # areas the repair crew reports fixed: safe to reconnect


@dataclass(frozen=True)
class Command:
    """What the brain asks for this second. None or empty = no change.

    The equipment decides what is physically possible: a request outside a
    datasheet limit is clipped to the limit, never obeyed blindly.
    """
    nuclear_setpoint_mw: float | None = None
    battery_mw: float | None = None                     # + discharge, - charge
    flywheel_mw: Mapping[str, float] | None = None      # bank name -> setpoint, + discharge
    curtail_kw: float | None = None                     # how much rooftop solar to switch off
    open_breakers: tuple = ()
    close_breakers: tuple = ()
    data_center: str | None = None                      # DC_NORMAL, DC_PAUSED or DC_BACKUP
    # A remedial action scheme: areas protection disconnects BY ITSELF the instant
    # the reactor trips, faster than any brain can act (the data center goes to
    # its own generators, any other area is opened). None = keep the armed set.
    arm_on_reactor_trip: tuple | None = None
    notes: tuple = field(default=())                    # the decisions behind it, for the log
