"""The world, second by second: the city's loads, the equipment and a controller (world side).

run() moves the world forward one second at a time:

  1. EVENTS   anything scheduled for this second happens (a reactor trip, a repair...)
  2. CITY     each area's demand and each house tile's rooftop solar this second
  3. PHYSICS  the equipment moves in its sub-steps (10 x 0.1 s)
  4. BRAIN    the meters and the equipment's status go to the controller; the
              Command it returns is applied for the next second

The controller is passed in as a plain function: the world never imports the
brain and the brain never imports the world. Only the grid_interface messages
(MeterReading, GridStatus, Command) cross between them.
World side: the grid brain never imports this file.
"""

from __future__ import annotations

from typing import Callable

import pandas as pd

SECOND = pd.Timedelta(seconds=1)


def run(equipment, controller: Callable, start_utc, seconds: int, city_at: Callable,
        events: dict | None = None, record: Callable | None = None) -> pd.Timestamp:
    """Run `seconds` seconds from `start_utc`; returns the moment it stopped (UTC).

    equipment   a grid.GridEquipment
    controller  controller(meters, status) -> Command (the grid brain, or anything else)
    city_at     city_at(t_utc) -> (demand_kw by area, solar_kw by house tile[, fault_kw by area])
    events      second number -> list of functions f(equipment), run at the start of that second
    record      record(t_utc, equipment, meters, status, command), called after every second
    """
    events = events or {}
    substeps = max(1, round(1.0 / equipment.dt))
    t = pd.Timestamp(start_utc)
    for k in range(int(seconds)):
        for happen in events.get(k, ()):
            happen(equipment)
        city = city_at(t)
        demand, solar = city[0], city[1]
        faults = city[2] if len(city) > 2 else None
        for _ in range(substeps):
            equipment.substep(demand, solar, faults)
        t = t + SECOND
        meters, status = equipment.meter_reading(t), equipment.status(t)
        command = controller(meters, status)
        equipment.apply(command)
        if record is not None:
            record(t, equipment, meters, status, command)
    return t
