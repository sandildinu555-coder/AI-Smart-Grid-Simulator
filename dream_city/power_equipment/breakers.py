"""One breaker per area, the backup generators, and the data center's options (world side).

Areas (bridge/settings/grid.yaml breakers:): 20 house tiles (homes_01 .. homes_20),
hospital, police, school, town_hall, mall, data_center. Opening an area's
breaker cuts it off the grid:
  - A house tile loses its homes' supply AND its rooftop solar: inverters must
    stop when the grid is gone (anti-islanding, IEEE 1547). Its meter reads 0.
    So cutting a tile that is exporting at noon makes a shortage WORSE.
  - The hospital, police and town hall start their backup generators. After
    start_delay_s (10 s, NFPA 110 Type 10) the building has power again, off
    the grid. During those 10 s it is dark (counted as energy not delivered).
  - The data center's UPS carries its servers while its diesels start
    (ASSUMPTION), so its whole load leaves the grid at once and no computing is lost.
The data center can also PAUSE its training jobs (half its server load,
ASSUMPTION). Its load ramps down over pause_time_s, and inference (the live
requests) never pauses. The paused work is deferred, not lost: it is counted.

Counted per area: energy not delivered (kWh: customers without power),
energy carried by backup generators (kWh), and time disconnected (s).
World side: the grid brain never imports this file.
"""

from __future__ import annotations

from bridge.city_ai_messages import DC_BACKUP, DC_NORMAL, DC_PAUSED
from dream_city.power_equipment.datasheet_reader import clamp

DATA_CENTER = "data_center"


def area_names(sheet: dict) -> list[str]:
    """Every area with a breaker: house tiles, then the facilities, then the data center."""
    tiles = [f"homes_{i:02d}" for i in range(1, int(sheet["house_tiles"]) + 1)]
    return tiles + list(sheet["facilities"]) + [DATA_CENTER]


class BackupGenerator:
    """A building's own generator: off -> starting (start_delay_s) -> running.
    With a UPS, the building is carried from the first moment (the UPS bridges the start)."""

    def __init__(self, start_delay_s: float, ups: bool = False):
        self.start_delay_s = float(start_delay_s)
        self.ups = bool(ups)
        self.state = "off"
        self.timer_s = 0.0

    def start(self):
        if self.state == "off":
            self.state, self.timer_s = "starting", 0.0

    def stop(self):
        self.state, self.timer_s = "off", 0.0

    def step(self, dt: float):
        if self.state == "starting":
            self.timer_s += dt
            if self.timer_s >= self.start_delay_s:
                self.state = "running"

    @property
    def carrying(self) -> bool:
        """Is the building powered by it (or by its UPS while it starts)?"""
        return self.state == "running" or (self.state == "starting" and self.ups)


class Breakers:
    """Every area's breaker, the backup generators and the data center's mode.

    sheet  bridge/settings/grid.yaml breakers: (the datasheet)
    """

    def __init__(self, sheet: dict):
        self.areas = area_names(sheet)
        self.closed = {area: True for area in self.areas}
        self.backup = {name: BackupGenerator(spec["start_delay_s"], spec.get("ups_ride_through", False))
                       for name, spec in sheet["backup_generators"].items()}
        dc = sheet["data_center"]
        self.training_share = float(dc["training_share"])
        self.pause_time_s = float(dc["pause_time_s"])
        self.dc_mode = DC_NORMAL
        self.pause_level = 0.0                 # 0 = all training running, 1 = all paused
        self.flows_kw = {area: 0.0 for area in self.areas}
        self.connected_demand_kw = 0.0         # gross use of everyone connected now
        self.connected_solar_kw = 0.0          # rooftop solar of the connected tiles now
        self.unserved_kwh = {area: 0.0 for area in self.areas}
        self.backup_kwh = {area: 0.0 for area in self.areas}
        self.open_s = {area: 0.0 for area in self.areas}
        self.deferred_kwh = 0.0                # data center computing paused (to be done later)

    # ------------------------------------------------------------------ commands

    def open(self, area: str):
        self._check(area)
        self.closed[area] = False

    def close(self, area: str):
        """Reconnect an area. Its backup generator stops: it is back on the grid.
        Closing the data center's breaker also ends backup mode."""
        self._check(area)
        self.closed[area] = True
        if area in self.backup:
            self.backup[area].stop()
        if area == DATA_CENTER and self.dc_mode == DC_BACKUP:
            self.dc_mode = DC_NORMAL

    def set_data_center(self, mode: str):
        """DC_NORMAL, DC_PAUSED (pause training) or DC_BACKUP (its own generators)."""
        if mode not in (DC_NORMAL, DC_PAUSED, DC_BACKUP):
            raise ValueError(f"unknown data center mode {mode!r}")
        if mode == DC_BACKUP:
            self.closed[DATA_CENTER] = False          # off the grid; UPS + diesels carry it
        elif self.dc_mode == DC_BACKUP:
            self.closed[DATA_CENTER] = True
            self.backup[DATA_CENTER].stop()
            if mode == DC_PAUSED:
                # WHY at once: it pauses its jobs while still on its own generators, then
                # reconnects at half load. Coming back at full load would re-create the shortage.
                self.pause_level = 1.0
        self.dc_mode = mode

    def _check(self, area: str):
        if area not in self.closed:
            raise KeyError(f"no breaker for area {area!r}")

    # ------------------------------------------------------------------ one physics sub-step

    def step(self, dt: float, demand_kw: dict, solar_kw: dict, grid_up: bool = True, fault_kw: dict | None = None) -> dict:
        """Who is connected and what flows: the net kW each area draws from the grid.

        demand_kw  each area's gross use this moment (kW): what its customers want
        solar_kw   each house tile's rooftop solar this moment (kW, after curtailment)
        grid_up    False during a blackout: nobody gets grid power
        fault_kw   an area's FAULT (a short circuit), kW. It draws power only while its
                   circuit is connected; isolated, it is dead. It is never counted as
                   energy delivered or not delivered: it isn't anyone's use.
        """
        fault_kw = fault_kw or {}
        hours = dt / 3600.0
        target = 1.0 if self.dc_mode == DC_PAUSED else 0.0
        step_size = dt / self.pause_time_s if self.pause_time_s > 0 else 1.0
        self.pause_level = clamp(self.pause_level + clamp(target - self.pause_level, -step_size, step_size), 0.0, 1.0)

        self.connected_demand_kw = self.connected_solar_kw = 0.0
        for area in self.areas:
            use = float(demand_kw.get(area, 0.0))
            if area == DATA_CENTER:
                paused = use * self.training_share * self.pause_level
                self.deferred_kwh += paused * hours
                use -= paused
            connected = self.closed[area] and grid_up
            generator = self.backup.get(area)
            if connected:
                if generator is not None and generator.state != "off":
                    generator.stop()
                sun = float(solar_kw.get(area, 0.0))
                self.flows_kw[area] = use + float(fault_kw.get(area, 0.0)) - sun
                self.connected_demand_kw += use
                self.connected_solar_kw += sun
                continue
            # Off the grid: its solar stops too (anti-islanding); a backup generator may carry it.
            self.flows_kw[area] = 0.0
            self.open_s[area] += dt
            if generator is not None:
                generator.start()
                generator.step(dt)
                if generator.carrying:
                    self.backup_kwh[area] += use * hours
                    continue
            self.unserved_kwh[area] += use * hours
        return dict(self.flows_kw)

    def on_backup(self) -> dict:
        return {area: (area in self.backup and self.backup[area].carrying) for area in self.areas}
