"""Algorithm 2: the grid brain's control algorithm. Plan the day, then dispatch every second.

LOOP A: THE PLANNER (once a day, at 00:00 Houston)
    The 24-hour forecast (Algorithm 1) becomes a plan:
      - how many reactor modules run today (one if the peak fits in one module:
        starting or stopping a module takes hours, so only the planner decides);
      - a nuclear schedule inside the running modules' limits (50-100 % of rated);
      - a battery plan: rest at 50-60 %, charge to 80 % before the evening peak;
      - each area's NORMAL level for every hour (to recognise a fault).

LOOP B: THE DISPATCHER (every second)
    It measures (MeterReading + GridStatus), then climbs a ladder:

    SAFETY LIMITS   what each machine may still do without breaking a limit:
                    frequency inside its safe band, flywheel speeds inside their
                    band, battery 10-90 % and within its rating. No command breaks these.
                    The battery's own rules sit inside them: 30-80 % normally,
                    10-90 % only in an EMERGENCY.
    LOCATE/ISOLATE  an area whose meter jumped abnormally is cut off FIRST.
                    WHY first: covering a fault with more power only feeds it.
    SURPLUS         flywheels absorb -> battery charges -> reactor ramps down
                    (steam bypass for speed) -> rooftop solar is curtailed (last)
    SHORTAGE        flywheels release -> battery discharges -> reactor ramps up
                    -> EXTREME EVENT: data center (pause training, then its own
                    generators) -> shed the mall -> shed house tiles one at a time,
                    rotating -> LAST RESORT: only the never-shed buildings stay on
    RESTORE         when calm and there is room: reconnect one area at a time,
                    the most important first
    ENERGY CHAIN    after an event the battery refills the flywheels to 70 % (only
                    above its 30 % floor), and the grid refills the battery. Never
                    flywheel -> battery.
    PROTECTION      a scheme stays armed: if the whole plant trips, the data center
                    goes to its own generators in the same instant. If ONE module's
                    output is more than storage and the other module can cover at
                    once, the same scheme is armed for a single module trip.

Every decision goes to the decision log with its time, reason and numbers:
    "14:03:22 isolated house tile 7: +4.8 MW jump, 9.6x normal"

Brain side: it sees the world only through MeterReading and GridStatus and acts
only through Command (bridge.city_ai_messages). It reads only
smart_grid_ai/data_for_the_ai/, smart_grid_ai/settings/brain.yaml and bridge/settings/grid.yaml.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from bridge.city_ai_messages import (ALERT, DC_BACKUP, DC_NORMAL, DC_PAUSED, EMERGENCY, NORMAL, Command,
                                            GridStatus, MeterReading)

# A reactor module's states, as GridStatus reports them (bridge.city_ai_messages.ModuleStatus).
RUNNING, LOADING, UNLOADING, TRIPPED = "running", "loading", "unloading", "tripped"


def area_label(area: str) -> str:
    """'homes_07' -> 'house tile 7', 'town_hall' -> 'town hall' (for the decision log)."""
    if area.startswith("homes_"):
        return f"house tile {int(area.split('_')[1])}"
    return area.replace("_", " ")


def clamp(value: float, low: float, high: float) -> float:
    return min(max(value, low), high)


def load_brain_files(config: dict) -> dict:
    """Everything the brain reads from smart_grid_ai/data_for_the_ai/ and nuclear_forecaster/trained_model/: its meter log,
    its weather forecasts, its area meters and its saved forecaster (Algorithm 1)."""
    from smart_grid_ai.ai_data_loader import load_area_meters, load_meter_log, load_weather_forecast
    from smart_grid_ai.nuclear_forecaster.nuclear_forecaster import load_forecaster
    return {"log": load_meter_log(config), "forecast": load_weather_forecast(config),
            "areas": load_area_meters(config), "model": load_forecaster()}


# ═══════════════════════════════════════════════════════════════════════════
# LOOP A's OUTPUT: the day plan
# ═══════════════════════════════════════════════════════════════════════════

@dataclass
class DayPlan:
    """One day's plan: 24 hourly values, read in between by straight lines.

    need_mw     the forecast: what the reactor and storage must supply
    nuclear_mw  the reactor schedule, inside the running modules' [minimum, rated]
    battery_mw  the battery plan (+ discharge, - charge)
    soc_target  the bottom of the battery's planned band during each hour
    soc_high    the top of that band (the planner brings it back inside the band)
    normal_kw   area -> its normal level for each LOCAL hour 0..23 (kW)
    modules     how many reactor modules run today
    """
    issue_utc: pd.Timestamp
    need_mw: np.ndarray
    nuclear_mw: np.ndarray
    battery_mw: np.ndarray
    soc_target: np.ndarray
    normal_kw: dict
    summary: str = ""
    soc_high: np.ndarray | None = None
    modules: int = 1

    def at(self, t_utc) -> tuple[float, float, float, float, float]:
        """(need, nuclear, battery, band bottom, band top) at moment t. Each hour's value
        sits in the middle of its hour; between middles, a straight line."""
        hours = (pd.Timestamp(t_utc) - self.issue_utc) / pd.Timedelta(hours=1) - 0.5
        x = np.arange(len(self.need_mw))
        high = self.soc_target if self.soc_high is None else self.soc_high
        return (float(np.interp(hours, x, self.need_mw)), float(np.interp(hours, x, self.nuclear_mw)),
                float(np.interp(hours, x, self.battery_mw)), float(np.interp(hours, x, self.soc_target)),
                float(np.interp(hours, x, high)))


@dataclass
class Cut:
    """An area the brain has disconnected, and why."""
    since: pd.Timestamp
    why: str                    # "isolated" (its own fault), "shed", "last resort"
    load_kw: float              # what it drew just before


@dataclass
class Measured:
    """STEP 0's numbers for this second (MW unless named otherwise)."""
    hz: float
    net_load: float             # what the connected town draws from the grid, net of its rooftops
    curtailed: float            # rooftop solar switched off now
    solar_fed: float            # rooftop solar feeding the grid now
    nuclear: float
    tripped: bool               # the whole plant is out
    battery: float
    soc: float
    banks: tuple                # FlywheelStatus for every bank
    modules: tuple = ()         # ModuleStatus for every reactor module


@dataclass
class Rooms:
    """STEP 1: what each machine may still do this second without breaking a limit."""
    battery_out: float          # MW it may discharge
    battery_in: float           # MW it may charge
    bank_out: dict              # bank -> MW it may release
    bank_in: dict               # bank -> MW it may absorb
    nuclear_max: float          # what the running modules can make (0 once the plant is out)
    battery_floor: float        # the state of charge it may go down to now (30 %, or 10 % in an emergency)


class GridBrain:
    """Sandil's grid brain: Loop A (planner) and Loop B (dispatcher).

    config       smart_grid_ai/settings/brain.yaml (load_brain_config())
    datasheets   bridge/settings/grid.yaml (load_grid_datasheets()): its own equipment
    forecast_fn  forecast_fn(issue_utc) -> 24 values of nuclear_needed (kW); default:
                 the saved forecaster on smart_grid_ai/data_for_the_ai/ (Algorithm 1)
    normal_fn    normal_fn(issue_utc) -> area -> 24 normal levels (kW); default:
                 the median of each local hour over the last 28 days of area meters
    data         its data files, already loaded (load_brain_files()), to share between brains
    """

    def __init__(self, config: dict, datasheets: dict, forecast_fn=None, normal_fn=None, data: dict | None = None):
        c = config["controller"]
        self.zone = config["site"]["timezone"]
        self.brain_config = config
        self.c = c
        # Its own equipment, from the datasheets (the brain's knowledge, not the machines).
        nuc, bat, fly, grid = datasheets["nuclear_plant"], datasheets["battery"], datasheets["flywheels"], datasheets["grid"]
        # ONE module's limits (the plant is n_modules of them).
        self.n_modules = int(nuc["modules"])
        self.mod_rated = float(nuc["module_rated_mw"])
        self.mod_min = self.mod_rated * float(nuc["min_fraction"])
        self.mod_lowest = max(self.mod_min - self.mod_rated * float(nuc["bypass_fraction"]), 0.0)
        self.mod_step = self.mod_rated * float(nuc["step_fraction"])
        self.mod_ramp_s = self.mod_rated * float(nuc["ramp_fraction_per_min"]) / 60.0
        # The RUNNING plant's limits (updated every second from GridStatus.modules).
        self._set_plant(running=self.n_modules)
        self.bat_power = float(bat["power_mw"])
        self.bat_capacity = float(bat["energy_mwh"])
        self.soc_min, self.soc_max = (float(x) for x in bat["soc_limits"])      # the datasheet's HARD limits
        b = c["battery"]
        self.rest_band = tuple(float(x) for x in b["rest_band"])
        self.soc_floor, self.soc_floor_emergency = float(b["normal_floor"]), max(float(b["emergency_floor"]), self.soc_min)
        self.soc_ceiling = min(float(b["normal_ceiling"]), self.soc_max)
        self.speed_low, self.speed_high = (float(x) for x in fly["speed_band"])
        self.speed_normal = float(fly["normal_speed"])
        self.speed_warn, self.speed_warn_low = float(fly["warning_speed"]), float(fly["low_warning_speed"])
        self.standby_loss = float(fly["standby_loss_fraction"])      # of each bank's rating, always
        self.normal_band = tuple(float(x) for x in grid["frequency_hz"]["normal_band"])
        self.f0 = float(grid["nominal_hz"])
        self.training_share = float(datasheets["breakers"]["data_center"]["training_share"])
        tiles = int(datasheets["breakers"]["house_tiles"])
        self.tiles = [f"homes_{i:02d}" for i in range(1, tiles + 1)]
        p = c["priorities"]
        self.protected = set(p["protected"])
        self.school = p["school"]
        self.never_shed = self.protected | {self.school}
        self.dc, self.mall = p["data_center"], p["mall"]
        self.arm = tuple(p["arm_on_reactor_trip"])
        self.arm_module = tuple(p.get("arm_on_module_trip", ()))
        self.alarm_band = tuple(float(x) for x in c["safety"]["frequency_alarm_hz"])

        self.forecast_fn = forecast_fn or self._forecast_from_data
        self.normal_fn = normal_fn or self._normals_from_data
        self._data = data                      # the brain's data files (loaded on first use if not given)

        # Memory between seconds.
        self.plan: DayPlan | None = None
        self.error_ema = 0.0                   # the forecast's miss, smoothed (the reactor follows it)
        self.history = {}                      # area -> its meter over the last seconds (for LOCATE)
        self.cut: dict[str, Cut] = {}          # areas the brain has opened, and why
        self.dc_cut = None                     # (mode, since, load_kw) when the brain cut the data center
        self.rotation = 0                      # where the next house tile to shed is in the rotation
        self.last_switch = None                # when the brain last opened or closed anything
        self.last_shed = None
        self.last_isolate = None               # when the brain last isolated a fault
        self.alarm_since = None                # when the frequency left the alarm band (low side)
        self.calm_since = None                 # since when the frequency sits in its normal band
        self.last_t = None
        self.resting = set()                   # flywheel banks resting after their low warning
        self.topped = set()                    # flywheel banks that reached their high warning
        self.switched_off = False              # the final last-resort switch-off has happened
        self.curtail_episode = None            # an ongoing curtailment episode (for the log)
        self.steam_episode = None              # an ongoing steam-bypass episode (for the log)
        self.last_resort = False
        self.tripped_seen = False
        self.tripped_modules = set()           # modules the brain has seen trip
        self.emergency_until = None            # the brain stays in EMERGENCY until this moment
        self.emergency = False
        self.deficit_seen = False              # last second, the reactor couldn't cover the load
        self.refill_mw = 0.0                   # what the battery is giving the flywheels this second
        self.parking_allowed = True            # may the battery take a planned charge this second?
        self.measured_need_kw = None           # what the meters showed last second (the planner's fallback)
        self.log: list[str] = []
        self.records: list[dict] = []

    # ═══════════════════════════════════════════════════════════════════
    # The decision log
    # ═══════════════════════════════════════════════════════════════════

    def note(self, t, action: str, text: str, area: str | None = None, mw: float | None = None):
        """One decision: '14:03:22 isolated house tile 7: +4.8 MW jump, 9.6x normal'."""
        local = pd.Timestamp(t).tz_convert(self.zone)
        line = f"{local:%H:%M:%S} {text}"
        self.log.append(line)
        self.records.append({"time_utc": pd.Timestamp(t), "local": f"{local:%Y-%m-%d %H:%M:%S}", "action": action,
                             "area": area, "mw": mw, "text": text})

    # ═══════════════════════════════════════════════════════════════════
    # LOOP A — THE PLANNER (once a day at 00:00): forecast -> schedule
    # ═══════════════════════════════════════════════════════════════════

    def plan_day(self, issue_utc, forecast_kw=None) -> DayPlan:
        """Turn the day's 24-hour forecast into a module count, a reactor schedule and a battery plan.

        1. The forecast: nuclear_needed for 00:00-23:00 (Algorithm 1).
        2. The modules: as few as carry the forecast peak + one_module_margin.
           WHY as few as possible: each running module adds its 50 % floor, and a
           high floor at midday means rooftop solar switched off.
        3. The battery plan, as a BAND of state of charge: rest at 50-60 %; over
           the charge_hours before the forecast peak, rise to 80 %; after the
           peak, come back down. In the keep_high_hours before the peak the band's
           top is 80 %, so surplus solar soaked up then is kept for the peak.
           Its planned power is the change of the band's bottom per hour.
        4. The reactor schedule: need - battery plan, held inside the running
           modules' [50 %, 100 %]. Hours below the floor will be a SURPLUS: the
           battery charges (up to 80 %), then rooftop solar is curtailed.
        5. Each area's normal level for every hour (for LOCATE).
        """
        issue = pd.Timestamp(issue_utc)
        note = ""
        if forecast_kw is None:
            try:
                forecast_kw = self.forecast_fn(issue)
            except (ValueError, KeyError, IndexError) as error:
                # WHY a fallback: the forecaster needs a week of meters (168 h) before the
                # day. On the very first days of the data there is none yet: plan flat at
                # what the meters show now, and let the dispatcher's feedback do the rest.
                if self.measured_need_kw is None:
                    raise
                forecast_kw = np.full(24, self.measured_need_kw)
                note = f" [no forecast yet ({type(error).__name__}): flat at the measured need]"
        need = np.asarray(forecast_kw, dtype=float) / 1000.0
        b, pc = self.c["battery"], self.c["planner"]
        margin = 1.0 + float(pc.get("one_module_margin", 0.0))
        modules = next((n for n in range(1, self.n_modules + 1) if need.max() * margin <= n * self.mod_rated),
                       self.n_modules)
        rest_low, rest_high = self.rest_band
        top = float(b["before_peak"])
        low, high = np.full(len(need), rest_low), np.full(len(need), rest_high)
        peak = int(np.argmax(need))
        ramp = max(int(b["charge_hours"]), 1)
        keep = int(b.get("keep_high_hours", 0))
        for h in range(len(need)):
            if peak - ramp <= h <= peak:                 # charging toward the peak, holding at the peak
                low[h] = rest_low + (top - rest_low) * min(1.0, (h - peak + ramp) / ramp)
            elif peak < h <= peak + ramp:                # coming back down after it
                low[h] = top - (top - rest_low) * (h - peak) / ramp
            high[h] = max(high[h], low[h])
            if peak - keep <= h <= peak:
                high[h] = max(high[h], top)
        previous = np.concatenate([[low[0]], low[:-1]])
        battery = (previous - low) * self.bat_capacity             # MW: + discharge when the band falls
        floor, rated = modules * self.mod_min, modules * self.mod_rated
        nuclear = np.clip(need - battery, floor, rated)
        below = int((need - battery < floor).sum())
        local_peak = (issue + pd.Timedelta(hours=peak)).tz_convert(self.zone)
        summary = (f"plan: need {need.min():.1f}-{need.max():.1f} MW (peak {need.max():.1f} at {local_peak:%H:%M}), "
                   f"{modules} of {self.n_modules} reactor modules ({rated:.1f} MW, floor {floor:.1f} MW), "
                   f"reactor {nuclear.min():.1f}-{nuclear.max():.1f} MW, battery to {low.max():.0%} by "
                   f"{local_peak:%H:%M}, {below} h below the floor{note}")
        try:
            normals = self.normal_fn(issue)
        except ValueError:
            # WHY: on the first days of the data there are no area meters yet. Then "normal"
            # is the anomaly rule's floor (normal_floor_kw): only a big jump counts as a fault.
            normals = {}
        self.plan = DayPlan(issue, need, nuclear, battery, low, normals, summary, high, modules)
        self.note(issue, "plan", summary, mw=float(need.max()))
        return self.plan

    def _forecast_from_data(self, issue):
        from smart_grid_ai.nuclear_forecaster.nuclear_forecaster import forecast_day, load_forecaster
        data = self._load_data()
        past = data["log"][data["log"].index < issue]             # WHY: nothing after midnight, ever
        return forecast_day(data["model"], past, data["forecast"], issue).to_numpy()

    def _normals_from_data(self, issue):
        from smart_grid_ai.ai_data_loader import normal_levels
        return normal_levels(self._load_data()["areas"], issue, self.zone, int(self.c["planner"]["normal_days"]))

    def _load_data(self):
        if self._data is None:
            self._data = load_brain_files(self.brain_config)
        return self._data

    def _plan_if_new_day(self, t):
        """Run LOOP A when the local day changes (and at the very start)."""
        local = pd.Timestamp(t).tz_convert(self.zone)
        if self.plan is None or self.plan.issue_utc.tz_convert(self.zone).date() != local.date():
            midnight = local.normalize().tz_convert("UTC")
            self.plan_day(midnight)

    # ═══════════════════════════════════════════════════════════════════
    # LOOP B — THE DISPATCHER (every second)
    # ═══════════════════════════════════════════════════════════════════

    def step(self, meters: MeterReading, status: GridStatus) -> Command:
        """One second: measure, climb the ladder, return the Command."""
        t = pd.Timestamp(meters.time_utc)
        dt = 1.0 if self.last_t is None else max((t - self.last_t).total_seconds(), 1e-6)
        self.last_t = t
        self.measured_need_kw = sum(meters.area_kw.values()) + status.curtailed_kw
        self._plan_if_new_day(t)
        out = {"open": [], "close": [], "dc": None, "arm": None, "arm_module": None}

        # ═══════════════════════════════════════════════════════════════
        # STEP 0 — MEASURE
        # ═══════════════════════════════════════════════════════════════
        m = Measured(hz=status.frequency_hz, net_load=sum(meters.area_kw.values()) / 1000.0,
                     curtailed=status.curtailed_kw / 1000.0, solar_fed=meters.rooftop_solar_kw / 1000.0,
                     nuclear=status.nuclear_mw, tripped=status.nuclear_tripped, battery=status.battery_mw,
                     soc=status.battery_soc, banks=status.flywheels, modules=status.modules)
        self._plant_from_status(m)
        if status.blackout:
            if not self.records or self.records[-1]["action"] != "blackout":
                self.note(t, "blackout", "BLACKOUT: the grid has collapsed; nothing left to dispatch")
            return Command()
        if set(status.armed_on_reactor_trip) != set(self.arm):
            out["arm"] = self.arm
            self.note(t, "arm", "armed: if the whole plant trips, protection sends the data center to its "
                                "own generators in the same instant")
        for mod in m.modules:
            if mod.state == TRIPPED and mod.name not in self.tripped_modules:
                self.tripped_modules.add(mod.name)
                if not m.tripped:
                    how = ("the armed scheme sent the data center to its own generators"
                           if status.data_center_mode == DC_BACKUP else "the data center stays on the grid")
                    self.note(t, "trip", f"REACTOR {mod.name.replace('_', ' ').upper()} TRIPPED: {how}; the other "
                                         f"module ({self.rated:.1f} MW now) and storage hold the grid")
        if m.tripped and not self.tripped_seen:
            self.tripped_seen = True
            how = ("the armed scheme sent the data center to its own generators" if status.data_center_mode == DC_BACKUP
                   else "no scheme was armed: the data center is still on the grid")
            self.note(t, "trip", f"REACTOR TRIPPED: {how}; storage holds the grid")

        # ═══════════════════════════════════════════════════════════════
        # STEP 1 — SAFETY LIMITS: what each machine may still do
        # ═══════════════════════════════════════════════════════════════
        self._update_timers(t, m, dt)
        self._update_emergency(t, m, status)
        rooms = self._rooms(m)
        out["arm_module"] = self._module_scheme(t, m, rooms, status)

        # ═══════════════════════════════════════════════════════════════
        # STEP 2 — EXTREME EVENT 1-2: LOCATE an abnormal jump, ISOLATE it
        # ═══════════════════════════════════════════════════════════════
        out["open"] += self._locate_and_isolate(t, meters, status)

        # ═══════════════════════════════════════════════════════════════
        # STEP 3 — BALANCE: the SURPLUS ladder and the SHORTAGE ladder
        # ═══════════════════════════════════════════════════════════════
        bal = self._balance(t, m, rooms, dt)

        # ═══════════════════════════════════════════════════════════════
        # STEP 4 — EXTREME EVENT 3-6: data center, shed, never-shed, last resort
        # ═══════════════════════════════════════════════════════════════
        acted = self._extreme(t, m, rooms, bal, meters, status, out)

        # ═══════════════════════════════════════════════════════════════
        # STEP 5 — RESTORE (only when nothing is being cut this second)
        # ═══════════════════════════════════════════════════════════════
        if not acted and not out["open"]:
            self._restore(t, m, rooms, bal, meters, status, out)

        # ═══════════════════════════════════════════════════════════════
        # STEP 6 — THE COMMAND, checked against the safety limits once more
        # ═══════════════════════════════════════════════════════════════
        return self._command(m, rooms, bal, out, status)

    # ------------------------------------------------------------------ STEP 0-1: the plant now

    def _set_plant(self, running: int, fixed_mw: float = 0.0):
        """The running plant's limits from how many modules RUN (each at [floor, rated])
        plus the output of modules that are loading or unloading (fixed_mw: they follow
        their own ramp, the brain can't move them)."""
        self.running_modules = running
        self.rated = running * self.mod_rated + fixed_mw
        self.nuc_min = running * self.mod_min + fixed_mw
        self.nuc_lowest = running * self.mod_lowest + fixed_mw
        self.nuc_step = running * self.mod_step
        self.nuc_ramp_s = running * self.mod_ramp_s

    def _plant_from_status(self, m: Measured):
        """Which modules run this second (a utility always knows its own plant)."""
        if not m.modules:
            return                                   # an old-style status without modules: keep the datasheet's
        running = sum(mod.state == RUNNING for mod in m.modules)
        fixed = sum(mod.output_mw for mod in m.modules if mod.state in (LOADING, UNLOADING))
        self._set_plant(running, fixed)

    def _update_emergency(self, t, m: Measured, status: GridStatus):
        """EMERGENCY: a module tripped, the frequency outside its alarm band, the
        reactor unable to cover the load, or the brain cutting load. It lasts until
        calm_seconds after the last trigger. WHY it matters: only in an emergency may
        the battery use its last reserve (30 % -> 10 %) or fill up to 90 %."""
        cutting = any(cut.why in ("shed", "last resort") for cut in self.cut.values()) or self.dc_cut is not None
        trigger = (any(mod.state == TRIPPED for mod in m.modules) or m.tripped
                   or not self.alarm_band[0] <= m.hz <= self.alarm_band[1] or self.deficit_seen or cutting
                   or self._seconds_since(t, self.last_isolate) < float(self.c["restore"]["calm_seconds"]))
        if trigger:
            self.emergency_until = pd.Timestamp(t) + pd.Timedelta(seconds=float(self.c["restore"]["calm_seconds"]))
        self.emergency = self.emergency_until is not None and pd.Timestamp(t) <= self.emergency_until

    def _module_scheme(self, t, m: Measured, rooms: Rooms, status: GridStatus):
        """Arm 'data center to its own generators if ONE module trips' only while the
        biggest running module makes more than storage + the other modules' quick step
        can cover at once. Returns the new armed set, or None to keep it."""
        running = [mod for mod in m.modules if mod.state == RUNNING]
        want = ()
        if len(running) >= 2:
            biggest = max(mod.output_mw for mod in running)
            cover = sum(rooms.bank_out.values()) + rooms.battery_out + (len(running) - 1) * self.mod_step
            if biggest > cover:
                want = self.arm_module
        if set(status.armed_on_module_trip) == set(want):
            return None
        if want:
            self.note(t, "arm", f"armed: if one reactor module trips, the data center goes to its own generators "
                                f"(a module makes {max(mod.output_mw for mod in running):.1f} MW, storage and the "
                                f"other module cover only {cover:.1f} MW at once)")
        elif status.armed_on_module_trip:
            self.note(t, "arm", "disarmed the module-trip scheme: storage can cover one module's loss")
        return want

    # ------------------------------------------------------------------ STEP 1

    def _rooms(self, m: Measured) -> Rooms:
        """What each machine may still do. WHY stay off the edges: the brain
        aims inside the limits, so the machines' own hard limits never have to bite.
        A flywheel bank that reached its low warning (55 %) RESTS until it is back
        above flywheel_rest_until_speed (60 %); one that reached its warning (95 %)
        absorbs again only below 90 %. WHY: without that gap a bank hovering at an
        edge flips between "use me" and "don't" every second, and the grid shudders."""
        tiny = 1e-3
        d = self.c["dispatcher"]
        bank_out, bank_in = {}, {}
        for b in m.banks:
            if b.speed <= self.speed_warn_low:
                self.resting.add(b.name)
            elif b.speed >= float(d["flywheel_rest_until_speed"]):
                self.resting.discard(b.name)
            if b.speed >= self.speed_warn:
                self.topped.add(b.name)
            elif b.speed <= float(d["flywheel_absorb_again_speed"]):
                self.topped.discard(b.name)
            bank_out[b.name] = 0.0 if b.name in self.resting else b.rated_mw
            bank_in[b.name] = 0.0 if b.name in self.topped else b.rated_mw
        # THE BATTERY'S RULES: 30-80 % normally; only in an EMERGENCY 10-90 %.
        floor = self.soc_floor_emergency if self.emergency else self.soc_floor
        ceiling = self.soc_max if self.emergency else self.soc_ceiling
        return Rooms(battery_out=self.bat_power if m.soc > floor + tiny else 0.0,
                     battery_in=self.bat_power if m.soc < ceiling - tiny else 0.0,
                     bank_out=bank_out, bank_in=bank_in, nuclear_max=0.0 if m.tripped else self.rated,
                     battery_floor=floor)

    def _update_timers(self, t, m: Measured, dt: float):
        """Since when the frequency has been calm (normal band), or in alarm (low side)."""
        low_alarm = float(self.c["safety"]["frequency_alarm_hz"][0])
        self.alarm_since = (self.alarm_since or t) if m.hz < low_alarm else None
        calm = self.normal_band[0] <= m.hz <= self.normal_band[1]
        self.calm_since = (self.calm_since or t) if calm else None

    def _seconds_since(self, t, then) -> float:
        """Seconds since something last HAPPENED (a switch, a shed); never happened = forever."""
        return math.inf if then is None else (pd.Timestamp(t) - pd.Timestamp(then)).total_seconds()

    def _held_for(self, t, since) -> float:
        """Seconds a condition has HELD (calm, alarm); 0 if it doesn't hold now.
        WHY a separate function: for a condition, None means 'not now', not 'forever'."""
        return 0.0 if since is None else (pd.Timestamp(t) - pd.Timestamp(since)).total_seconds()

    # ------------------------------------------------------------------ STEP 2

    def _locate_and_isolate(self, t, meters: MeterReading, status: GridStatus) -> list[str]:
        """LOCATE: an area whose meter (a) jumped by more than jump_kw against its own
        last seconds AND (b) now reads more than times_normal x its normal for this hour.
        ISOLATE: open its breaker, even a protected building's (it has backup
        generators). Five or more areas rising together is the weather, not a fault."""
        a = self.c["anomaly"]
        hour = pd.Timestamp(t).tz_convert(self.zone).hour
        found = []
        for area, kw in meters.area_kw.items():
            if not status.breakers_closed.get(area, True):
                self.history.pop(area, None)
                continue
            past = self.history.setdefault(area, deque(maxlen=int(a["window_s"])))
            if len(past) >= 3:
                jump = kw - sum(past) / len(past)
                normal = max(self.plan.normal_kw.get(area, np.zeros(24))[hour], float(a["normal_floor_kw"]))
                if jump > float(a["jump_kw"]) and kw > float(a["times_normal"]) * normal:
                    found.append((area, jump, kw / normal))
            past.append(kw)
        if len(found) >= int(a["common_mode_areas"]):
            self.note(t, "common mode", f"{len(found)} areas rose together: the weather, not a fault")
            return []
        opened = []
        for area, jump, ratio in sorted(found, key=lambda x: -x[1]):
            self.cut[area] = Cut(pd.Timestamp(t), "isolated", meters.area_kw[area] - jump)
            self.history.pop(area, None)
            self.last_switch = self.last_isolate = t
            extra = " (it runs on its backup generators in 10 s)" if area in self.protected else ""
            self.note(t, "isolate", f"isolated {area_label(area)}: {jump / 1000:+.1f} MW jump, {ratio:.1f}x normal{extra}",
                      area=area, mw=jump / 1000)
            opened.append(area)
        return opened

    # ------------------------------------------------------------------ STEP 3

    def _balance(self, t, m: Measured, rooms: Rooms, dt: float) -> dict:
        """The SURPLUS and SHORTAGE ladders as one calculation.

        need      = what the town draws (with every rooftop on) + a small frequency
                    push. The reactor and the battery must supply it together.
        reactor   follows the PLAN plus the forecast's miss smoothed over ~2 min
                  (feedforward + feedback), plus anything the battery can't take.
        battery   covers what the reactor isn't making RIGHT NOW (it is fast), and
                  pays for refilling the flywheels (THE ENERGY CHAIN).
        flywheels cover whatever is left this very second (they are fastest).
        Below the reactor's floor (a SURPLUS): battery charges (up to 80 %) ->
        curtail rooftop solar -> only if no solar is left, steam bypass.
        Above what the running modules can ever give (or after a trip): a DEFICIT
        for STEP 4 (or a gap the battery can't carry for hold_minutes).
        NO PARKING: once the battery is at its planned target (or its 80 % ceiling),
        the reactor makes no extra for it: it is trimmed toward the need.
        THE LEAD BAND: a lead flywheel outside 65-75 % is brought back through the
        grid (the reactor's setpoint), never by the battery charging from it.
        """
        d = self.c["dispatcher"]
        need_plan, _, battery_plan, soc_low, soc_high = self.plan.at(t)
        calm = self._held_for(t, self.calm_since) >= float(self.c["restore"]["calm_seconds"]) and not self.cut_recent(t)

        # The flywheels' slow way home to their normal speed (only when calm).
        restore = {}
        for b in m.banks:
            energy_normal = b.energy_mwh * (self.speed_normal / b.speed) ** 2 if b.speed > 0 else 0.0
            push = (energy_normal - b.energy_mwh) * 3600.0 / float(d["flywheel_restore_time_s"])   # MW, + = needs charge
            limit = float(d["flywheel_restore_max_fraction"]) * b.rated_mw
            # WHY not after a trip: only the reactor or the battery may refill a flywheel;
            # one flywheel refilling another just turns stored energy into losses.
            restore[b.name] = clamp(push, -limit, limit) if calm and not m.tripped else 0.0
        # THE LEAD BAND: outside 65-75 % the lead bank comes home THROUGH THE GRID.
        lead = next((b for b in m.banks if b.role == "lead"), None)
        band_low, band_high = (float(x) for x in d.get("lead_band", (0.0, 1.0)))
        lead_high = lead is not None and lead.speed > band_high and not m.tripped
        lead_low = lead is not None and lead.speed < band_low and not m.tripped
        if (lead_high or lead_low) and not calm and not m.tripped:
            # WHY even when not calm (but only inside the alarm band): a slow drift is not an event.
            if self.alarm_band[0] <= m.hz <= self.alarm_band[1]:
                energy_normal = lead.energy_mwh * (self.speed_normal / lead.speed) ** 2
                push = (energy_normal - lead.energy_mwh) * 3600.0 / float(d["flywheel_restore_time_s"])
                limit = float(d["flywheel_restore_max_fraction"]) * lead.rated_mw
                restore[lead.name] = clamp(push, -limit, limit)
        # Below the band, the REACTOR refills the lead (it is part of the need); inside the
        # band, the battery does (THE ENERGY CHAIN).
        grid_refill = max(restore.get(lead.name, 0.0), 0.0) if lead_low else 0.0
        # HOLDING SPEED: every bank loses ~2 % of its rating (bearings, vacuum pump). The
        # GRID covers that loss, so a bank that is only holding its speed costs the battery
        # nothing. WHY not the battery: grid -> battery -> flywheel loses 12 % on the way, all day.
        hold = {b.name: (0.0 if m.tripped else self.standby_loss * b.rated_mw) for b in m.banks}
        grid_refill += sum(hold.values())

        # THE ENERGY CHAIN, part 1: the battery refills the flywheels only while it is
        # above its normal floor (30 %). Below it, the flywheels wait.
        if m.soc <= self.soc_floor + 1e-3:
            restore = {name: (mw if (lead_low and name == lead.name) else min(mw, 0.0)) for name, mw in restore.items()}

        # The battery's slow way back into its planned band (only when calm).
        if calm:
            target = clamp(m.soc, soc_low, soc_high)
            soc_push = (target - m.soc) * self.bat_capacity * 3600.0 / float(d["soc_restore_time_s"])
            battery_plan -= clamp(soc_push, -0.5 * self.bat_power, 0.5 * self.bat_power)

        # NO PARKING: at (or above) its planned target, or at its 80 % ceiling, the battery
        # gets no planned charge, so the reactor's (smooth) target is the need itself.
        # WHY: energy parked in a full battery is energy the reactor needn't have made (and
        # lithium-ion ages sitting full); trimming the reactor wastes nothing.
        # WHY the smooth target and not a hard cap at this second's need: the meters wiggle
        # ~1 % every second; a reactor capped at the instant need chases every wiggle (it
        # tripled the reactor's movement). The battery still buffers those wiggles both ways.
        room_to_park = m.soc < soc_low - 1e-3 and m.soc < self.soc_ceiling - 1e-3
        if not room_to_park:
            battery_plan = max(battery_plan, 0.0)
        self.parking_allowed = room_to_park

        load = m.net_load - m.curtailed                                              # every rooftop on
        bias = float(d["frequency_bias_mw_per_hz"]) * (self.f0 - m.hz)              # a small push home

        def reactor_and_battery(release: float):
            """The reactor and the battery's power when the flywheels give back `release` MW."""
            need = load + release + bias + grid_refill
            # The reactor: the plan + the forecast's miss, smoothed (feedforward + feedback),
            # but never further from the actual need than the battery can cover. WHY that
            # band and not "plus whatever the battery missed": the bypass moves the reactor's
            # output within seconds, and chasing its own output made the loop oscillate.
            reactor = clamp(need_plan - battery_plan + self.error_ema + grid_refill, need - rooms.battery_out,
                            need + rooms.battery_in)
            want = need - m.nuclear                                                  # what the reactor isn't making
            if abs(want - battery_plan) < float(d["battery_deadband_mw"]):
                want = battery_plan
            return need, reactor, want

        # THE ENERGY CHAIN, part 2: NEVER flywheel -> battery. A bank above its 70 % gives
        # its extra back only while the battery is not charging. Inside the lead band that
        # means the bank waits; a lead ABOVE the band gives back anyway, and the battery
        # stops charging for that moment (the reactor is trimmed instead).
        release = sum(min(mw, 0.0) for mw in restore.values())
        need, reactor, want = reactor_and_battery(release)
        if release < 0 and want < -float(d["battery_deadband_mw"]):
            if lead_high:
                want = max(want, 0.0)
            else:
                restore = {name: max(mw, 0.0) for name, mw in restore.items()}
                release = 0.0
                need, reactor, want = reactor_and_battery(release)
        alpha = 1.0 - math.exp(-dt / float(d["error_time_constant_s"]))
        # WHY minus grid_refill: the standby losses and the lead's refill are added to the reactor's
        # target explicitly; counting them in the forecast's miss too would add them twice.
        self.error_ema += ((need - grid_refill - need_plan) - self.error_ema) * alpha

        # THE ENERGY CHAIN, part 3: the battery pays for the flywheels' refill, within its rating
        # (except the lead's refill below its band: the reactor makes that one).
        refill = sum(max(mw, 0.0) for name, mw in restore.items() if not (lead_low and name == lead.name))
        spare = max(rooms.battery_out - max(want, 0.0), 0.0)
        if refill > spare:
            scale = spare / refill
            restore = {name: (mw * scale if mw > 0 and not (lead_low and name == lead.name) else mw)
                       for name, mw in restore.items()}
            refill = spare
        self.refill_mw = refill
        # Never charging while the lead gives back (it would be a flywheel -> battery transfer).
        no_charge = lead_high and release < 0
        battery_in = 0.0 if no_charge else rooms.battery_in
        battery = clamp(want + refill, -battery_in, rooms.battery_out)

        # SURPLUS beyond the reactor's floor. With the reactor AT its floor, the battery
        # soaks up what it can (up to 80 %); what is still extra is curtailed rooftop solar;
        # only if no solar is left does the reactor dump steam (bypass) below its floor.
        curtail = 0.0
        if not m.tripped and reactor < self.nuc_min:
            battery_at_floor = clamp(need - self.nuc_min + refill, -battery_in, rooms.battery_out)
            extra = max(self.nuc_min + battery_at_floor - refill - need, 0.0)
            curtail = min(extra, m.solar_fed + m.curtailed)
            reactor = self.nuc_min - (extra - curtail)
        # A DEFICIT: the town's own load is more than the running modules and the battery
        # could EVER give together. WHY not need: the flywheels' recharge can wait; it must
        # never shed people. And a gap only the battery covers is partly a deficit too: the
        # battery may carry only as much as it could keep up for hold_minutes more; the
        # rest is cut now (the data center first), not when the battery is empty.
        gap_for_good = load - rooms.nuclear_max
        stored = max(m.soc - rooms.battery_floor, 0.0) * self.bat_capacity
        carry = min(rooms.battery_out, stored * 60.0 / float(self.c["battery"]["hold_minutes"]))   # MW for that long
        deficit = max(0.0, gap_for_good - carry)
        self.deficit_seen = deficit > 0.05
        reactor = clamp(reactor, self.nuc_lowest, self.rated)

        # FLYWHEELS: whatever the reactor and the battery aren't covering this second.
        net_next = m.net_load + (curtail - m.curtailed)          # curtailing more raises the net load
        gap = net_next - m.nuclear - battery + sum(restore.values()) + sum(hold.values())
        setpoints, left = {}, gap
        lead = next((b for b in m.banks if b.role == "lead"), None)
        lead_room = 0.0 if lead is None else (rooms.bank_out[lead.name] if gap > 0 else rooms.bank_in[lead.name])
        for b in sorted(m.banks, key=lambda b: b.role != "lead"):    # the lead bank first
            if b.role != "lead" and abs(left) < float(d["reserve_threshold_mw"]) and lead_room > 0:
                share = 0.0              # reserves: big events only, or when the lead bank is spent
            else:
                share = clamp(left, -rooms.bank_in[b.name], rooms.bank_out[b.name])
            left -= share
            setpoints[b.name] = clamp(share - restore[b.name] - hold[b.name], -rooms.bank_in[b.name],
                                      rooms.bank_out[b.name])
        return {"reactor": reactor, "battery": battery, "curtail": curtail, "deficit": deficit, "gap": gap,
                "flywheels": setpoints, "need": need, "calm": calm, "refill": refill}

    def cut_recent(self, t) -> bool:
        return self._seconds_since(t, self.last_switch) < float(self.c["restore"]["calm_seconds"])

    # ------------------------------------------------------------------ STEP 4

    def _extreme(self, t, m: Measured, rooms: Rooms, bal: dict, meters, status, out) -> bool:
        """The extreme-event ladder, when the balance can't be held:
        (a) a DEFICIT the reactor can never cover (above its rating, or tripped);
        (b) the frequency stuck below its alarm (59.6 Hz) for alarm_seconds;
        (c) the fast storage running out while it is still carrying a gap.
        Then: 3. DATA CENTER (pause training, else its own generators) -> 4. SHED
        the mall -> house tiles one at a time, rotating, never one that is
        exporting -> 5. never the hospital, police, town hall or school ->
        6. LAST RESORT. Returns True if it acted."""
        s = self.c["shedding"]
        in_alarm = self._held_for(t, self.alarm_since) >= float(self.c["safety"]["alarm_seconds"])
        running_out = bal["gap"] > 0 and all(rooms.bank_out[b.name] == 0.0 for b in m.banks)
        needed = bal["deficit"]
        if in_alarm or running_out:
            needed = max(needed, bal["gap"], 0.0)
        if needed <= 0.05:
            return False
        if self._seconds_since(t, self.last_shed) < float(s["settle_s"]) and not running_out:
            return False                                     # let the last action show its effect first
        needed += float(s["margin_mw"])
        why = ("the reactor is tripped" if m.tripped else
               "the frequency is in alarm" if in_alarm else
               "the fast storage is running out" if running_out else
               "the battery can't carry the whole gap for long" if bal["deficit"] > 0
               and (m.net_load - m.curtailed) - rooms.nuclear_max - bal["deficit"] > 0.05 else
               "more than the running modules can ever give")
        self.last_shed = t
        flows = meters.area_kw

        # ═══ 3. THE DATA CENTER: flexible, and cut BEFORE any homes ═══
        dc_kw = flows.get(self.dc, 0.0)
        if status.data_center_mode == DC_NORMAL and status.breakers_closed.get(self.dc, False) and dc_kw > 0:
            pausable = self.training_share * dc_kw / 1000.0
            if needed <= pausable and not (in_alarm or running_out):
                out["dc"] = DC_PAUSED
                self.dc_cut = (DC_PAUSED, t, dc_kw)
                self.note(t, "data center", f"data center: pause training jobs (-{pausable:.1f} MW within 30 s), "
                                            f"{needed:.1f} MW short ({why})", area=self.dc, mw=pausable)
                return True
            out["dc"] = DC_BACKUP
            self.dc_cut = (DC_BACKUP, t, dc_kw)
            self.note(t, "data center", f"data center to its own generators (-{dc_kw / 1000:.1f} MW at once), "
                                        f"{needed:.1f} MW short ({why})", area=self.dc, mw=dc_kw / 1000)
            needed -= dc_kw / 1000.0
        elif status.data_center_mode == DC_PAUSED:
            out["dc"] = DC_BACKUP
            self.dc_cut = (DC_BACKUP, t, self.dc_cut[2] if self.dc_cut else dc_kw)
            self.note(t, "data center", f"data center to its own generators (-{dc_kw / 1000:.1f} MW), "
                                        f"still {needed:.1f} MW short ({why})", area=self.dc, mw=dc_kw / 1000)
            needed -= dc_kw / 1000.0
        if needed <= 0:
            return True

        # ═══ 4. SHED: the mall, then house tiles one at a time (rotating) ═══
        # ═══ 5. NEVER: the hospital, police, town hall and school are skipped ═══
        for area in [self.mall] + self._rotation_order():
            if needed <= 0:
                break
            if not status.breakers_closed.get(area, False) or area in out["open"] or area in self.never_shed:
                continue
            kw = flows.get(area, 0.0)
            if kw <= 0:
                continue                               # WHY skip: cutting an exporting tile loses its solar too
            out["open"].append(area)
            self.cut[area] = Cut(pd.Timestamp(t), "shed", kw)
            self.last_switch = t
            needed -= kw / 1000.0
            self.note(t, "shed", f"shed {area_label(area)} ({kw / 1000:.2f} MW), {why}", area=area, mw=kw / 1000)
            if area.startswith("homes_"):
                self.rotation = (self.tiles.index(area) + 1) % len(self.tiles)
        if needed <= 0:
            return True

        # ═══ 6. LAST RESORT ═══
        self._last_resort(t, m, rooms, status, out, needed, why)
        return True

    def _rotation_order(self) -> list[str]:
        """House tiles from the rotation pointer on: the next one to shed comes first."""
        return self.tiles[self.rotation:] + self.tiles[:self.rotation]

    def _last_resort(self, t, m: Measured, rooms: Rooms, status, out, needed: float, why: str):
        """Everything sheddable is already off. If storage can still carry the
        never-shed buildings, keep them on. If not (reactor tripped AND battery
        empty AND flywheels at their floor), de-energise the grid in a controlled
        way: their own generators take over, and no machine is driven past a limit."""
        nothing_left = m.tripped and rooms.battery_out == 0.0 and all(v == 0.0 for v in rooms.bank_out.values())
        if not nothing_left:
            if not self.last_resort:
                self.last_resort = True
                self.note(t, "last resort", f"LAST RESORT: only the hospital, police, town hall and school stay on "
                                            f"({needed:.1f} MW still short, {why})")
            return
        opened = []
        for area in sorted(self.never_shed):
            if status.breakers_closed.get(area, False) and area not in out["open"]:
                out["open"].append(area)
                self.cut[area] = Cut(pd.Timestamp(t), "last resort", 0.0)
                opened.append(area)
        if opened and not self.switched_off:              # log the switch-off once, when it happens
            self.switched_off = True
            self.last_switch = t
            self.note(t, "last resort", "LAST RESORT: storage is empty with the reactor tripped: the grid is switched "
                                        "off in order; the hospital, police and town hall run on their own generators")

    # ------------------------------------------------------------------ STEP 5

    def _restore(self, t, m: Measured, rooms: Rooms, bal: dict, meters, status, out):
        """RESTORE: when calm, reconnect ONE area (30 s apart), strictly the most
        important first (a less important area never jumps the queue), only if
        the battery plus what the reactor can add within the window can carry its
        expected load (x margin). The data center comes back last, half at a time.
        After a reactor trip nothing is restored: storage is draining, so the
        brain only ROTATES (a house tile off for rotation_minutes swaps with the
        next one in line), sharing the outage fairly."""
        r = self.c["restore"]
        if not bal["calm"] or self._seconds_since(t, self.last_switch) < float(r["gap_seconds"]):
            return
        if m.tripped:
            # WHY no restores after a trip: the only supply left is storage that is
            # draining, so any "room" is borrowed time. Only rotate (one on, one off).
            self._rotate(t, meters, status, out)
            return
        reactor_room = 0.0 if m.tripped else min(self.rated - m.nuclear,
                                                 self.nuc_step + self.nuc_ramp_s * float(r["reactor_window_s"]))
        room = max(rooms.battery_out - max(bal["battery"], 0.0), 0.0) + max(reactor_room, 0.0)
        hour = pd.Timestamp(t).tz_convert(self.zone).hour

        def expected(area):
            normal = self.plan.normal_kw.get(area, np.zeros(24))[hour]
            return max(normal, self.cut[area].load_kw if area in self.cut else 0.0, 0.0) / 1000.0 * float(r["margin"])

        repaired = set(status.repaired_areas)
        order = ([a for a in sorted(self.cut) if self.cut[a].why == "last resort"]
                 + [a for a in sorted(self.cut) if self.cut[a].why == "isolated" and a in repaired]
                 + sorted((a for a in self.cut if self.cut[a].why == "shed" and a.startswith("homes_")),
                          key=lambda a: self.cut[a].since)
                 + [a for a in self.cut if self.cut[a].why == "shed" and not a.startswith("homes_")])
        # WHY "for good": the running modules must carry the town with the area back on;
        # otherwise the battery drains and the same area is cut again (flapping).
        for_good = rooms.nuclear_max - (m.net_load - m.curtailed)
        if order:
            # WHY strictly in order: "the most important first" means a less important
            # area never jumps the queue, even when it would fit and the first one doesn't yet.
            area = order[0]
            if expected(area) <= room and expected(area) / float(r["margin"]) <= for_good:
                cut = self.cut.pop(area)
                out["close"].append(area)
                self.last_switch = t
                self.history.pop(area, None)
                minutes = (pd.Timestamp(t) - cut.since).total_seconds() / 60
                self.note(t, "restore", f"restored {area_label(area)} after {minutes:.0f} min "
                                        f"({expected(area) / float(r['margin']):.2f} MW, room {room:.1f} MW)", area=area)
                if cut.why == "last resort":
                    self.last_resort = False
                return
            self._rotate(t, meters, status, out)        # nobody fits yet: at least share the outage
            return
        # The data center comes back last, half at a time (paused first, then all of it).
        if self.dc_cut is not None and status.data_center_mode in (DC_BACKUP, DC_PAUSED):
            dc_mw = self.dc_cut[2] / 1000.0
            half = self.training_share * dc_mw
            if status.data_center_mode == DC_BACKUP and half * float(r["margin"]) <= room and half <= for_good:
                out["dc"] = DC_PAUSED
                self.last_switch = t
                self.note(t, "restore", f"data center back on the grid with training paused (+{half:.1f} MW, "
                                        f"room {room:.1f} MW)", area=self.dc, mw=half)
            elif status.data_center_mode == DC_PAUSED and half * float(r["margin"]) <= room and half <= for_good:
                out["dc"] = DC_NORMAL
                self.dc_cut = None
                self.last_switch = t
                self.note(t, "restore", f"data center training resumed (+{half:.1f} MW, room {room:.1f} MW)",
                          area=self.dc, mw=half)
            return
        self._rotate(t, meters, status, out)

    def _rotate(self, t, meters, status, out):
        """A house tile shed for rotation_minutes comes back as the next one goes off."""
        shed_tiles = sorted((a for a in self.cut if self.cut[a].why == "shed" and a.startswith("homes_")),
                            key=lambda a: self.cut[a].since)
        if not shed_tiles:
            return
        oldest = shed_tiles[0]
        if self._seconds_since(t, self.cut[oldest].since) < 60.0 * float(self.c["shedding"]["rotation_minutes"]):
            return
        for area in self._rotation_order():
            kw = meters.area_kw.get(area, 0.0)
            if area in self.cut or not status.breakers_closed.get(area, False) or kw <= 0:
                continue
            back = self.cut.pop(oldest)
            out["close"].append(oldest)
            out["open"].append(area)
            self.cut[area] = Cut(pd.Timestamp(t), "shed", kw)
            self.rotation = (self.tiles.index(area) + 1) % len(self.tiles)
            self.last_switch = t
            self.history.pop(oldest, None)
            minutes = (pd.Timestamp(t) - back.since).total_seconds() / 60
            self.note(t, "rotate", f"rotation: {area_label(oldest)} back on after {minutes:.0f} min, "
                                   f"{area_label(area)} off ({kw / 1000:.2f} MW)", area=area, mw=kw / 1000)
            return

    # ------------------------------------------------------------------ STEP 6

    def _command(self, m: Measured, rooms: Rooms, bal: dict, out: dict, status) -> Command:
        """The Command, checked once more against the safety limits and the priorities."""
        battery = clamp(bal["battery"], -rooms.battery_in, rooms.battery_out)
        flywheels = {name: clamp(mw, -rooms.bank_in[name], rooms.bank_out[name]) for name, mw in bal["flywheels"].items()}
        reactor = clamp(bal["reactor"], self.nuc_lowest, self.rated)
        # THE PRIORITIES, enforced: a never-shed building may only be opened as its own fault
        # (isolated) or in the controlled last-resort switch-off.
        allowed = {a for a, cut in self.cut.items() if cut.why in ("isolated", "last resort")}
        opened = tuple(dict.fromkeys(a for a in out["open"] if a not in self.never_shed or a in allowed))
        self._log_balance(m, bal, reactor, status)
        modules = self.plan.modules if status.modules_target != self.plan.modules else None
        return Command(nuclear_setpoint_mw=reactor, battery_mw=battery, flywheel_mw=flywheels,
                       curtail_kw=bal["curtail"] * 1000.0, open_breakers=opened,
                       close_breakers=tuple(dict.fromkeys(out["close"])), data_center=out["dc"],
                       arm_on_reactor_trip=out["arm"], arm_on_module_trip=out["arm_module"],
                       nuclear_modules=modules, brain_mode=self._mode(m, bal, status),
                       battery_mode=self._battery_mode(m, bal, battery))

    def _mode(self, m: Measured, bal: dict, status) -> str:
        """NORMAL / ALERT / EMERGENCY for the operators' screens (smart_grid_ai/settings/brain.yaml safety:)."""
        if self.emergency:
            return EMERGENCY
        isolated = any(cut.why == "isolated" for cut in self.cut.values())
        if (not self.normal_band[0] <= m.hz <= self.normal_band[1] or bal["curtail"] > 0.05 or isolated
                or self.resting):
            return ALERT
        return NORMAL

    def _battery_mode(self, m: Measured, bal: dict, battery: float) -> str:
        """What the battery is doing, in words."""
        deadband = float(self.c["dispatcher"]["battery_deadband_mw"])
        if self.emergency and (battery > deadband or m.soc < self.soc_floor):
            return "emergency"
        if bal["refill"] > deadband and battery > deadband:
            return "refilling flywheels"
        if battery > deadband:
            return "discharging"
        if battery < -deadband:
            return "charging"
        return "resting"

    def _log_balance(self, m: Measured, bal: dict, reactor: float, status):
        """Curtailment and steam bypass are logged as EPISODES: one line when one
        starts, one when it has been over for a minute (with its length, peak and
        energy). WHY: the meters' noise makes the amount wobble every second, and a
        log line per wobble buries the decisions that matter."""
        t = self.last_t
        start_why = (f"battery {'full' if m.soc >= self.soc_max - 1e-3 else 'charging'}, reactor at its "
                     f"{self.nuc_min:.1f} MW floor")
        self.curtail_episode = self._episode(t, "curtail", bal["curtail"], self.curtail_episode, 0.05,
                                             "curtailing rooftop solar", start_why)
        dump = 0.0 if m.tripped else max(self.nuc_min - reactor, 0.0)
        self.steam_episode = self._episode(t, "steam dump", dump, self.steam_episode, 0.5,
                                           "steam bypass below the reactor's floor", "no rooftop solar left to curtail")

    def _episode(self, t, action: str, mw: float, episode, start_above: float, what: str, why: str):
        """Track one kind of episode (start above `start_above` MW, end after 60 s at ~0)."""
        dt = 1.0
        if mw > start_above or (episode is not None and mw > 0.05):
            if episode is None:
                episode = {"start": t, "peak": 0.0, "mwh": 0.0, "quiet_since": None}
                self.note(t, action, f"{what}: {mw:.1f} MW ({why})", mw=mw)
            episode["peak"] = max(episode["peak"], mw)
            episode["mwh"] += mw * dt / 3600.0
            episode["quiet_since"] = None
        elif episode is not None:
            episode["quiet_since"] = episode["quiet_since"] or t
            if self._held_for(t, episode["quiet_since"]) >= 60.0:
                minutes = (pd.Timestamp(episode["quiet_since"]) - pd.Timestamp(episode["start"])).total_seconds() / 60
                self.note(t, action, f"{what} ended after {minutes:.0f} min (peak {episode['peak']:.1f} MW, "
                                     f"{episode['mwh']:.2f} MWh)", mw=episode["mwh"])
                episode = None
        return episode
