"""Stress tests: the grid brain in control of Dream City, second by second (world + brain).

    python bridge/run_stress_tests.py               (all 9 scenarios, about 10 minutes)
    python bridge/run_stress_tests.py c h h2        (only some of them)
    python bridge/run_stress_tests.py --minutes 20  (every window cut to 20 minutes: a smoke test)
    python bridge/run_stress_tests.py --report      (rebuild bridge/stress_test_results/stress_test_report.md from the saved results)

THE WIRING. This script (and the app's control room, bridge/control_room/)
is where the world (the city's recorded 2024 hours and the simulated equipment)
meets the grid brain, and even here they only talk through MeterReading /
GridStatus / Command.

The world, second by second:
  - THE CITY: every area's demand and every house tile's rooftop solar from the
    REPLAY engine. Hourly values sit in the middle of their hour, with straight
    lines in between, plus +-1 % of smooth, seeded noise on every meter
    (ASSUMPTION: real meters wiggle, and the flywheels need wiggles to answer);
  - THE EVENT of the scenario (a fault, a load loss, a cloud, a trip);
  - THE EQUIPMENT (dream_city/power_equipment) in 0.1 s physics steps;
  - THE BRAIN (smart_grid_ai/control_algorithm: GridBrain), once a second.

Scorecard per scenario:
  - lowest and highest frequency, and the worst RoCoF;
  - energy not delivered, and who was cut and for how long;
  - solar curtailed, and the reactor's ramping and dumped steam;
  - the safety-limit breaks, which MUST be 0.
Writes bridge/stress_test_results/figures/<key>.png, bridge/stress_test_results/logs/<key>.txt and bridge/stress_test_results/stress_test_report.md,
with an OLD vs NEW scorecard: stage 5's equipment (bridge/stress_test_results/logs/baseline_stage5.json)
against today's.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from bridge.folders import ROOT, STRESS_TEST_FIGURES, STRESS_TEST_LOGS, STRESS_TEST_REPORT

FIGURES = STRESS_TEST_FIGURES                # every path: bridge/folders.py
LOGS = STRESS_TEST_LOGS
REPORT = STRESS_TEST_REPORT
BASELINE = LOGS / "baseline_stage5.json"          # stage 5's scorecard: one 40.6 MW reactor, 3 MW battery
HOUR = pd.Timedelta(hours=1)

# The events' sizes and timings: ASSUMPTIONs, chosen to test each rule of the brief.
NOISE, NOISE_TAU_S = 0.01, 30.0        # +-1 % on every meter, wandering over ~30 s
TILE_FAULT_KW = 5_000.0                # the brief: +5 MW in house tile 7
HOSPITAL_FAULT_KW = 3_000.0            # a short inside the hospital (~9x its normal draw)
SCHOOL_FAULT_KW = 2_000.0              # a short inside the school
REPAIR_MIN = 30                        # the repair crew fixes a fault 30 minutes after it starts
DC_DROP_TO = 0.10                      # the brief: the data center falls to 10 % of its load...
DC_BACK_AFTER_MIN, DC_BACK_OVER_MIN = 60, 10    # ...and comes back an hour later, over 10 minutes
CLOUD_TO, CLOUD_DOWN_S, CLOUD_HOLD_MIN = 0.20, 60, 15   # the brief: -80 % in 60 s; it passes after 15 min
SEED = 2026


@dataclass(frozen=True)
class Scenario:
    key: str
    title: str
    day: str                 # Houston date
    start: str               # Houston time the window starts
    hours: float
    event_at: str | None     # Houston time of the event
    describe: str


SCENARIOS = [
    Scenario("a", "Normal summer day", "2024-08-20", "00:00", 24, None,
             "the 2024 peak day: 35.3 MW of demand at 17:00, 39.7 C"),
    Scenario("b", "Normal winter day", "2024-01-16", "00:00", 24, None,
             "the January 2024 freeze: -7.1 C at 06:00; 6 sunny hours below the reactor's floor"),
    Scenario("c", "Fault in house tile 7", "2024-08-20", "17:00", 3, "18:00",
             "+5 MW sudden jump at the evening peak; the crew fixes it 30 min later"),
    Scenario("d", "Data center drops to 10 %", "2024-08-21", "14:00", 3, "15:00",
             "the hottest hour of 2024 (40.4 C), like the July 2024 Virginia load loss; it comes back at 16:00 over 10 min"),
    Scenario("e", "A cloud passes", "2024-04-03", "11:30", 3, "12:30",
             "the sunniest noon of 2024 (9.3 MW of rooftop solar): -80 % in 60 s, back after 15 min"),
    Scenario("f", "Fault inside the hospital", "2024-08-20", "17:00", 3, "18:00",
             "+3 MW at the evening peak; the crew fixes it 30 min later"),
    Scenario("g", "Fault inside the school", "2024-08-20", "09:00", 3, "10:00",
             "+2 MW on a school morning; the crew fixes it 30 min later"),
    Scenario("h", "Nuclear plant trip", "2024-08-20", "17:00", 3, "18:00",
             "BOTH reactor modules trip at the evening peak and stay off"),
    Scenario("h2", "One reactor module trips", "2024-08-20", "17:00", 3, "18:00",
             "ONE of the two running modules trips at the evening peak and stays off; the other carries on"),
]


# ═══════════════════════════════════════════════════════════════════════════
# STEP 1 — THE CITY, SECOND BY SECOND (world side)
# ═══════════════════════════════════════════════════════════════════════════

def city_hours(engine, first_utc, n_hours: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """REPLAY's hours: demand per area and rooftop solar per house tile (kW).
    The same reading of an engine hour as the app's (control_room.city_meters.city_hour)."""
    from bridge.control_room.city_meters import city_hour

    hours = pd.date_range(first_utc, periods=n_hours, freq="h")
    rows = [city_hour(engine.state_at(hour)) for hour in hours]
    return (pd.DataFrame([d for d, _ in rows], index=hours), pd.DataFrame([s for _, s in rows], index=hours))


def to_seconds(hourly: pd.DataFrame, start_utc, seconds: int) -> dict:
    """Each hour's value sits in the middle of its hour; straight lines in between."""
    middles = np.asarray((hourly.index - start_utc) / pd.Timedelta(seconds=1), dtype=float) + 1800.0
    x = np.arange(seconds, dtype=float)
    return {column: np.interp(x, middles, hourly[column].to_numpy(dtype=float)) for column in hourly.columns}


def smooth_noise(rng, n: int, sigma: float, tau_s: float) -> np.ndarray:
    """An AR(1) wiggle with standard deviation sigma, wandering over ~tau_s seconds."""
    rho = math.exp(-1.0 / tau_s)
    e = rng.standard_normal(n) * sigma * math.sqrt(1 - rho * rho)
    z = np.empty(n)
    z[0] = rng.standard_normal() * sigma
    for k in range(1, n):
        z[k] = rho * z[k - 1] + e[k]
    return z


def ramp(n: int, points: list[tuple[int, float]]) -> np.ndarray:
    """A factor over seconds 0..n-1 through (second, value) points (flat outside them)."""
    xs, ys = zip(*points)
    return np.interp(np.arange(n, dtype=float), xs, ys)


# ═══════════════════════════════════════════════════════════════════════════
# STEP 2 — THE EVENTS
# ═══════════════════════════════════════════════════════════════════════════

def apply_event(sc: Scenario, demand: dict, solar: dict, faults: dict, seconds: int, k_event: int) -> dict:
    """Change the city's arrays for this scenario; return the equipment events {second: [fn]}.
    A fault goes into `faults`, not `demand`: it draws power only while its area is
    connected, and it is nobody's use (so never "energy not delivered")."""
    events = {}
    repair = k_event + REPAIR_MIN * 60
    fault_specs = {"c": ("homes_07", TILE_FAULT_KW), "f": ("hospital", HOSPITAL_FAULT_KW), "g": ("school", SCHOOL_FAULT_KW)}
    if sc.key in fault_specs:
        area, kw = fault_specs[sc.key]
        faults[area] = np.zeros(seconds)
        faults[area][k_event:min(repair, seconds)] = kw
        if repair < seconds:
            events[repair] = [lambda eq, a=area: eq.report_repaired(a)]
    elif sc.key == "d":
        back = k_event + DC_BACK_AFTER_MIN * 60
        demand["data_center"] *= ramp(seconds, [(k_event - 1, 1.0), (k_event, DC_DROP_TO), (back, DC_DROP_TO),
                                                (back + DC_BACK_OVER_MIN * 60, 1.0)])
    elif sc.key == "e":
        hold = k_event + CLOUD_DOWN_S + CLOUD_HOLD_MIN * 60
        factor = ramp(seconds, [(k_event, 1.0), (k_event + CLOUD_DOWN_S, CLOUD_TO), (hold, CLOUD_TO),
                                (hold + CLOUD_DOWN_S, 1.0)])
        for tile in solar:
            solar[tile] *= factor
    elif sc.key == "h":
        events[k_event] = [lambda eq: eq.trip_reactor("scenario h: the whole plant trips")]
    elif sc.key == "h2":
        events[k_event] = [lambda eq: eq.trip_reactor("scenario h2: one module trips", module="module_1")]
    return events


# ═══════════════════════════════════════════════════════════════════════════
# STEP 3 — RUN ONE SCENARIO
# ═══════════════════════════════════════════════════════════════════════════

class Recorder:
    """Every second's numbers, for the scorecard and the figures."""
    def __init__(self, seconds: int, banks: list[str]):
        self.rows = {name: np.full(seconds, np.nan) for name in
                     ("hz", "nuclear", "setpoint", "battery", "soc", "net_load", "curtailed", "open",
                      "nuclear_floor", "nuclear_max", "grid_off")}
        self.speeds = {bank: np.full(seconds, np.nan) for bank in banks}
        self.dc_mode = np.empty(seconds, dtype=object)
        self.k = 0

    def __call__(self, t, equipment, meters, status, command):
        k = self.k
        r = self.rows
        r["hz"][k], r["nuclear"][k], r["setpoint"][k] = status.frequency_hz, status.nuclear_mw, status.nuclear_setpoint_mw
        r["battery"][k], r["soc"][k] = status.battery_mw, status.battery_soc
        r["net_load"][k] = sum(meters.area_kw.values()) / 1000.0
        r["curtailed"][k] = status.curtailed_kw / 1000.0
        r["open"][k] = sum(not closed for closed in status.breakers_closed.values())
        # The grid is OFF once every breaker is open (the last resort's orderly switch-off) or it collapsed.
        r["grid_off"][k] = float(status.blackout or not any(status.breakers_closed.values()))
        r["nuclear_floor"][k], r["nuclear_max"][k] = equipment.plant.min_mw, equipment.plant.online_rated_mw
        for bank in status.flywheels:
            self.speeds[bank.name][k] = bank.speed
        self.dc_mode[k] = status.data_center_mode
        self.k += 1


def run_scenario(sc: Scenario, engine, sheets: dict, config: dict, data: dict, minutes: int | None = None):
    from dream_city.power_equipment.grid_physics import GridEquipment
    from dream_city.power_equipment.world_simulation import run
    from smart_grid_ai.ai_data_loader import load_grid_datasheets
    from smart_grid_ai.control_algorithm.control_algorithm import GridBrain

    zone = config["site"]["timezone"]
    start = pd.Timestamp(f"{sc.day} {sc.start}", tz=zone).tz_convert("UTC")
    seconds = int(sc.hours * 3600) if minutes is None else int(minutes * 60)
    k_event = None
    if sc.event_at:
        k_event = int((pd.Timestamp(f"{sc.day} {sc.event_at}", tz=zone).tz_convert("UTC") - start).total_seconds())
        if minutes is not None:
            k_event = min(k_event, seconds // 3)                       # a short smoke test still sees the event
    first_hour = start.floor("h") - HOUR
    demand_h, solar_h = city_hours(engine, first_hour, int(math.ceil(seconds / 3600)) + 3)
    demand, solar = to_seconds(demand_h, start, seconds), to_seconds(solar_h, start, seconds)
    rng = np.random.default_rng([SEED] + [ord(ch) for ch in sc.key])      # "a" -> [SEED, 97], as in stage 5
    for series in list(demand.values()) + list(solar.values()):
        series *= 1.0 + smooth_noise(rng, seconds, NOISE, NOISE_TAU_S)
    faults = {}
    events = apply_event(sc, demand, solar, faults, seconds, k_event) if k_event is not None else {}

    areas, tiles = list(demand), list(solar)

    def city_at(t):
        k = min(int(round((t - start).total_seconds())), seconds - 1)
        return ({a: demand[a][k] for a in areas}, {s: solar[s][k] for s in tiles},
                {a: faults[a][k] for a in faults})

    brain = GridBrain(config, load_grid_datasheets(), data=data)
    brain.plan_day(pd.Timestamp(sc.day, tz=zone).tz_convert("UTC"))
    soc = brain.plan.at(start)[3]
    first_demand, first_solar, _ = city_at(start)
    # WHY start with the planned module count: the planner decided it a day ahead (a start takes hours).
    equipment = GridEquipment(sheets, nuclear_mw=(sum(first_demand.values()) - sum(first_solar.values())) / 1000.0,
                              battery_soc=soc, nuclear_modules=brain.plan.modules)
    recorder = Recorder(seconds, [bank.name for bank in equipment.flywheels])
    run(equipment, brain.step, start, seconds, city_at, events=events, record=recorder)
    return scorecard(sc, equipment, brain, recorder, sheets), recorder, brain, start, k_event


# ═══════════════════════════════════════════════════════════════════════════
# STEP 4 — THE SCORECARD
# ═══════════════════════════════════════════════════════════════════════════

def scorecard(sc: Scenario, eq, brain, rec: Recorder, sheets: dict) -> dict:
    """Every number the brief asks for. Safety breaks are counted in seconds; they must all be 0."""
    low, high = sheets["flywheels"]["speed_band"]
    soc_low, soc_high = sheets["battery"]["soc_limits"]
    speeds = np.vstack(list(rec.speeds.values()))
    why = {}
    for r in brain.records:
        if r["area"] and r["action"] in ("isolate", "shed", "last resort", "data center"):
            why.setdefault(r["area"], r["action"])
    cut = {area: {"seconds": float(s), "why": why.get(area, "protection")}
           for area, s in eq.breakers.open_s.items() if s > 0}
    breaks = {
        "frequency_s": round(float(eq.frequency.unsafe_s), 1),
        "flywheel_s": int(((speeds < low - 1e-9) | (speeds > high + 1e-9)).any(axis=0).sum()),
        "battery_s": int(((rec.rows["soc"] < soc_low - 1e-9) | (rec.rows["soc"] > soc_high + 1e-9)
                          | (np.abs(rec.rows["battery"]) > sheets["battery"]["power_mw"] + 1e-6)).sum()),
        "blackout": bool(eq.blackout),
    }
    return {
        "key": sc.key, "title": sc.title, "describe": sc.describe,
        "lowest_hz": eq.frequency.lowest_hz, "highest_hz": eq.frequency.highest_hz,
        "worst_rocof": eq.frequency.worst_rocof_hz_s,
        "unserved_kwh": float(sum(eq.breakers.unserved_kwh.values())),
        "backup_kwh": float(sum(eq.breakers.backup_kwh.values())),
        "deferred_kwh": float(eq.breakers.deferred_kwh),
        "cut": cut,
        "dc_paused_min": float(np.sum(rec.dc_mode == "pause_training")) / 60.0,
        "dc_backup_min": float(np.sum(rec.dc_mode == "backup")) / 60.0,
        "curtailed_kwh": float(eq.curtailed_kwh),
        "ramped_mw": float(eq.plant.ramped_mw), "dumped_mwh": float(eq.plant.dumped_mwh),
        "nuclear_min": float(np.nanmin(rec.rows["nuclear"])), "nuclear_max": float(np.nanmax(rec.rows["nuclear"])),
        "modules": int(brain.plan.modules),
        "breaks": breaks,
        "break_total": breaks["frequency_s"] + breaks["flywheel_s"] + breaks["battery_s"] + int(breaks["blackout"]),
        "decisions": len(brain.log),
    }


def cut_text(card: dict) -> str:
    """'house tile 7 (isolated) 30 min; mall (shed) 2 min' -- who was cut, why, how long."""
    from smart_grid_ai.control_algorithm.control_algorithm import area_label
    parts = []
    words = {"isolate": "isolated", "shed": "shed", "last resort": "last resort", "data center": "data center"}
    for area, c in sorted(card["cut"].items(), key=lambda kv: -kv[1]["seconds"]):
        if area == "data_center":
            continue
        parts.append(f"{area_label(area)} ({words.get(c['why'], c['why'])}) {c['seconds'] / 60:.0f} min")
    if card["dc_backup_min"] > 0:
        parts.insert(0, f"data center on its generators {card['dc_backup_min']:.0f} min")
    if card["dc_paused_min"] > 0:
        parts.insert(0, f"data center training paused {card['dc_paused_min']:.0f} min")
    if len(parts) > 6:
        rest = len(parts) - 5
        parts = parts[:5] + [f"and {rest} more"]
    return "; ".join(parts) if parts else "nobody"


# ═══════════════════════════════════════════════════════════════════════════
# STEP 5 — THE FIGURES: frequency, flywheel speeds, battery, reactor
# ═══════════════════════════════════════════════════════════════════════════

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"      # categorical slots 1-3 (validated together)
INK, INK_2, MUTED, GRID, AXIS, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"


def plot_scenario(path: Path, sc: Scenario, rec: Recorder, start, k_event, sheets: dict, zone: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 9, "axes.facecolor": SURFACE,
        "figure.facecolor": SURFACE, "axes.edgecolor": AXIS, "axes.labelcolor": INK_2, "xtick.color": MUTED,
        "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 9.5, "axes.titlecolor": INK,
        "legend.frameon": False})
    n = rec.k
    times = (start + pd.to_timedelta(np.arange(1, n + 1), unit="s")).tz_convert(zone).tz_localize(None)
    bands = sheets["grid"]["frequency_hz"]
    fig, axes = plt.subplots(4, 1, figsize=(12, 10.5), sharex=True)

    ax = axes[0]
    ax.axhspan(*bands["normal_band"], color=GRID, alpha=0.7, lw=0)
    for edge in bands["safe_band"]:
        ax.axhline(edge, color=MUTED, lw=0.8, ls="--")
    # WHY blank after the switch-off: a de-energised grid has no frequency to draw.
    hz = np.where(rec.rows["grid_off"][:n] > 0, np.nan, rec.rows["hz"][:n])
    ax.plot(times, hz, color=BLUE, lw=1.0)
    if np.nanmax(rec.rows["grid_off"][:n]) > 0:
        off = times[int(np.argmax(rec.rows["grid_off"][:n] > 0))]
        ax.text(off, bands["safe_band"][0], " grid switched off: no frequency", fontsize=7.5, color=INK_2, va="bottom")
    ax.set_ylabel("Hz")
    ax.set_title("Frequency  (shaded: normal band; dashed: the safe band, a safety limit)", loc="left")

    ax = axes[1]
    for edge, label in ((0.5, "50 % floor"), (0.7, "70 % normal"), (0.95, "95 % warning"), (1.0, "100 % max")):
        ax.axhline(edge * 100, color=MUTED, lw=0.7, ls="--" if edge in (0.5, 1.0) else ":")
        ax.text(times[0], edge * 100, f" {label}", fontsize=7.5, color=MUTED, va="bottom")
    for (bank, speeds), colour in zip(rec.speeds.items(), (BLUE, ORANGE, AQUA)):
        ax.plot(times, speeds[:n] * 100, color=colour, lw=1.1, label=bank.replace("_", " "))
    ax.set_ylabel("% of max speed")
    ax.set_ylim(45, 102)
    ax.legend(loc="lower right", ncol=3)
    ax.set_title("Flywheel speeds", loc="left")

    ax = axes[2]
    for edge in sheets["battery"]["soc_limits"]:
        ax.axhline(edge * 100, color=MUTED, lw=0.8, ls="--")
    ax.axhspan(50, 60, color=GRID, alpha=0.7, lw=0)
    ax.axhline(30, color=MUTED, lw=0.8, ls=":")
    ax.plot(times, rec.rows["soc"][:n] * 100, color=BLUE, lw=1.1)
    ax.set_ylabel("% charged")
    ax.set_ylim(0, 100)
    ax.set_title("Battery state of charge  (shaded: rest band; dotted: the 30 % normal floor; dashed: the 10-90 % "
                 "hard limits)", loc="left")

    ax = axes[3]
    ax.plot(times, rec.rows["nuclear_max"][:n], color=MUTED, lw=0.8, ls="--")
    ax.plot(times, rec.rows["nuclear_floor"][:n], color=MUTED, lw=0.8, ls=":")
    ax.plot(times, rec.rows["setpoint"][:n], color=ORANGE, lw=0.9, label="setpoint (what the brain asks)")
    ax.plot(times, rec.rows["nuclear"][:n], color=BLUE, lw=1.2, label="output")
    ax.set_ylabel("MW")
    ax.legend(loc="lower right", ncol=2)
    ax.set_title("Nuclear plant  (dashed: the running modules' rating; dotted: their 50 % floors)", loc="left")

    if k_event is not None:
        moment = times[min(k_event, n - 1)]
        for ax in axes:
            ax.axvline(moment, color=INK_2, lw=0.9)
        axes[0].text(moment, 1.0, " event", transform=axes[0].get_xaxis_transform(), va="top", color=INK_2, fontsize=8.5)
    hours = (times[-1] - times[0]).total_seconds() / 3600
    axes[-1].set_xlim(times[0], times[-1])
    axes[-1].xaxis.set_major_locator(mdates.HourLocator(byhour=range(0, 24, 3)) if hours > 6
                                     else mdates.MinuteLocator(byminute=[0, 30]))
    axes[-1].xaxis.set_minor_locator(mdates.HourLocator() if hours > 6 else mdates.MinuteLocator(byminute=[15, 45]))
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    fig.suptitle(f"{sc.key}) {sc.title}: {sc.day}", x=0.01, ha="left", fontsize=12, weight="bold", color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)


# ═══════════════════════════════════════════════════════════════════════════
# STEP 6 — THE REPORT: bridge/stress_test_results/stress_test_report.md
# ═══════════════════════════════════════════════════════════════════════════

def key_decisions(brain, limit: int = 12) -> list[str]:
    """The decisions worth reading (not the daily plan or the arming), first ones first."""
    skip = ("plan", "arm")
    lines = [line for line, r in zip(brain.log, brain.records) if r["action"] not in skip]
    if len(lines) > limit:
        return lines[:limit - 1] + [f"... {len(lines) - limit + 1} more in the full log"]
    return lines


def card_row(c: dict, label: str) -> str:
    """One scorecard row (the same columns as stage 5)."""
    b = c["breaks"]
    breaks = "**0**" if c["break_total"] == 0 else (
        f"**{c['break_total']:.0f}** (freq {b['frequency_s']:.0f} s, flywheel {b['flywheel_s']} s, "
        f"battery {b['battery_s']} s{', BLACKOUT' if b['blackout'] else ''})")
    return (f"| {label} | {c['lowest_hz']:.2f} | {c['highest_hz']:.2f} | {c['worst_rocof']:+.2f} "
            f"| {c['unserved_kwh']:,.0f} | {cut_text(c)} | {c['curtailed_kwh']:,.0f} "
            f"| {c['ramped_mw']:.0f}, {c['dumped_mwh']:.1f} | {breaks} |")


HEADER = ["| Scenario | Lowest Hz | Highest Hz | Worst RoCoF over 0.5 s (Hz/s) | Not delivered (kWh) "
          "| Who was cut, how long | Solar curtailed (kWh) | Reactor: ramped (MW), steam dumped (MWh) | Safety breaks |",
          "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]


def write_report(cards: list[dict], decisions: dict, sheets: dict):
    plant, battery = sheets["nuclear_plant"], sheets["battery"]
    unit_kw = sheets["flywheels"]["unit"]["power_kw"]
    banks = sheets["flywheels"]["banks"]
    fly_mw = sum(b["units"] for b in banks) * unit_kw / 1000
    module = plant["module_rated_mw"]
    lines = [
        "# The grid brain under stress: nine scenarios, second by second",
        "",
        "`python bridge/run_stress_tests.py` runs the grid brain (`smart_grid_ai/control_algorithm/control_algorithm.py`) in "
        "control of Dream City.",
        "",
        "**The setup:**",
        "- **The city:** the recorded 2024 hours from the REPLAY engine, drawn second by second, plus ±1 % of "
        "smooth, seeded noise on every meter.",
        "- **The equipment** (`dream_city/power_equipment/`, sized by `bridge/size_equipment.py`):",
        f"  - a nuclear plant of {plant['modules']} modules × {module} MW (each: floor "
        f"{module * plant['min_fraction']:.1f} MW). The daily planner runs one module when the day's forecast peak "
        "fits in one, otherwise both;",
        f"  - a {battery['power_mw']:.0f} MW / {battery['energy_mwh']:.0f} MWh battery (the brain's rules: rest "
        "50–60 %, normal floor 30 %, 10 % only in an emergency, avoid more than 80 %);",
        f"  - {fly_mw:.0f} MW of flywheels in 3 banks "
        f"({' + '.join(f'{b['units'] * unit_kw / 1000:.0f}' for b in banks)} MW), all spinning at 70 % "
        f"({0.7 * sheets['flywheels']['unit']['max_rpm']:,.0f} rpm).",
        "- **The talk between them:** the brain sees only meter readings and the equipment's status, and answers "
        "with a command once a second. The machines move in 0.1 s steps.",
        "",
        "## Scorecard",
        "",
        "Safety-limit breaks are seconds spent outside a limit, and they must be 0. The limits:",
        "- frequency inside the 59.5–60.5 Hz safe band;",
        "- flywheel speed inside 50–100 %;",
        "- battery inside 10–90 % and within its rating;",
        "- no blackout.",
        "",
    ] + HEADER
    for c in cards:
        lines.append(card_row(c, f"{c['key']}) {c['title']} ({c.get('modules', 1)} module{'s' if c.get('modules', 1) > 1 else ''})"))
    if BASELINE.exists():
        old = {c["key"]: c for c in json.loads(BASELINE.read_text(encoding="utf-8"))["cards"]}
        lines += ["", "## OLD vs NEW", "",
                  "OLD is stage 5's equipment: one 40.6 MW reactor (floor 20.3 MW), a 3 MW / 3 MWh battery and "
                  "24 MW of flywheels (4 + 10 + 10). NEW is today's. Same days, same events, same seeds.", ""] + HEADER
        for c in cards:
            if c["key"] in old:
                lines.append(card_row(old[c["key"]], f"{c['key']}) OLD"))
            lines.append(card_row(c, f"{c['key']}) NEW"))
    lines += ["", "**Energy not delivered** counts customers with no power at all: neither the grid nor their own "
                  "generators. A protected building on its generators, or the data center on its own, is served.", "",
              "**RoCoF** is measured like a protection relay does, as the frequency change over the last 0.5 s.", ""]
    for c in cards:
        lines += [f"## {c['key']}) {c['title']}", "", f"*{c['describe']}*", "",
                  f"![{c['title']}](figures/{c['key']}.png)", "",
                  f"- {c.get('modules', 1)} reactor module{'s' if c.get('modules', 1) > 1 else ''} planned for the day.",
                  f"- Frequency stayed between **{c['lowest_hz']:.2f}** and **{c['highest_hz']:.2f} Hz**; "
                  f"the plant ran between {c['nuclear_min']:.1f} and {c['nuclear_max']:.1f} MW.",
                  f"- Energy not delivered: **{c['unserved_kwh']:,.0f} kWh**; carried by backup generators: "
                  f"{c['backup_kwh']:,.0f} kWh; data center computing deferred: {c['deferred_kwh']:,.0f} kWh.",
                  f"- Rooftop solar curtailed: {c['curtailed_kwh']:,.0f} kWh. Steam dumped: {c['dumped_mwh']:.1f} MWh."]
        if decisions[c["key"]]:
            lines += [f"- {c['decisions']} decisions logged (full log: `bridge/stress_test_results/logs/{c['key']}.txt`). "
                      "The first ones after the daily plan:", "", "```"] + decisions[c["key"]] + ["```", ""]
        else:
            lines += ["- Nothing to decide beyond the daily plan: the reactor, the battery and the flywheels "
                      "followed the town all day without a single switching action.", ""]
    REPORT.write_text("\n".join(lines), encoding="utf-8")


# ═══════════════════════════════════════════════════════════════════════════
# STEP 7 — RUN THEM
# ═══════════════════════════════════════════════════════════════════════════

def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="The grid brain's nine stress tests.")
    parser.add_argument("keys", nargs="*", help="scenario letters (default: all): " + " ".join(s.key for s in SCENARIOS))
    parser.add_argument("--minutes", type=int, default=None, help="cut every window to this many minutes (smoke test)")
    parser.add_argument("--report", action="store_true", help="only rebuild the report from the saved results")
    args = parser.parse_args(argv)

    from dream_city.power_equipment.datasheet_reader import load_datasheets
    from smart_grid_ai.ai_data_loader import load_brain_config
    from smart_grid_ai.control_algorithm.control_algorithm import load_brain_files
    from dream_city.city_engine import VirtualCityEngine

    chosen = [s for s in SCENARIOS if not args.keys or s.key in args.keys]
    sheets, config = load_datasheets(), load_brain_config()
    if args.report:
        runs = [json.loads((LOGS / f"{s.key}.json").read_text(encoding="utf-8")) for s in SCENARIOS]
        write_report([r["card"] for r in runs], {r["card"]["key"]: r["decisions"] for r in runs}, sheets)
        print(f"Rebuilt {REPORT.relative_to(ROOT)} from the saved results.")
        return 0
    zone = config["site"]["timezone"]
    print("Loading the city (REPLAY) and the brain's data...")
    engine = VirtualCityEngine(mode="replay")
    data = load_brain_files(config)
    cards, decisions = [], {}
    for sc in chosen:
        started = time.perf_counter()
        card, rec, brain, start, k_event = run_scenario(sc, engine, sheets, config, data, args.minutes)
        plot_scenario(FIGURES / f"{sc.key}.png", sc, rec, start, k_event, sheets, zone)
        LOGS.mkdir(parents=True, exist_ok=True)
        (LOGS / f"{sc.key}.txt").write_text("\n".join(brain.log) + "\n", encoding="utf-8")
        cards.append(card)
        decisions[sc.key] = key_decisions(brain)
        # WHY save the scorecard too: re-running one scenario can then rebuild the whole report.
        (LOGS / f"{sc.key}.json").write_text(json.dumps({"card": card, "decisions": decisions[sc.key]}, indent=1),
                                             encoding="utf-8")
        print(f"  {sc.key}) {sc.title:<28} {card['lowest_hz']:6.2f}-{card['highest_hz']:5.2f} Hz  "
              f"not delivered {card['unserved_kwh']:9,.0f} kWh  curtailed {card['curtailed_kwh']:8,.0f} kWh  "
              f"breaks {card['break_total']:.0f}   ({time.perf_counter() - started:.0f} s)")
    saved = [LOGS / f"{s.key}.json" for s in SCENARIOS]
    if args.minutes is None and all(path.exists() for path in saved):
        runs = [json.loads(path.read_text(encoding="utf-8")) for path in saved]
        write_report([r["card"] for r in runs], {r["card"]["key"]: r["decisions"] for r in runs}, sheets)
        print(f"Wrote {REPORT.relative_to(ROOT)} from all {len(runs)} scenarios' results.")
    else:
        print("(A shortened run, or some scenarios never ran: the report was not rewritten.)")
    print(f"Safety-limit breaks in total: {sum(c['break_total'] for c in cards):.0f} (must be 0)")
    return 0 if all(c["break_total"] == 0 for c in cards) else 1


if __name__ == "__main__":
    sys.exit(main())
