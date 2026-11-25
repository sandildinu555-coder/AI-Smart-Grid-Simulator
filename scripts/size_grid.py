"""Size the grid's equipment from the data: a planning tool (world side).

    python scripts/size_grid.py            (about 1 minute: it writes LIVE's 2026 weather)

A power company sizes its plant from its history and checks the datasheets
(config/grid.yaml) against the result. This script prints five checks and the
datasheet table:

  1. REACTOR    rated MW = the peak total demand with ZERO solar x 1.15 (the
                brief's rule: the night-time peak plus a 15 % margin), for the
                2024 replay and for LIVE 2026 (30 MW of servers, on the weather
                LSTM's 2026 and on 2024's recorded weather)
  2. MIDDAY     how often the need falls below the reactor's 50 % floor: the
                surplus the battery absorbs first and curtailment ends
  3. BATTERY    a size from the 2024 forecast errors (the brain's saved
                forecaster): power = the 99th percentile of the hourly
                under-forecast, energy = one hour at that power
  4. FLYWHEELS  total power >= the biggest credible sudden change that is not
                a reactor trip: the data center falling to 10 % of its load
  5. TRIP       what a reactor trip needs: the lost output minus the
                flywheels = the load protection must remove in the same instant

World side: it reads the city's dataset and the engine's models, and the
brain's saved forecaster (as a planning tool, like a utility's planners).
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MARGIN = 1.15                      # the brief: cover the peak with zero solar + 15 %
LIVE_YEAR, LIVE_SERVERS_KW = 2026, 30_000.0
DC_DROP_TO = 0.10                  # scenario d: the data center falls to 10 % of its load


def up(x: float, step: float = 0.1) -> float:
    """Round up to the next `step` (a size is never rounded down)."""
    return math.ceil(x / step - 1e-9) * step


def section(title: str):
    # WHY plain '=': a Windows console (cp1252) can't print the box-drawing banner characters.
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")


# ═══════════════════════════════════════════════════════════════════════════
# 1. THE REACTOR: the peak with zero solar, plus 15 %
# ═══════════════════════════════════════════════════════════════════════════

def live_year_demand(year: int = LIVE_YEAR) -> pd.DataFrame:
    """LIVE's town in `year`: the weather LSTM's year (the app's seed), the
    demand model's houses and businesses, and the data center formula."""
    from smart_grid.core.site import load_site
    from smart_grid.virtual_city_engine import data_center
    from smart_grid.virtual_city_engine.demand_model import load as load_demand
    from smart_grid.virtual_city_engine.engine import DATASET_HOUSES, DEMAND_MODEL, WEATHER_COLUMNS, load_dataset
    from smart_grid.virtual_city_engine.weather_generator import in_year, load_weather_generator

    site = load_site()
    weather = load_weather_generator(load_dataset(), site, kind="lstm").year(year)
    predicted = load_demand(DEMAND_MODEL).predict(weather[list(WEATHER_COLUMNS)])
    table = in_year(weather.assign(per_house_kw=predicted["per_house_kw"], business_kw=predicted["business_kw"]), year)
    dc = data_center.power_kw(table["temp_c"].to_numpy(), data_center.it_capacity_kw(year))["total_kw"]
    return pd.DataFrame({"houses_kw": table["per_house_kw"] * DATASET_HOUSES, "business_kw": table["business_kw"],
                         "data_center_kw": dc, "temp_c": table["temp_c"]}, index=table.index)


def reactor(dataset: pd.DataFrame, live: pd.DataFrame) -> dict:
    from smart_grid.virtual_city_engine import data_center

    y2024 = dataset[dataset["date"] >= "2024-01-01"]
    peak_2024 = y2024["total_kw"].max() / 1000
    live_total = live[["houses_kw", "business_kw", "data_center_kw"]].sum(axis=1) / 1000
    dc_2026_on_2024 = data_center.power_kw(y2024["temp_c"].to_numpy(), LIVE_SERVERS_KW)["total_kw"]
    peak_2026_on_2024 = (y2024["town_kw"].to_numpy() + dc_2026_on_2024).max() / 1000
    section("1. REACTOR: rated = peak total demand with ZERO solar x 1.15")
    rows = [("2024 replay (recorded)", peak_2024, y2024.loc[y2024["total_kw"].idxmax(), "local_time"]),
            (f"LIVE {LIVE_YEAR} (weather LSTM, 30 MW of servers)", live_total.max(),
             str(live_total.idxmax().tz_convert("America/Chicago"))),
            (f"{LIVE_YEAR} servers on 2024's recorded weather", peak_2026_on_2024, "(a hotter-year check)")]
    for label, peak, when in rows:
        print(f"  {label:<48} peak {peak:6.2f} MW -> rated {up(peak * MARGIN):5.1f} MW   at {when}")
    rated_2024 = up(peak_2024 * MARGIN)
    rated_2026 = up(max(live_total.max(), peak_2026_on_2024) * MARGIN)
    print(f"\n  RECOMMENDATION: {rated_2024:.1f} MW for the 2024 stress tests (config/grid.yaml);")
    print(f"  {rated_2026:.1f} MW before LIVE {LIVE_YEAR}: add a second module of ~{rated_2026 - rated_2024:.0f} MW.")
    print(f"  WHY not build {rated_2026:.0f} MW now: its 50 % floor ({rated_2026 / 2:.1f} MW) would sit above what 2024 needs")
    return {"peak_2024": peak_2024, "rated_2024": rated_2024, "rated_2026": rated_2026}


# ═══════════════════════════════════════════════════════════════════════════
# 2. MIDDAY: when the need falls below the reactor's floor
# ═══════════════════════════════════════════════════════════════════════════

def midday(log: pd.DataFrame, sheets: dict, rated_2026: float) -> dict:
    need = log["nuclear_needed_kw"] / 1000
    in_2024 = log["local_time"].str[:4] == "2024"
    floor = sheets["nuclear_plant"]["rated_mw"] * sheets["nuclear_plant"]["min_fraction"]
    surplus = (floor - need[in_2024]).clip(lower=0)
    days = log.loc[in_2024, "local_time"].str[:10]
    daily = surplus.groupby(days.to_numpy()).sum()                         # MWh per day (1 h rows)
    share_2026 = float((need[in_2024] < rated_2026 / 2).mean())
    section(f"2. MIDDAY: need below the reactor's 50 % floor ({floor:.1f} MW), 2024")
    print(f"  need 2024: min {need[in_2024].min():.1f}, mean {need[in_2024].mean():.1f}, max {need[in_2024].max():.1f} MW")
    print(f"  hours below the floor: {int((surplus > 0).sum())} ({(surplus > 0).mean():.1%}), "
          f"on {int((daily > 0).sum())} days; worst surplus {surplus.max():.1f} MW")
    print(f"  surplus energy on those days: median {daily[daily > 0].median():.1f} MWh, max {daily.max():.1f} MWh")
    print(f"  (a {rated_2026:.0f} MW plant would sit above the 2024 need in {share_2026:.0%} of hours)")
    print("  -> the battery charges first; curtailing rooftop solar is the last step (stage 4)")
    return {"surplus_days": int((daily > 0).sum()), "surplus_max_mwh": float(daily.max())}


# ═══════════════════════════════════════════════════════════════════════════
# 3. BATTERY: from the 2024 forecast errors
# ═══════════════════════════════════════════════════════════════════════════

def battery(log_brain: pd.DataFrame, forecast: pd.DataFrame, sheets: dict) -> dict:
    from smart_grid.grid_brain.brain_data import load_brain_config
    from smart_grid.grid_brain.nuclear_forecast import build_samples, load_forecaster, split_samples

    config = load_brain_config()
    model = load_forecaster()
    samples = build_samples(log_brain, forecast)
    test = split_samples(samples, {"test": config["nuclear_forecast"]["split"]["test"]}, config["site"]["timezone"])["test"]
    shortfall = np.maximum(test.actual - model.predict(test), 0.0).ravel() / 1000      # MW the plan missed
    p99 = float(np.percentile(shortfall, 99))
    plant = sheets["nuclear_plant"]
    step = plant["rated_mw"] * plant["step_fraction"]
    ramp_per_min = plant["rated_mw"] * plant["ramp_fraction_per_min"]
    power = up(p99, 1.0)
    bridge_mwh = max(power - step, 0.0) ** 2 / (2 * ramp_per_min) / 60      # triangle: the gap while the reactor ramps
    section(f"3. BATTERY: from the 2024 forecast errors ({type(model).__name__}, {model.name})")
    print(f"  hourly under-forecast (shortfall) 2024: mean {shortfall.mean():.2f}, 99th percentile {p99:.2f}, "
          f"worst {shortfall.max():.2f} MW")
    print(f"  power  = 99th percentile, rounded up         -> {power:.0f} MW")
    print(f"  energy = one hour at that power (ASSUMPTION)  -> {power:.0f} MWh")
    if bridge_mwh > 0:
        print(f"  (bridging while the reactor ramps needs {bridge_mwh * 1000:.0f} kWh; the hour is for misses that last)")
    else:
        print(f"  (the reactor's quick step, {step:.1f} MW in seconds, already covers that miss; it then ramps "
              f"{ramp_per_min:.1f} MW/min. The hour is for misses that last)")
    print(f"  config/grid.yaml has {sheets['battery']['power_mw']:.0f} MW / {sheets['battery']['energy_mwh']:.0f} MWh")
    return {"p99": p99, "power": power}


# ═══════════════════════════════════════════════════════════════════════════
# 4-5. FLYWHEELS and the REACTOR TRIP: the fast seconds
# ═══════════════════════════════════════════════════════════════════════════

def fast_seconds(dataset: pd.DataFrame, live: pd.DataFrame, log: pd.DataFrame, sheets: dict) -> dict:
    y2024 = dataset[dataset["date"] >= "2024-01-01"]
    drop_2024 = (1 - DC_DROP_TO) * y2024["data_center_kw"].max() / 1000
    drop_2026 = (1 - DC_DROP_TO) * live["data_center_kw"].max() / 1000
    solar_max = log.loc[log["local_time"].str[:4] == "2024", "rooftop_solar_kw"].max() / 1000
    fly = sheets["flywheels"]
    unit_kw = fly["unit"]["power_kw"]
    fleet_mw = sum(bank["units"] for bank in fly["banks"]) * unit_kw / 1000
    section("4. FLYWHEELS: total power >= the biggest credible sudden change (not a reactor trip)")
    print(f"  data center falls to 10 %, 2024:          -{drop_2024:5.1f} MW at once   (the biggest)")
    print(f"  data center falls to 10 %, LIVE {LIVE_YEAR}:     -{drop_2026:5.1f} MW at once")
    print(f"  fault in one house tile (scenario c):     + 5.0 MW at once")
    print(f"  cloud: rooftop solar -80 % in 60 s:       +{0.8 * solar_max:5.1f} MW over a minute (slower: the battery can follow)")
    print(f"  RECOMMENDATION: >= {up(drop_2024, 1.0):.0f} MW for 2024, >= {up(drop_2026, 1.0):.0f} MW before LIVE {LIVE_YEAR}")
    print(f"  config/grid.yaml has {fleet_mw:.0f} MW in 3 banks ({' + '.join(str(b['units'] * unit_kw // 1000) for b in fly['banks'])} MW)")

    need = log["nuclear_needed_kw"] / 1000
    in_2024 = log["local_time"].str[:4] == "2024"
    lost = need[in_2024].max()
    dc_min_2024 = y2024["data_center_kw"].min() / 1000
    section("5. REACTOR TRIP: the one event storage alone can't hold")
    print(f"  a trip loses the reactor's whole output: up to {lost:.1f} MW (the 2024 peak need)")
    print(f"  the flywheels cover {fleet_mw:.0f} MW within the second; the battery is dispatched by the brain (1 s later)")
    print(f"  so up to {lost - fleet_mw:.1f} MW of load must leave IN THE SAME INSTANT, before any brain can act")
    print(f"  -> the brain ARMS a remedial action scheme: protection sends the data center to its own")
    print(f"     generators the moment the reactor trips (it draws at least {dc_min_2024:.1f} MW in 2024)")
    print("  -> without it, the frequency falls below the 58.5 Hz trip band (tests/grid_assets/test_grid.py)")
    return {"dc_drop_2024": drop_2024, "dc_drop_2026": drop_2026, "fleet_mw": fleet_mw, "trip_lost": lost}


# ═══════════════════════════════════════════════════════════════════════════
# The datasheet table
# ═══════════════════════════════════════════════════════════════════════════

def datasheet_table(sheets: dict):
    nuc, bat, fly, grid = sheets["nuclear_plant"], sheets["battery"], sheets["flywheels"], sheets["grid"]
    unit = fly["unit"]
    usable = lambda units: units * unit["usable_energy_kwh"] / 1000
    rows = [
        ("Reactor", "rated power", f"{nuc['rated_mw']} MW", "size_grid.py: 2024 peak x 1.15"),
        ("", "minimum", f"{nuc['min_fraction']:.0%} = {nuc['rated_mw'] * nuc['min_fraction']:.1f} MW", "brief"),
        ("", "ramp", f"{nuc['ramp_fraction_per_min']:.0%}/min = {nuc['rated_mw'] * nuc['ramp_fraction_per_min']:.2f} MW/min", "brief"),
        ("", "quick step", f"{nuc['step_fraction']:.0%} = {nuc['rated_mw'] * nuc['step_fraction']:.2f} MW, tau {nuc['step_time_constant_s']} s", "brief; tau ASSUMPTION"),
        ("", "steam bypass", f"{nuc['bypass_fraction']:.0%} = {nuc['rated_mw'] * nuc['bypass_fraction']:.2f} MW, tau {nuc['bypass_time_constant_s']} s", "ASSUMPTION"),
        ("", "over-speed governor", f"{nuc['overspeed_droop']:.0%} droop, deadband {nuc['overspeed_deadband_hz']} Hz", "ASSUMPTION"),
        ("", "inertia H", f"{nuc['inertia_h_s']} s", "ASSUMPTION (steam units 2-9 s)"),
        ("Battery", "power / energy", f"{bat['power_mw']} MW / {bat['energy_mwh']} MWh", "ASSUMPTION; size_grid.py checks"),
        ("", "round trip", f"{bat['round_trip_efficiency']:.0%}", "ASSUMPTION (Li-ion 85-90 %)"),
        ("", "state of charge", f"{bat['soc_limits'][0]:.0%}-{bat['soc_limits'][1]:.0%}", "brief"),
        ("Flywheels", "unit", f"{unit['power_kw']} kW / {unit['usable_energy_kwh']} kWh usable", "Beacon Gen4"),
    ]
    for bank in fly["banks"]:
        rows.append(("", f"bank {bank['name']}", f"{bank['units']} units = {bank['units'] * unit['power_kw'] / 1000:.0f} MW / "
                                                 f"{usable(bank['units']):.2f} MWh", "size_grid.py"))
    rows += [
        ("", "speed band", f"{fly['speed_band'][0]:.0%}-{fly['speed_band'][1]:.0%}, normal {fly['normal_speed']:.0%}, "
                           f"warning {fly['warning_speed']:.0%}", "brief"),
        ("", "standby loss", f"{fly['standby_loss_fraction']:.0%} of rated", "brief"),
        ("", "lead response", f"deadband {fly['lead_response']['deadband_hz']} Hz, full at +{fly['lead_response']['full_power_at_hz']} Hz, "
                              f"H {fly['lead_response']['synthetic_inertia_h_s']} s", "ASSUMPTION"),
        ("", "reserve response", f"deadband {fly['reserve_response']['deadband_hz']} Hz, full at +{fly['reserve_response']['full_power_at_hz']} Hz", "ASSUMPTION"),
        ("Grid", "frequency bands", f"normal {grid['frequency_hz']['normal_band']}, safe {grid['frequency_hz']['safe_band']}", "ASSUMPTION"),
        ("", "trip band", f"{grid['frequency_hz']['trip_band']} Hz", "ASSUMPTION"),
        ("", "load damping D / motors H", f"{grid['load_damping']} / {grid['motor_inertia_h_s']} s", "ASSUMPTION"),
        ("Breakers", "backup generators", "hospital, police, town hall: 10 s; data center: UPS + 10 s", "NFPA 110 Type 10"),
        ("", "data center", f"training {sheets['breakers']['data_center']['training_share']:.0%} pausable in "
                            f"{sheets['breakers']['data_center']['pause_time_s']:.0f} s", "ASSUMPTION"),
    ]
    section("DATASHEETS (config/grid.yaml)")
    for equipment, item, value, source in rows:
        print(f"  {equipment:<10} {item:<26} {value:<52} {source}")


def main() -> int:
    from smart_grid.grid_assets.datasheets import load_datasheets
    from smart_grid.grid_brain.brain_data import load_brain_config, load_meter_log, load_weather_forecast
    from smart_grid.virtual_city_engine.engine import load_dataset

    sheets = load_datasheets()
    dataset = load_dataset()
    log = pd.read_csv(ROOT / "data_for_brain" / "meter_log_hourly.csv")
    print(f"Writing LIVE {LIVE_YEAR}'s weather with the LSTM and its demand...")
    live = live_year_demand()
    sizes = reactor(dataset, live)
    midday(log, sheets, sizes["rated_2026"])
    config = load_brain_config()
    battery(load_meter_log(config), load_weather_forecast(config), sheets)
    fast_seconds(dataset, live, log, sheets)
    datasheet_table(sheets)
    return 0


if __name__ == "__main__":
    sys.exit(main())
