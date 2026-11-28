"""Size the grid's equipment from the data: a planning tool (world side).

    python bridge/size_equipment.py            (about 1 minute: it writes LIVE's 2026 weather)

A power company sizes its plant from its history and checks the datasheets
(bridge/settings/grid.yaml) against the result. This script prints six checks and the
datasheet table:

  1. REACTOR    the plant covers the whole city with ZERO solar in LIVE 2026:
                peak total demand x 1.15 (the brief's 15 % margin), shared by
                the plant's modules (2), each rounded up
  2. MODULES    on how many 2024 days one module is enough (the daily
                planner's rule), and the surplus below the running modules'
                floor that the battery soaks up first and curtailment (or
                steam bypass) ends. With a what-if: one module + the battery
  2b. WASTE     2024 next to LIVE 2026, hour by hour with the brain's rules: hours
                below the running floor, MWh curtailed, MWh of steam dumped
  3. BATTERY    the configured 10 MW / 20 MWh against the 2024 forecast misses
                (the brain's saved forecaster) and against the midday surplus
  4. FLYWHEELS  the flywheels alone hold the first second of the biggest
                credible sudden change that is not a reactor trip (the data
                center falling to 10 %) until the battery takes over:
                flywheels >= that change - the battery's power
  5. MODULE TRIP  one module trips at the peak: can storage and the other
                module cover it at once, and for how long?
  6. PLANT TRIP   both modules trip: the load protection must remove in the
                same instant
  7. ROTORS     the flywheels' physical speed (rpm and rad/s)

World side: it reads the city's dataset and the engine's models, and the
brain's saved forecaster (as a planning tool, like a utility's planners).
"""

from __future__ import annotations

import math
import sys

import numpy as np
import pandas as pd

from bridge.folders import DATA_FOR_THE_AI

MARGIN = 1.15                      # the brief: cover the peak with zero solar + 15 %
LIVE_YEAR, LIVE_SERVERS_KW = 2026, 30_000.0
DC_DROP_TO = 0.10                  # scenario d: the data center falls to 10 % of its load
LEAD_BANK_MW = 4.0                 # the lead bank keeps its 4 MW (inertia + small corrections)
OLD_PLANT_MW = 40.6                # stage 5's single reactor, for comparison


def up(x: float, step: float = 0.1) -> float:
    """Round up to the next `step` (a size is never rounded down)."""
    return math.ceil(x / step - 1e-9) * step


def section(title: str):
    # WHY plain '=': a Windows console (cp1252) can't print the box-drawing banner characters.
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")


# ═══════════════════════════════════════════════════════════════════════════
# 1. THE REACTOR: LIVE 2026's peak with zero solar, plus 15 %, in two modules
# ═══════════════════════════════════════════════════════════════════════════

def live_year_demand(year: int = LIVE_YEAR) -> pd.DataFrame:
    """LIVE's town in `year`: the weather LSTM's year (the app's seed), the
    demand model's houses and businesses, and the data center formula."""
    from dream_city.time_and_sky.town_location import load_site
    from dream_city.electricity_use import data_center_power
    from dream_city.electricity_use.electricity_demand_mlp import load as load_demand
    from dream_city.city_engine import DATASET_HOUSES, WEATHER_COLUMNS, load_dataset
    from dream_city.folders import DEMAND_MODEL
    from dream_city.weather.weather_generator import in_year, load_weather_generator

    site = load_site()
    weather = load_weather_generator(load_dataset(), site, kind="lstm").year(year)
    predicted = load_demand(DEMAND_MODEL).predict(weather[list(WEATHER_COLUMNS)])
    table = in_year(weather.assign(per_house_kw=predicted["per_house_kw"], business_kw=predicted["business_kw"]), year)
    dc = data_center_power.power_kw(table["temp_c"].to_numpy(), data_center_power.it_capacity_kw(year))["total_kw"]
    return pd.DataFrame({"houses_kw": table["per_house_kw"] * DATASET_HOUSES, "business_kw": table["business_kw"],
                         "data_center_kw": dc, "temp_c": table["temp_c"], "solar_w_m2": table["solar_w_m2"]},
                        index=table.index)


def reactor(dataset: pd.DataFrame, live: pd.DataFrame, sheets: dict) -> dict:
    from dream_city.electricity_use import data_center_power

    y2024 = dataset[dataset["date"] >= "2024-01-01"]
    peak_2024 = y2024["total_kw"].max() / 1000
    live_total = live[["houses_kw", "business_kw", "data_center_kw"]].sum(axis=1) / 1000
    dc_2026_on_2024 = data_center_power.power_kw(y2024["temp_c"].to_numpy(), LIVE_SERVERS_KW)["total_kw"]
    peak_2026_on_2024 = (y2024["town_kw"].to_numpy() + dc_2026_on_2024).max() / 1000
    n = int(sheets["nuclear_plant"]["modules"])
    section(f"1. REACTOR: the plant covers the city with ZERO solar in LIVE {LIVE_YEAR}, x 1.15, in {n} modules")
    rows = [("2024 replay (recorded)", peak_2024, y2024.loc[y2024["total_kw"].idxmax(), "local_time"]),
            (f"LIVE {LIVE_YEAR} (weather LSTM, 30 MW of servers)", live_total.max(),
             str(live_total.idxmax().tz_convert("America/Chicago"))),
            (f"{LIVE_YEAR} servers on 2024's recorded weather", peak_2026_on_2024, "(a hotter-year check)")]
    for label, peak, when in rows:
        print(f"  {label:<48} peak {peak:6.2f} MW -> x 1.15 = {up(peak * MARGIN):5.1f} MW   at {when}")
    plant = up(max(live_total.max(), peak_2026_on_2024) * MARGIN)
    module = up(plant / n)
    print(f"\n  RECOMMENDATION: the plant {plant:.1f} MW = {n} modules of {module:.1f} MW ({n * module:.1f} MW installed)")
    print(f"  bridge/settings/grid.yaml has {n} x {sheets['nuclear_plant']['module_rated_mw']} MW")
    print(f"  one module: floor {module * sheets['nuclear_plant']['min_fraction']:.1f} MW, "
          f"quick step {module * sheets['nuclear_plant']['step_fraction']:.2f} MW, "
          f"ramp {module * sheets['nuclear_plant']['ramp_fraction_per_min']:.2f} MW/min")
    return {"peak_2024": peak_2024, "plant": plant, "module": module}


# ═══════════════════════════════════════════════════════════════════════════
# 2. MODULES: one or two each day, and the surplus below the floor
# ═══════════════════════════════════════════════════════════════════════════

def modules_per_day(log: pd.DataFrame, sheets: dict, brain: dict) -> dict:
    """The daily planner's rule on 2024 (with a perfect forecast), and the surplus below the floor."""
    nuc = sheets["nuclear_plant"]
    module, n = float(nuc["module_rated_mw"]), int(nuc["modules"])
    floor_one = module * float(nuc["min_fraction"])
    margin = 1.0 + float(brain["controller"]["planner"]["one_module_margin"])
    in_2024 = log["local_time"].str[:4] == "2024"
    need = (log.loc[in_2024, "nuclear_needed_kw"] / 1000).to_numpy()
    days = log.loc[in_2024, "local_time"].str[:10].to_numpy()
    frame = pd.DataFrame({"day": days, "need": need})
    peaks = frame.groupby("day")["need"].transform("max")
    running = np.minimum(np.ceil(peaks * margin / module), n).clip(lower=1)
    floor = running * floor_one
    surplus = (floor - frame["need"]).clip(lower=0)                      # MW below the floor (1 h rows: MWh)
    old_surplus = (OLD_PLANT_MW * float(nuc["min_fraction"]) - frame["need"]).clip(lower=0)
    one_days = int((frame.assign(r=running).groupby("day")["r"].first() == 1).sum())
    # WHAT IF: one module whenever ONE module + the battery can carry the day's peak
    # (the battery covering the hours above the module, from 80 % down to its 30 % floor).
    bat = sheets["battery"]
    b = brain["controller"]["battery"]
    usable = (float(b["before_peak"]) - float(b["normal_floor"])) * float(bat["energy_mwh"])
    above = (frame["need"] - module / margin).clip(lower=0)
    per_day = frame.assign(above=above).groupby("day").agg(peak=("need", "max"), above=("above", "sum"))
    one_plus_battery = (per_day["peak"] <= module / margin + float(bat["power_mw"])) & (per_day["above"] <= usable)
    whatif_running = frame["day"].map(lambda d: 1 if one_plus_battery[d] else n)
    whatif_surplus = (whatif_running * floor_one - frame["need"]).clip(lower=0)
    section("2. MODULES: one or two each day (the daily planner's rule), 2024 with a perfect forecast")
    print(f"  need 2024: min {need.min():.1f}, mean {need.mean():.1f}, max {need.max():.1f} MW")
    print(f"  rule: one module when the day's peak x {margin:.2f} <= {module:.1f} MW")
    print(f"  -> one module on {one_days} days (floor {floor_one:.1f} MW), two on {len(per_day) - one_days} days "
          f"(floor {2 * floor_one:.1f} MW)")
    print(f"  hours below the running floor: {int((surplus > 0).sum())} of {len(surplus)} ({(surplus > 0).mean():.0%}); "
          f"surplus {surplus.sum():,.0f} MWh in the year")
    print(f"  (stage 5's single {OLD_PLANT_MW} MW reactor, floor {OLD_PLANT_MW / 2:.1f} MW: "
          f"{int((old_surplus > 0).sum())} hours, {old_surplus.sum():,.0f} MWh)")
    print(f"  WHAT IF one module + the battery when they can carry the peak (<= {usable:.0f} MWh above the module):")
    print(f"     one module on {int(one_plus_battery.sum())} days; surplus {whatif_surplus.sum():,.0f} MWh in the year")
    print("  -> the battery soaks up surplus first (up to 80 %); then rooftop solar is curtailed;")
    print("     at night (no solar) the only way down is steam bypass: wasted heat")
    return {"one_days": one_days, "surplus_mwh": float(surplus.sum()), "old_surplus_mwh": float(old_surplus.sum()),
            "whatif_days": int(one_plus_battery.sum()), "whatif_surplus_mwh": float(whatif_surplus.sum())}


def waste_year(need_mw: np.ndarray, solar_mw: np.ndarray, days: np.ndarray, sheets: dict, brain: dict) -> dict:
    """One year, HOUR BY HOUR, with the brain's rules and a perfect forecast:
      - modules: one on days whose peak x (1 + one_module_margin) fits in one module;
      - below the running floor, the battery soaks up the surplus (up to 80 %,
        rating 10 MW, charging efficiency); the rest is curtailed rooftop solar
        (at most that hour's solar); what is still left is steam dumped;
      - above the floor, a battery above its rest band gives its extra back
        (at most half its rating, like the dispatcher), trimming the reactor.
    An ESTIMATE: hourly averages, no second-by-second physics."""
    nuc, bat = sheets["nuclear_plant"], sheets["battery"]
    rules = brain["controller"]["battery"]
    module = float(nuc["module_rated_mw"])
    floor_one = module * float(nuc["min_fraction"])
    margin = 1.0 + float(brain["controller"]["planner"]["one_module_margin"])
    cap, power = float(bat["energy_mwh"]), float(bat["power_mw"])
    eta = math.sqrt(float(bat["round_trip_efficiency"]))
    ceiling, rest_high = float(rules["normal_ceiling"]) * cap, float(rules["rest_band"][1]) * cap
    frame = pd.DataFrame({"day": days, "need": need_mw, "solar": solar_mw})
    peaks = frame.groupby("day")["need"].transform("max").to_numpy()
    running = np.clip(np.ceil(peaks * margin / module), 1, int(nuc["modules"]))
    floor = running * floor_one
    stored = float(bat["initial_soc"]) * cap
    curtailed = dumped = 0.0
    for need, sun, low in zip(need_mw, solar_mw, floor):
        surplus = low - need
        if surplus > 0:
            soak = min(surplus, power, (ceiling - stored) / eta)
            stored += soak * eta
            rest = surplus - soak
            cut = min(rest, sun)
            curtailed += cut
            dumped += rest - cut
        elif stored > rest_high:
            give = min(stored - rest_high, 0.5 * power, need - low)     # never pushing the reactor below its floor
            stored -= give / eta
    one_days = int(pd.Series(running, index=days).groupby(level=0).first().eq(1).sum())
    return {"hours_below": int((floor > need_mw).sum()), "hours": len(need_mw), "curtailed": curtailed,
            "dumped": dumped, "one_days": one_days, "days": int(pd.Series(days).nunique())}


def waste(log: pd.DataFrame, live: pd.DataFrame, sheets: dict, brain: dict) -> dict:
    """2024 (recorded) next to LIVE 2026 (the weather LSTM's year), the same rules."""
    in_2024 = log["local_time"].str[:4] == "2024"
    y2024 = log[in_2024]
    r2024 = waste_year((y2024["nuclear_needed_kw"] / 1000).to_numpy(), (y2024["rooftop_solar_kw"] / 1000).to_numpy(),
                       y2024["local_time"].str[:10].to_numpy(), sheets, brain)
    # LIVE 2026's rooftop solar from its sunlight. # ASSUMPTION: the same kW per W/m2 as 2024's
    # fleet (a least-squares fit through zero); WHY not the engine hour by hour: ~45 ms x 8,760 hours.
    k = float((y2024["rooftop_solar_kw"] * y2024["solar_w_m2"]).sum() / (y2024["solar_w_m2"] ** 2).sum()) / 1000
    solar = live["solar_w_m2"].to_numpy() * k
    total = live[["houses_kw", "business_kw", "data_center_kw"]].sum(axis=1).to_numpy() / 1000
    days = live.index.tz_convert("America/Chicago").strftime("%Y-%m-%d").to_numpy()
    r2026 = waste_year(total - solar, solar, days, sheets, brain)
    section("2b. WASTE: 2024 next to LIVE 2026, hour by hour with the brain's rules (an estimate)")
    print(f"  {'':<34} {'2024 (recorded)':>22} {'LIVE 2026 (LSTM)':>22}")
    rows = [("hours below the running floor", lambda r: f"{r['hours_below']:,} of {r['hours']:,} ({r['hours_below'] / r['hours']:.0%})"),
            ("rooftop solar curtailed (MWh)", lambda r: f"{r['curtailed']:,.0f}"),
            ("steam dumped (MWh)", lambda r: f"{r['dumped']:,.0f}"),
            ("curtailed + dumped (MWh)", lambda r: f"{r['curtailed'] + r['dumped']:,.0f}"),
            ("one-module days", lambda r: f"{r['one_days']} of {r['days']}")]
    for label, show in rows:
        print(f"  {label:<34} {show(r2024):>22} {show(r2026):>22}")
    print(f"  (LIVE 2026's rooftop solar = its sunlight x {k * 1000:.2f} kW per W/m2, 2024's fleet ratio)")
    print("  WHY 2026 wastes less: 30 MW of servers lift the need above two modules' 28.2 MW floor most hours;")
    print("  the plant was sized for 2026, so 2024 is the year it is too big for")
    return {"2024": r2024, "2026": r2026}


# ═══════════════════════════════════════════════════════════════════════════
# 3. BATTERY: the configured size against the forecast misses
# ═══════════════════════════════════════════════════════════════════════════

def battery(log_brain: pd.DataFrame, forecast: pd.DataFrame, sheets: dict, brain: dict) -> dict:
    from smart_grid_ai.nuclear_forecaster.nuclear_forecaster import build_samples, load_forecaster, split_samples

    model = load_forecaster()
    samples = build_samples(log_brain, forecast)
    test = split_samples(samples, {"test": brain["nuclear_forecast"]["split"]["test"]}, brain["site"]["timezone"])["test"]
    shortfall = np.maximum(test.actual - model.predict(test), 0.0).ravel() / 1000      # MW the plan missed
    p99 = float(np.percentile(shortfall, 99))
    bat = sheets["battery"]
    b = brain["controller"]["battery"]
    window = (float(b["normal_ceiling"]) - float(b["normal_floor"])) * float(bat["energy_mwh"])
    section(f"3. BATTERY: {bat['power_mw']:.0f} MW / {bat['energy_mwh']:.0f} MWh against the 2024 forecast misses")
    print(f"  hourly under-forecast (shortfall) 2024: mean {shortfall.mean():.2f}, 99th percentile {p99:.2f}, "
          f"worst {shortfall.max():.2f} MW")
    print(f"  power: {bat['power_mw']:.0f} MW = {bat['power_mw'] / p99:.1f} x the 99th percentile miss "
          f"(stage 5's 3 MW was sized to exactly that)")
    print(f"  energy the brain may use normally (30-80 %): {window:.0f} MWh = {window / p99:.1f} h of the 99th percentile miss")
    print(f"  emergency reserve (10-30 %): {(float(b['normal_floor']) - float(bat['soc_limits'][0])) * float(bat['energy_mwh']):.0f} MWh")
    return {"p99": p99}


# ═══════════════════════════════════════════════════════════════════════════
# 4. FLYWHEELS: the first second, until the battery takes over
# ═══════════════════════════════════════════════════════════════════════════

def flywheels(dataset: pd.DataFrame, live: pd.DataFrame, log: pd.DataFrame, sheets: dict) -> dict:
    y2024 = dataset[dataset["date"] >= "2024-01-01"]
    drop_2024 = (1 - DC_DROP_TO) * y2024["data_center_kw"].max() / 1000
    drop_2026 = (1 - DC_DROP_TO) * live["data_center_kw"].max() / 1000
    solar_max = log.loc[log["local_time"].str[:4] == "2024", "rooftop_solar_kw"].max() / 1000
    fly = sheets["flywheels"]
    unit_kw = fly["unit"]["power_kw"]
    bat_mw = float(sheets["battery"]["power_mw"])
    fleet_mw = sum(bank["units"] for bank in fly["banks"]) * unit_kw / 1000
    biggest = max(drop_2024, drop_2026)
    need_mw = up(biggest - bat_mw, 1.0)
    reserve_each = up((need_mw - LEAD_BANK_MW) / 2, 1.0)
    section("4. FLYWHEELS: hold the first second of the biggest sudden change, until the battery takes over")
    print(f"  data center falls to 10 %, 2024:          -{drop_2024:5.1f} MW at once")
    print(f"  data center falls to 10 %, LIVE {LIVE_YEAR}:     -{drop_2026:5.1f} MW at once   (the biggest)")
    print(f"  fault in one house tile (scenario c):     + 5.0 MW at once")
    print(f"  cloud: rooftop solar -80 % in 60 s:       +{0.8 * solar_max:5.1f} MW over a minute (the battery can follow)")
    print(f"  the battery answers within ~1.2 s (the brain's next second + its 0.2 s inverter lag) with {bat_mw:.0f} MW")
    print(f"  RECOMMENDATION: flywheels >= {biggest:.1f} - {bat_mw:.0f} = {need_mw:.0f} MW: lead {LEAD_BANK_MW:.0f} MW + "
          f"2 reserves of {reserve_each:.0f} MW = {LEAD_BANK_MW + 2 * reserve_each:.0f} MW (stage 5 had 24 MW)")
    print(f"  bridge/settings/grid.yaml has {fleet_mw:.0f} MW in 3 banks "
          f"({' + '.join(str(b['units'] * unit_kw // 1000) for b in fly['banks'])} MW). "
          "The stress tests check every safety limit with it (scenario d is the one to watch)")
    return {"dc_drop_2024": drop_2024, "dc_drop_2026": drop_2026, "fleet_mw": fleet_mw,
            "recommended_mw": LEAD_BANK_MW + 2 * reserve_each}


# ═══════════════════════════════════════════════════════════════════════════
# 5-6. TRIPS: one module, then the whole plant
# ═══════════════════════════════════════════════════════════════════════════

def trips(dataset: pd.DataFrame, log: pd.DataFrame, sheets: dict, brain: dict) -> dict:
    nuc, bat = sheets["nuclear_plant"], sheets["battery"]
    module = float(nuc["module_rated_mw"])
    step = module * float(nuc["step_fraction"])
    ramp = module * float(nuc["ramp_fraction_per_min"])
    fleet_mw = sum(bank["units"] for bank in sheets["flywheels"]["banks"]) * sheets["flywheels"]["unit"]["power_kw"] / 1000
    in_2024 = log["local_time"].str[:4] == "2024"
    peak = (log.loc[in_2024, "nuclear_needed_kw"] / 1000).max()
    lost = peak / 2                                   # two modules share the peak equally
    cover = fleet_mw + float(bat["power_mw"]) + step
    gap_for_good = max(peak - module, 0.0)            # what one module can never cover
    b = brain["controller"]["battery"]
    stored = (float(b["before_peak"]) - float(b["emergency_floor"])) * float(bat["energy_mwh"])
    section("5. MODULE TRIP: one module trips at the 2024 peak")
    print(f"  the 2024 peak need {peak:.1f} MW, shared: each module makes {lost:.1f} MW")
    print(f"  at once: flywheels {fleet_mw:.0f} MW + battery {bat['power_mw']:.0f} MW + the other module's quick step "
          f"{step:.2f} MW = {cover:.1f} MW  -> {'covered' if cover >= lost else 'NOT covered: arm the data center'}")
    print(f"  then the other module ramps {ramp:.2f} MW/min up to {module:.1f} MW: {gap_for_good:.1f} MW it can never cover")
    if gap_for_good > 0:
        print(f"  the battery (80 % -> 10 % in an emergency = {stored:.0f} MWh) carries that for "
              f"{stored / gap_for_good * 60:.0f} min; the brain pauses data center training once it would last < "
              f"{b['hold_minutes']} min")
    print("  -> the brain re-checks every second whether one module makes more than storage + the other module")
    print("     can cover at once, and arms the data center for a module trip only then")

    y2024 = dataset[dataset["date"] >= "2024-01-01"]
    dc_min_2024 = y2024["data_center_kw"].min() / 1000
    section("6. PLANT TRIP: both modules trip, the one event storage alone can't hold")
    print(f"  a trip of both modules loses the plant's whole output: up to {peak:.1f} MW (the 2024 peak need)")
    print(f"  the flywheels cover {fleet_mw:.0f} MW within the second; the battery is dispatched by the brain (1 s later)")
    print(f"  so up to {peak - fleet_mw:.1f} MW of load must leave IN THE SAME INSTANT, before any brain can act")
    print(f"  -> the brain ARMS a remedial action scheme: protection sends the data center to its own")
    print(f"     generators the moment the plant trips (it draws at least {dc_min_2024:.1f} MW in 2024)")
    return {"module_trip_lost": lost, "module_trip_cover": cover, "plant_trip_lost": peak}


def rotors(sheets: dict):
    unit = sheets["flywheels"]["unit"]
    fly = sheets["flywheels"]
    max_rpm = float(unit["max_rpm"])
    w_max = max_rpm * 2 * math.pi / 60
    full_j = float(unit["usable_energy_kwh"]) / (fly["speed_band"][1] ** 2 - fly["speed_band"][0] ** 2) * 3.6e6
    inertia = 2 * full_j / w_max ** 2
    section("7. ROTORS: one Beacon Gen4 flywheel's physical speed")
    print(f"  maximum {max_rpm:,.0f} rpm = {w_max:,.0f} rad/s; full-speed energy {full_j / 3.6e6:.1f} kWh "
          f"-> I = 2E / w^2 = {inertia:.0f} kg m^2")
    for label, s in (("floor", fly["speed_band"][0]), ("low warning", fly["low_warning_speed"]),
                     ("normal", fly["normal_speed"]), ("warning", fly["warning_speed"]), ("maximum", fly["speed_band"][1])):
        print(f"  {label:<12} {s:4.0%} = {s * max_rpm:7,.0f} rpm = {s * w_max:6,.0f} rad/s, "
              f"{s * s * full_j / 3.6e6:5.1f} kWh stored")


# ═══════════════════════════════════════════════════════════════════════════
# The datasheet table
# ═══════════════════════════════════════════════════════════════════════════

def datasheet_table(sheets: dict, brain: dict):
    nuc, bat, fly, grid = sheets["nuclear_plant"], sheets["battery"], sheets["flywheels"], sheets["grid"]
    unit = fly["unit"]
    b = brain["controller"]["battery"]
    module = nuc["module_rated_mw"]
    usable = lambda units: units * unit["usable_energy_kwh"] / 1000
    rows = [
        ("Reactor", "modules", f"{nuc['modules']} x {module} MW = {nuc['modules'] * module:.1f} MW",
         "size_equipment.py: LIVE 2026 peak x 1.15"),
        ("", "minimum (each)", f"{nuc['min_fraction']:.0%} = {module * nuc['min_fraction']:.1f} MW", "brief"),
        ("", "ramp (each)", f"{nuc['ramp_fraction_per_min']:.0%}/min = {module * nuc['ramp_fraction_per_min']:.2f} MW/min", "brief"),
        ("", "quick step (each)", f"{nuc['step_fraction']:.0%} = {module * nuc['step_fraction']:.2f} MW, tau {nuc['step_time_constant_s']} s", "brief; tau ASSUMPTION"),
        ("", "steam bypass (each)", f"{nuc['bypass_fraction']:.0%} = {module * nuc['bypass_fraction']:.2f} MW, tau {nuc['bypass_time_constant_s']} s", "ASSUMPTION"),
        ("", "over-speed governor", f"{nuc['overspeed_droop']:.0%} droop, deadband {nuc['overspeed_deadband_hz']} Hz", "ASSUMPTION"),
        ("", "inertia H (each)", f"{nuc['inertia_h_s']} s on {module} MW", "ASSUMPTION (steam units 2-9 s)"),
        ("", "start a module", f"{nuc['start_hours']:.0f} h, then 10 min loading to its floor", "ASSUMPTION"),
        ("Battery", "power / energy", f"{bat['power_mw']:.0f} MW / {bat['energy_mwh']:.0f} MWh", "brief (stage 6)"),
        ("", "round trip", f"{bat['round_trip_efficiency']:.0%}", "ASSUMPTION (Li-ion 85-90 %)"),
        ("", "hard limits", f"{bat['soc_limits'][0]:.0%}-{bat['soc_limits'][1]:.0%}", "brief"),
        ("", "brain's rules", f"rest {b['rest_band'][0]:.0%}-{b['rest_band'][1]:.0%}, floor {b['normal_floor']:.0%} "
                              f"(10 % emergency), ceiling {b['normal_ceiling']:.0%}", "brain.yaml"),
        ("Flywheels", "unit", f"{unit['power_kw']} kW / {unit['usable_energy_kwh']} kWh usable, max {unit['max_rpm']:,} rpm",
         "Beacon Gen4"),
    ]
    for bank in fly["banks"]:
        rows.append(("", f"bank {bank['name']}", f"{bank['units']} units = {bank['units'] * unit['power_kw'] / 1000:.0f} MW / "
                                                 f"{usable(bank['units']):.2f} MWh", "size_equipment.py"))
    rows += [
        ("", "speed band", f"{fly['speed_band'][0]:.0%}-{fly['speed_band'][1]:.0%}, normal {fly['normal_speed']:.0%} "
                           f"({fly['normal_speed'] * unit['max_rpm']:,.0f} rpm), warning {fly['warning_speed']:.0%}", "brief"),
        ("", "standby loss", f"{fly['standby_loss_fraction']:.0%} of rated", "brief"),
        ("", "lead response", f"deadband {fly['lead_response']['deadband_hz']} Hz, full at +{fly['lead_response']['full_power_at_hz']} Hz, "
                              f"{fly['lead_response']['synthetic_inertia_mws']} MW s", "ASSUMPTION"),
        ("", "reserve response", f"deadband {fly['reserve_response']['deadband_hz']} Hz, full at +{fly['reserve_response']['full_power_at_hz']} Hz", "ASSUMPTION"),
        ("Grid", "frequency bands", f"normal {grid['frequency_hz']['normal_band']}, safe {grid['frequency_hz']['safe_band']}", "ASSUMPTION"),
        ("", "trip band", f"{grid['frequency_hz']['trip_band']} Hz", "ASSUMPTION"),
        ("", "load damping D / motors", f"{grid['load_damping']} / {grid['motor_inertia_mws']} MW s", "ASSUMPTION"),
        ("Breakers", "backup generators", "hospital, police, town hall: 10 s; data center: UPS + 10 s", "NFPA 110 Type 10"),
        ("", "data center", f"training {sheets['breakers']['data_center']['training_share']:.0%} pausable in "
                            f"{sheets['breakers']['data_center']['pause_time_s']:.0f} s", "ASSUMPTION"),
    ]
    section("DATASHEETS (bridge/settings/grid.yaml)")
    for equipment, item, value, source in rows:
        print(f"  {equipment:<10} {item:<24} {value:<58} {source}")


def main() -> int:
    from dream_city.power_equipment.datasheet_reader import load_datasheets
    from smart_grid_ai.ai_data_loader import load_brain_config, load_meter_log, load_weather_forecast
    from dream_city.city_engine import load_dataset

    sheets = load_datasheets()
    brain = load_brain_config()
    dataset = load_dataset()
    log = pd.read_csv(DATA_FOR_THE_AI / "meter_log_hourly.csv")
    print(f"Writing LIVE {LIVE_YEAR}'s weather with the LSTM and its demand...")
    live = live_year_demand()
    reactor(dataset, live, sheets)
    modules_per_day(log, sheets, brain)
    waste(log, live, sheets, brain)
    battery(load_meter_log(brain), load_weather_forecast(brain), sheets, brain)
    flywheels(dataset, live, log, sheets)
    trips(dataset, log, sheets, brain)
    rotors(sheets)
    datasheet_table(sheets, brain)
    return 0


if __name__ == "__main__":
    sys.exit(main())
