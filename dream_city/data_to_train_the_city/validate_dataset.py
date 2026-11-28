"""Validate the Dream City dataset against real-world benchmarks.

Run from the project folder, after dream_city/data_to_train_the_city/build_dataset.py:

    python dream_city/data_to_train_the_city/validate_dataset.py

Six checks, each printing our value, the benchmark, pass/fail and why:
  1. kWh per house per year vs EIA's Texas average (and how much of the gap
     Houston's extra air conditioning explains, using NOAA degree days).
  2. Summer / winter demand ratio vs ERCOT's real Coast weather-zone load.
  3. Daily shape: peak hours, and hourly correlation of town_kw with real Coast load
     (town_kw = houses + businesses: the data center is calculated, not in ERCOT's profiles).
  4. Facilities: kWh per ft2 vs CBECS 2018, and weekday vs weekend use.
  5. Weather: yearly mean temperature and rainfall vs NWS Houston (IAH airport).
  6. Sunlight: kWh per m2 per year vs NREL's NSRDB for Houston.

Benchmark downloads are cached in dream_city/data_to_train_the_city/raw_downloads/benchmarks/ (git-ignored).
Two figures go to dream_city/data_to_train_the_city/figures/.
"""

from __future__ import annotations

import io
import json
import zipfile

import numpy as np
import pandas as pd
import requests
import yaml

from dream_city.data_to_train_the_city.build_dataset import load_config
from dream_city.folders import DATASET_CSV, DATASET_FIGURES, RAW_DOWNLOADS, ROOT

DATA_CSV = DATASET_CSV                       # every path: dream_city/folders.py
BENCH_DIR = RAW_DOWNLOADS / "benchmarks"
FIGURES_DIR = DATASET_FIGURES

CONFIG = load_config()          # dream_city/settings/dataset.yaml + the site from dream_city/settings/city.yaml
TZ = CONFIG["site"]["timezone"]
YEARS = [2022, 2023, 2024]
USER_AGENT = "dream-city-dataset-builder/1.0 (python-requests)"

# ---------------------------------------------------------------- benchmark sources

# ERCOT "Hourly Load Data Archives": real metered load per weather zone, MW, hour ending.
# https://www.ercot.com/gridinfo/load/load_hist
ERCOT_LOAD_URLS = {
    2022: "https://www.ercot.com/files/docs/2022/02/08/Native_Load_2022.zip",
    2023: "https://www.ercot.com/files/docs/2023/02/09/Native_Load_2023.zip",
    2024: "https://www.ercot.com/files/docs/2024/02/06/Native_Load_2024.zip",
}
# EIA Electric Sales, Revenue and Average Price, table 5A (2023): Texas residential.
EIA_TX_KWH_PER_MONTH = 1146
EIA_TABLE_5A = "https://www.eia.gov/electricity/sales_revenue_price/pdf/table_5A.pdf"
# NOAA Regional Climate Centers ACIS: the database behind NWS NOWData.
ACIS_URL = "https://data.rcc-acis.org/StnData"
# NREL NSRDB through the EU JRC PVGIS service (NREL's own servers are not reachable from here).
PVGIS_URL = ("https://re.jrc.ec.europa.eu/api/v5_2/MRcalc?lat={lat}&lon={lon}"
             "&raddatabase=PVGIS-NSRDB&horirrad=1&startyear=2005&endyear=2015&outputformat=json")


def fetch(url: str, name: str, post: dict | None = None) -> bytes:
    """Download once into dream_city/data_to_train_the_city/raw_downloads/benchmarks/, then reuse the copy."""
    path = BENCH_DIR / name
    if not path.exists():
        BENCH_DIR.mkdir(parents=True, exist_ok=True)
        headers = {"User-Agent": USER_AGENT}
        response = (requests.post(url, json=post, headers=headers, timeout=120) if post
                    else requests.get(url, headers=headers, timeout=120))
        response.raise_for_status()
        path.write_bytes(response.content)
    return path.read_bytes()


def ercot_coast_load() -> pd.Series:
    """Real ERCOT Coast zone load (MW), indexed by the UTC START of each hour.

    The workbook has one row per hour in local time, labelled by the hour's END
    ("01/01/2022 01:00" is 00:00-01:00), with the repeated November hour marked
    "DST". Rows run in real time order, so - as with the profiles - we skip the
    clock labels: row i starts i hours after local midnight on 1 January.
    """
    parts = []
    for year, url in ERCOT_LOAD_URLS.items():
        archive = zipfile.ZipFile(io.BytesIO(fetch(url, f"Native_Load_{year}.zip")))
        sheet = pd.read_excel(archive.open(archive.namelist()[0]))
        start = pd.Timestamp(f"{year}-01-01", tz=TZ).tz_convert("UTC")
        expected = int((pd.Timestamp(f"{year + 1}-01-01", tz=TZ) - pd.Timestamp(f"{year}-01-01", tz=TZ))
                       / pd.Timedelta(hours=1))
        if len(sheet) != expected:
            raise ValueError(f"ERCOT load {year}: {len(sheet)} rows, expected {expected}")
        parts.append(pd.Series(sheet["COAST"].to_numpy(float),
                               index=pd.date_range(start, periods=len(sheet), freq="h")))
    return pd.concat(parts)


def acis_yearly(station: str) -> pd.DataFrame:
    """Yearly mean temperature (F), rain (in), cooling and heating degree days (base 65 F)."""
    query = {"sid": station, "sdate": "2022-01-01", "edate": "2024-12-31",
             "elems": [{"name": n, "interval": "yly", "duration": "yly", "reduce": r}
                       for n, r in [("avgt", "mean"), ("pcpn", "sum"), ("cdd", "sum"), ("hdd", "sum")]]}
    rows = json.loads(fetch(ACIS_URL, f"acis_{station}_2022_2024.json", post=query))["data"]
    table = pd.DataFrame([[float(v) for v in row[1:]] for row in rows],
                         index=[int(row[0]) for row in rows], columns=["temp_f", "rain_in", "cdd", "hdd"])
    return table


def nsrdb_houston_kwh_m2() -> pd.Series:
    site = CONFIG["site"]
    data = json.loads(fetch(PVGIS_URL.format(lat=site["latitude"], lon=site["longitude"]),
                            "pvgis_nsrdb_houston.json"))
    monthly = pd.DataFrame(data["outputs"]["monthly"])
    return monthly.groupby("year")["H(h)_m"].sum()      # kWh/m2 on flat ground, per year


# ---------------------------------------------------------------- helpers

def load_dataset() -> pd.DataFrame:
    table = pd.read_csv(DATA_CSV)
    table.index = pd.DatetimeIndex(pd.to_datetime(table["timestamp_utc"], utc=True))
    table["local"] = table.index.tz_convert(TZ)
    table["year"] = table["local"].dt.year
    return table


def full_local_years(table: pd.DataFrame) -> pd.DataFrame:
    """Only whole Houston-time years 2022-2024 (since Phase 0 that is every row)."""
    return table[table["year"].isin(YEARS)]


def train_only(table: pd.DataFrame) -> pd.DataFrame:
    """The training dates from dream_city/settings/dataset.yaml. Anything this script FITS
    (the degree-day model behind the houses' level) may only look at these."""
    return table[table["date"].between(*CONFIG["split"]["train"])]


TRAIN_YEARS = sorted(set(int(day[:4]) for day in CONFIG["split"]["train"]))   # [2022, 2023]


RESULTS = []


def report(number, name, ours, benchmark, source, passed, why):
    RESULTS.append(dict(check=number, name=name, ours=ours, benchmark=benchmark,
                        source=source, result="PASS" if passed else ("INFO" if passed is None else "FAIL"),
                        why=why))
    print(f"\n[{RESULTS[-1]['result']}] {number}. {name}\n    ours:      {ours}\n    benchmark: {benchmark}"
          f"\n    source:    {source}\n    why:       {why}")


# ---------------------------------------------------------------- checks

def check_1_houses(table: pd.DataFrame) -> None:
    n = CONFIG["houses"]["count"]
    yearly = full_local_years(table).groupby("year")["houses_kw"].sum() / n   # kWh = sum of hourly kW x 1 h
    ours = yearly[TRAIN_YEARS].mean()        # the level was fitted on these years
    eia = EIA_TX_KWH_PER_MONTH * 12

    # How much of the gap is air conditioning? Fit one house's daily kWh against
    # cooling and heating degree days (from our own temperatures), then re-run that
    # house with Dallas-Fort Worth's degree days: DFW is the biggest Texas metro.
    # This fit sets a number in the config, so it uses the TRAIN years only.
    train = train_only(table)
    days = train.groupby(train["local"].dt.date).agg(kwh=("houses_kw", "sum"), temp=("temp_c", "mean"))
    days["kwh"] /= n
    temp_f = days["temp"] * 9 / 5 + 32
    X = np.column_stack([np.ones(len(days)), np.clip(temp_f - 65, 0, None), np.clip(65 - temp_f, 0, None)])
    base, per_cdd, per_hdd = np.linalg.lstsq(X, days["kwh"].to_numpy(), rcond=None)[0]
    iah, dfw = acis_yearly("IAH").loc[TRAIN_YEARS].mean(), acis_yearly("DFW").loc[TRAIN_YEARS].mean()
    in_dallas = 365.25 * base + per_cdd * dfw["cdd"] + per_hdd * dfw["hdd"]
    in_houston = 365.25 * base + per_cdd * iah["cdd"] + per_hdd * iah["hdd"]
    ac_share = per_cdd * iah["cdd"] / in_houston

    # The houses' yearly level is SET from EIA x a weather factor (dream_city/settings/dataset.yaml),
    # so matching it proves only the arithmetic. The real test: recompute the weather
    # factor from the data now, and confirm the configured target still agrees.
    weather_factor = in_houston / in_dallas       # a ratio, so the houses' scale cancels out
    expected = eia * weather_factor
    configured = CONFIG["houses"]["kwh_per_house_year"]
    gap = ours / eia - 1
    report(1, "Electricity per house per year",
           f"{ours:,.0f} kWh/yr in the train years (2022 {yearly[2022]:,.0f}, 2023 {yearly[2023]:,.0f}); "
           f"test year 2024 {yearly[2024]:,.0f}",
           f"{eia:,} kWh/yr Texas average home ({EIA_TX_KWH_PER_MONTH:,} kWh/month, 2023) x Houston weather "
           f"factor {weather_factor:.4f} = {expected:,.0f}",
           f"EIA table 5A {EIA_TABLE_5A}; degree days NOAA ACIS (IAH, DFW)",
           # 0.1 %: the config value is this same calculation, rounded to a whole kWh, so any
           # bigger difference means the config is stale (1 % was too loose to catch the 2024 leak).
           abs(ours / expected - 1) < 0.001 and abs(configured / expected - 1) < 0.001,
           f"Level set from EIA by design (target {configured:,} in config), so the match itself is by "
           f"construction. {gap:+.1%} vs the plain Texas average. Houston (IAH) averaged {iah['cdd']:,.0f} "
           f"cooling degree days a year vs {dfw['cdd']:,.0f} at DFW, and {iah['hdd']:,.0f} vs "
           f"{dfw['hdd']:,.0f} heating degree days. Our house's fit: {base:.1f} kWh/day base + "
           f"{per_cdd:.2f} kWh per CDD + {per_hdd:.2f} kWh per HDD, so cooling is {ac_share:.0%} of its use. "
           f"In Dallas's weather it would use {in_dallas:,.0f} kWh instead of {in_houston:,.0f}: Houston's "
           f"hotter summers are mostly offset by its milder winters.")


def check_2_seasons(table: pd.DataFrame, coast: pd.Series) -> None:
    years = full_local_years(table)
    season = years["season"]
    ours = years.loc[season == "summer", "houses_kw"].mean() / years.loc[season == "winter", "houses_kw"].mean()
    local = coast.index.tz_convert(TZ)
    summer, winter = local.month.isin([6, 7, 8]), local.month.isin([12, 1, 2])
    real = coast[summer].mean() / coast[winter].mean()
    report(2, "Summer / winter average demand",
           f"houses {ours:.2f}x  (town_kw {years.loc[season == 'summer', 'town_kw'].mean() / years.loc[season == 'winter', 'town_kw'].mean():.2f}x)",
           f"ERCOT Coast zone {real:.2f}x",
           "ERCOT Hourly Load Data Archives https://www.ercot.com/gridinfo/load/load_hist",
           ours >= real and ours < 3,
           "Both peak in summer. Homes should swing MORE than the zone, because the Coast zone "
           "also holds big refineries and chemical plants that run flat all year.")


def check_3_daily_shape(table: pd.DataFrame, coast: pd.Series) -> dict:
    hour = table["local"].dt.hour
    weekday = table["local"].dt.day_of_week < 5
    houses_peak = int(table.groupby(hour)["houses_kw"].mean().idxmax())
    business_peak = int(table[weekday].groupby(hour[weekday])["business_kw"].mean().idxmax())
    shape_ok = 16 <= houses_peak <= 21 and 9 <= business_peak <= 17
    report("3a", "Peak hours (local)",
           f"houses peak at {houses_peak}:00-{houses_peak + 1}:00; facilities (weekdays) at "
           f"{business_peak}:00-{business_peak + 1}:00",
           "homes peak late afternoon/evening (16-21 h); businesses in working hours (9-17 h)",
           "ERCOT and utility load-shape studies; common knowledge of the duck curve",
           shape_ok,
           "Homes peak when people are back and the house has soaked up the day's heat; "
           "businesses peak while open.")

    joined = pd.DataFrame({"ours": table["town_kw"], "coast": coast}).dropna()
    r_hourly = joined["ours"].corr(joined["coast"])
    day = joined.index.tz_convert(TZ).date
    within_day = joined - joined.groupby(day).transform("mean")    # remove each day's level: shape only
    r_shape = within_day["ours"].corr(within_day["coast"])
    daily = joined.groupby(day).mean()
    r_daily = daily["ours"].corr(daily["coast"])
    report("3b", "Hourly correlation of town_kw with real Coast zone load",
           f"r = {r_hourly:.3f} hourly ({len(joined):,} hours); daily means r = {r_daily:.3f}; "
           f"hour-of-day shape only r = {r_shape:.3f}",
           "no pass mark: reported, not graded (see why)",
           "ERCOT Hourly Load Data Archives https://www.ercot.com/gridinfo/load/load_hist",
           None,
           "Our load is ERCOT's own Coast profiles driven by the same weather, so a high r is partly "
           "built in; it shows the build kept the timing right (UTC, daylight saving), not that the "
           "town was independently confirmed. The zone also has flat industry, so r stays below 1.")
    return {"r_hourly": r_hourly, "r_daily": r_daily, "r_shape": r_shape}


def check_4_facilities(table: pd.DataFrame) -> None:
    # Rebuild each facility's kW from config: the CSV only stores their sum.
    from build_dataset import load_ercot_profiles, scale_facilities   # same folder
    hours = table.index
    profiles = sorted({f["ercot_profile"] for f in CONFIG["facilities"]})
    profiles_kw, _, _ = load_ercot_profiles(CONFIG["ercot_weather_zone"], profiles, hours, TZ, False)
    fit = pd.Series(table["date"].between(*CONFIG["split"]["train"]).to_numpy(), index=hours)
    facilities = scale_facilities(profiles_kw, CONFIG["facilities"], fit)   # same fit as the build
    local = hours.tz_convert(TZ)
    weekday = local.day_of_week < 5
    lines, ok = [], True
    for f in CONFIG["facilities"]:
        kw = facilities[f["id"]]
        per_ft2 = kw[fit].mean() * 8760 / f["area_ft2"]          # train years, where the size was fitted
        ratio = kw[weekday].mean() / kw[~weekday].mean()
        lines.append(f"{f['id']} {per_ft2:.1f} kWh/ft2 (CBECS {f['kwh_per_ft2_year']}), weekday/weekend {ratio:.2f}")
        ok &= abs(per_ft2 / f["kwh_per_ft2_year"] - 1) < 0.01
    ratios = {f["id"]: facilities[f["id"]][weekday].mean() / facilities[f["id"]][~weekday].mean()
              for f in CONFIG["facilities"]}
    ok &= ratios["school"] > ratios["hospital"] and ratios["town_hall"] > ratios["hospital"]
    report(4, "Facilities: size and weekday/weekend",
           "; ".join(lines),
           "CBECS 2018 table C22 mean kWh/ft2/yr; a school or office should drop more at weekends than a 24/7 hospital",
           "EIA CBECS 2018 table C22 https://www.eia.gov/consumption/commercial/data/2018/ce/pdf/c22.pdf",
           ok,
           "kWh/ft2 matches by construction (we scaled to it), so that part only proves the arithmetic. "
           "The real test is the weekday/weekend ratio, which comes from ERCOT's shapes.")


def check_5_weather(table: pd.DataFrame) -> pd.DataFrame:
    years = full_local_years(table)
    ours = years.groupby("year").agg(temp_c=("temp_c", "mean"), rain_mm=("precip_mm", "sum"))
    iah = acis_yearly("IAH")
    iah["temp_c"] = (iah["temp_f"] - 32) * 5 / 9
    iah["rain_mm"] = iah["rain_in"] * 25.4
    lines, ok = [], True
    for year in YEARS:
        dt = ours.loc[year, "temp_c"] - iah.loc[year, "temp_c"]
        dr = ours.loc[year, "rain_mm"] / iah.loc[year, "rain_mm"] - 1
        ok &= abs(dt) <= 1.0 and abs(dr) <= 0.25
        lines.append(f"{year}: {ours.loc[year, 'temp_c']:.1f} vs {iah.loc[year, 'temp_c']:.1f} C ({dt:+.1f}); "
                     f"{ours.loc[year, 'rain_mm']:,.0f} vs {iah.loc[year, 'rain_mm']:,.0f} mm ({dr:+.0%})")
    report(5, "Weather: yearly mean temperature and rainfall",
           " | ".join(lines), "NWS Houston Bush Intercontinental (IAH) station; pass if within 1 C and 25 % rain",
           "NOAA ACIS / NWS NOWData station IAH https://data.rcc-acis.org (same numbers as the NWS climate reports)",
           ok,
           "A 50 km grid cell is not a rain gauge: storms are smeared over the cell, so yearly rain may differ "
           "more than temperature does. Also the cell centre is NW of the airport.")
    return ours.join(iah[["temp_c", "rain_mm"]].add_suffix("_iah"))


def check_6_sunlight(table: pd.DataFrame) -> None:
    years = full_local_years(table)
    ours = years.groupby("year")["solar_w_m2"].sum() / 1000         # W/m2 x 1 h = Wh/m2 -> kWh/m2
    nsrdb = nsrdb_houston_kwh_m2()
    gap = ours.mean() / nsrdb.mean() - 1
    report(6, "Sunlight on flat ground per year",
           f"{ours.mean():,.0f} kWh/m2/yr (2022 {ours[2022]:,.0f}, 2023 {ours[2023]:,.0f}, 2024 {ours[2024]:,.0f})",
           f"{nsrdb.mean():,.0f} kWh/m2/yr, NREL NSRDB 2005-2015 average (years range {nsrdb.min():,.0f}-{nsrdb.max():,.0f})",
           "NREL NSRDB via EU JRC PVGIS (database PVGIS-NSRDB) https://re.jrc.ec.europa.eu/pvg_tools/",
           abs(gap) <= 0.10,
           f"{gap:+.1%}. Different satellites (CERES 1 deg vs NSRDB 4 km) and different years, so within 10 % is a fair test.")


# ---------------------------------------------------------------- figures

def make_figures(table: pd.DataFrame, coast: pd.Series, r: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    SURFACE, INK, INK_2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
    BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
    plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 9})

    def style(ax):
        ax.set_facecolor(SURFACE)
        ax.grid(axis="y", color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(AXIS)
        ax.tick_params(colors=MUTED, labelcolor=INK_2, length=3)

    # 1. Average day, each line divided by its own mean, summer vs winter.
    joined = pd.DataFrame({"houses": table["houses_kw"], "facilities": table["business_kw"],
                           "coast": coast}).dropna()
    local = joined.index.tz_convert(TZ)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    fig.patch.set_facecolor(SURFACE)
    for ax, (label, months) in zip(axes, [("Summer (Jun-Aug)", [6, 7, 8]), ("Winter (Dec-Feb)", [12, 1, 2])]):
        part = joined[local.month.isin(months)]
        by_hour = part.groupby(local[local.month.isin(months)].hour).mean()
        for column, name, colour in [("houses", "Dream City houses", BLUE),
                                     ("facilities", "Dream City facilities", ORANGE),
                                     ("coast", "ERCOT Coast zone (real)", AQUA)]:
            ax.plot(by_hour.index + 0.5, by_hour[column] / joined[column].mean(), color=colour,
                    linewidth=1.5, label=name)
        ax.set_title(label, loc="left", color=INK_2, fontsize=9)
        ax.set_xticks(range(0, 25, 3))
        ax.set_xlabel("Local hour", color=INK_2)
        style(ax)
    axes[0].set_ylabel("Demand / its 3-year average", color=INK_2)
    axes[1].legend(frameon=False, labelcolor=INK_2, loc="upper left")
    fig.suptitle("Average day: Dream City vs the real ERCOT Coast zone, 2022-2024", x=0.06, ha="left", color=INK)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "validation_daily_shape.png", dpi=130, facecolor=SURFACE)
    plt.close(fig)

    # 2. Daily means over three years, each divided by its own mean.
    daily = pd.DataFrame({"total": table["town_kw"], "coast": coast}).dropna()
    daily = daily.groupby(daily.index.tz_convert(TZ).date).mean()
    daily.index = pd.to_datetime(daily.index)
    fig, ax = plt.subplots(figsize=(10, 3.6))
    fig.patch.set_facecolor(SURFACE)
    ax.plot(daily.index, daily["coast"] / daily["coast"].mean(), color=AQUA, linewidth=1.2,
            label="ERCOT Coast zone (real)")
    ax.plot(daily.index, daily["total"] / daily["total"].mean(), color=BLUE, linewidth=1.2,
            label="Dream City town_kw")
    ax.set_ylabel("Daily mean / 3-year mean", color=INK_2)
    ax.legend(frameon=False, labelcolor=INK_2, loc="upper left", ncols=2)
    style(ax)
    fig.suptitle(f"Daily demand, 2022-2024 (hourly r = {r['r_hourly']:.2f}, daily r = {r['r_daily']:.2f})",
                 x=0.06, ha="left", color=INK)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "validation_daily_means.png", dpi=130, facecolor=SURFACE)
    plt.close(fig)


def main() -> None:
    table = load_dataset()
    coast = ercot_coast_load()
    check_1_houses(table)
    check_2_seasons(table, coast)
    r = check_3_daily_shape(table, coast)
    check_4_facilities(table)
    check_5_weather(table)
    check_6_sunlight(table)
    make_figures(table, coast, r)
    graded = [x for x in RESULTS if x["result"] != "INFO"]
    print(f"\n{sum(x['result'] == 'PASS' for x in graded)} of {len(graded)} graded checks pass; "
          f"{len(RESULTS) - len(graded)} reported without a pass mark. Figures in {FIGURES_DIR.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
