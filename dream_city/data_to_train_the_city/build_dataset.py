"""Build the Dream City dataset: one row per hour for a 2,000-house Houston suburb,
from 2022-01-01 00:00 to 2024-12-31 23:00 Houston time (26,304 rows).

Train on 2022-2023, test on 2024 (dream_city/settings/dataset.yaml, `split`). Every
number this build FITS from the data uses the train dates only, so nothing
from 2024 leaks into training.

Run from the project folder:

    python dream_city/data_to_train_the_city/build_dataset.py             # build; downloads only what is missing
    python dream_city/data_to_train_the_city/build_dataset.py --refresh   # download every source again first

What it does, in order:
  1. Weather: NASA POWER hourly API, one request per year, in UTC.
  2. Load: ERCOT backcasted load profiles for the COAST weather zone
     (kWh per 15 minutes for one average premise), turned into UTC hours.
  3. Residential mix: how many COAST homes ERCOT puts on each residential profile
     (snapshots from the train dates only).
  4. Scale: houses_kw = 2,000 houses at EIA's level; business_kw = five facilities,
     each an ERCOT business shape sized with EIA CBECS 2018 (dream_city/settings/dataset.yaml).
     The scale constants are fitted on the train hours only.
  5. Fill short gaps (and print how many), then add the calendar columns.
  6. Checks: row count, no missing or repeated hours, sensible ranges, DST days,
     and the sunlight lining up with the sun. Any failure stops the build.
  7. Write dream_city/data_to_train_the_city/clean_dataset/dream_city_hourly_2022_2024.csv and two week plots.

Conventions (also in dream_city/data_to_train_the_city/README.md):
  - Every timestamp is the START of its hour; the values describe that whole hour.
  - kW columns are the average power over the hour, which equals the kWh used in it.

Downloads are cached in dream_city/data_to_train_the_city/raw_downloads/. Git ignores dream_city/data_to_train_the_city/raw_downloads/ and dream_city/data_to_train_the_city/clean_dataset/.
"""

from __future__ import annotations

import argparse
import json
import re
import textwrap
import time
import zipfile
from io import BytesIO
from pathlib import Path
from urllib.parse import urlencode

import numpy as np
import pandas as pd
import requests
import yaml
from pvlib.location import Location

from dream_city.electricity_use import data_center_power
from dream_city.folders import (CITY_SETTINGS, DATASET_CSV, DATASET_FIGURES, DATASET_SETTINGS, FACILITIES_CSV,
                                RAW_DOWNLOADS, ROOT)

# ---------------------------------------------------------------- paths (every path: dream_city/folders.py)

CONFIG_PATH = DATASET_SETTINGS
CITY_CONFIG_PATH = CITY_SETTINGS     # the site: where and which time zone
RAW_DIR = RAW_DOWNLOADS
OUTPUT_CSV = DATASET_CSV
# Companion file, FACILITIES_CSV: each facility's own kW (business_kw is their sum). The Virtual
# City Engine uses it to show every building; the main CSV keeps its 17 columns.
FIGURES_DIR = DATASET_FIGURES

USER_AGENT = "dream-city-dataset-builder/1.0 (python-requests)"

# ---------------------------------------------------------------- sources

NASA_URL = "https://power.larc.nasa.gov/api/temporal/hourly/point"

# NASA parameter -> (our column, the unit NASA must report).
# No unit conversion is needed: Wh/m^2 collected in one hour, divided by 1 h,
# is the average W/m^2 over that hour; mm/hour over one hour is mm in that hour.
NASA_COLUMNS = {
    "T2M": ("temp_c", "C"),
    "RH2M": ("humidity_pct", "%"),
    "PRECTOTCORR": ("precip_mm", "mm/hour"),
    "CLOUD_AMT": ("cloud_pct", "%"),
    "ALLSKY_SFC_SW_DWN": ("solar_w_m2", "Wh/m^2"),
    "WS10M": ("wind_m_s", "m/s"),
}
WEATHER_COLUMNS = [column for column, _unit in NASA_COLUMNS.values()]

# One zip per year from https://www.ercot.com/mktinfo/loadprofile/alp
ERCOT_ZIP_URLS = {
    2021: "https://www.ercot.com/files/docs/2021/11/05/ERCOT_Backcasted_Load_Profiles_2021.zip",
    2022: "https://www.ercot.com/files/docs/2022/04/04/"
          "ERCOT%20Backcasted%20Load%20Profiles%202022%20-%20Updated%20v2.zip",
    2023: "https://www.ercot.com/files/docs/2023/02/06/ERCOT-Backcasted-Load-Profiles-2023.zip",
    2024: "https://www.ercot.com/files/docs/2024/02/06/ERCOT_Backcasted_Load_Profiles_2024.zip",
}
ERCOT_COUNTS_URL = "https://www.ercot.com/files/docs/2021/10/21/Profile_Type_Counts.zip"

# Each workbook row is one profile on one local day: kWh in up to 100 quarter-hours.
# Slots 97-100 are only used on the day daylight saving ends (a 25-hour day).
INTERVALS = [f"int_kWh{k}" for k in range(1, 101)]
ERCOT_HEADER = ("PType_WZ", "Date", *INTERVALS, "ADDTIME")
QUARTER_HOUR = pd.Timedelta(minutes=15)

# ---------------------------------------------------------------- rules

MAX_WEATHER_GAP_HOURS = 6     # longer holes stop the build instead of being invented
MAX_ERCOT_GAP_INTERVALS = 4   # one hour of quarter-hours
HOURS_PER_YEAR = 8760         # CBECS reports kWh per (365-day) year

# The lowest and highest value we accept for Houston, per column.
SENSIBLE_RANGES = {
    "temp_c": (-20, 45),
    "humidity_pct": (0, 100),
    "precip_mm": (0, 150),
    "cloud_pct": (0, 100),
    "solar_w_m2": (0, 1200),
    "wind_m_s": (0, 50),
}
KW_PER_HOUSE_RANGE = (0.1, 10.0)
KWH_PER_HOUSE_YEAR_RANGE = (9_000, 20_000)   # sanity bounds for the configured target
NIGHT_SOLAR_TOLERANCE = 2.0                  # W/m2 allowed when the sun is down all hour

OUTPUT_COLUMNS = [
    "timestamp_utc", "local_time", "date", "hour", "day_of_year", "day_of_week",
    "is_weekend", "season",
    "temp_c", "humidity_pct", "precip_mm", "cloud_pct", "solar_w_m2", "wind_m_s",
    "houses_kw", "business_kw", "town_kw", "data_center_kw", "total_kw",
]


def load_config() -> dict:
    """dream_city/settings/dataset.yaml, plus the site (where, which time zone) from dream_city/settings/city.yaml."""
    config = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    config["site"] = yaml.safe_load(CITY_CONFIG_PATH.read_text(encoding="utf-8"))["site"]
    return config


# ================================================================ downloads

def download(url: str, dest: Path, refresh: bool = False) -> Path:
    """Save `url` to `dest`, unless a copy is already there. Returns `dest`."""
    if dest.exists() and not refresh:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"    downloading {url}")
    partial = dest.with_name(dest.name + ".part")
    with requests.get(url, stream=True, timeout=300, headers={"User-Agent": USER_AGENT}) as response:
        response.raise_for_status()
        with open(partial, "wb") as out:
            for chunk in response.iter_content(chunk_size=1 << 20):
                out.write(chunk)
    partial.replace(dest)   # only a complete download gets the real name
    return dest


# ================================================================ 1. weather

def nasa_url(site: dict, first_day: str, last_day: str) -> str:
    """NASA POWER hourly request for the UTC dates first_day..last_day ("YYYYMMDD", both included)."""
    query = {
        "parameters": ",".join(NASA_COLUMNS),
        "community": "RE",
        "latitude": site["latitude"],
        "longitude": site["longitude"],
        "start": first_day,
        "end": last_day,
        "time-standard": "UTC",
        "format": "JSON",
    }
    return f"{NASA_URL}?{urlencode(query)}"


def parse_nasa(payload: dict) -> pd.DataFrame:
    """NASA POWER JSON -> one row per UTC hour, our column names, NaN where missing.

    NASA keys each value by "YYYYMMDDHH", the START of the hour (POWER FAQ).
    """
    header = payload["header"]
    if header["time_standard"] != "UTC":
        raise ValueError(f"NASA POWER answered in {header['time_standard']}, not UTC")
    for name, (_column, unit) in NASA_COLUMNS.items():
        sent = payload["parameters"][name]["units"]
        if sent != unit:
            raise ValueError(f"NASA POWER sent {name} in {sent!r}; this script expects {unit!r}")

    table = pd.DataFrame(payload["properties"]["parameter"])      # rows "YYYYMMDDHH", one column per parameter
    table.index = pd.to_datetime(table.index, format="%Y%m%d%H", utc=True)
    table = table.rename(columns={name: column for name, (column, _unit) in NASA_COLUMNS.items()})
    table = table.replace(header["fill_value"], np.nan)            # -999 means "no data"
    return table[WEATHER_COLUMNS].astype(float).sort_index()


def load_weather(site: dict, hours: pd.DatetimeIndex, refresh: bool) -> pd.DataFrame:
    """Hourly weather for every hour in `hours` (NaN where NASA has nothing).

    One request per UTC calendar year, asking only for the dates we need. Houston's
    year ends at 06:00 UTC on 1 January, so the last request is a single day.
    """
    frames = []
    for year in sorted(set(hours.year)):
        in_year = hours[hours.year == year]
        first, last = in_year[0].strftime("%Y%m%d"), in_year[-1].strftime("%Y%m%d")
        path = download(nasa_url(site, first, last),
                        RAW_DIR / "nasa_power" / f"nasa_power_hourly_{first}_{last}.json", refresh)
        payload = json.loads(path.read_text(encoding="utf-8"))
        for message in payload.get("messages", []):
            print(f"    NASA POWER says: {message}")
        frames.append(parse_nasa(payload))
    weather = pd.concat(frames)
    if weather.index.has_duplicates:
        raise ValueError("NASA POWER returned the same hour twice")
    return weather.reindex(hours)     # an hour NASA skipped shows up as NaN, to be filled or rejected


# ================================================================ 2. ERCOT load profiles

def extract_zone(zip_path: Path, zone: str) -> pd.DataFrame:
    """Every row for one weather zone from an ERCOT yearly workbook.

    The workbook (inside the zip) has one sheet per month. Each row is one
    profile on one local day: 'PType_WZ' (e.g. RESLOWR_COAST), 'Date',
    'int_kWh1'..'int_kWh100' and 'ADDTIME' (when ERCOT posted that row).
    Reading all twelve sheets takes about a minute, so the caller caches this.
    """
    import openpyxl   # only this function needs it

    kept = []
    with zipfile.ZipFile(zip_path) as archive:
        (member,) = [name for name in archive.namelist() if name.lower().endswith(".xlsx")]
        with archive.open(member) as workbook_file:
            book = openpyxl.load_workbook(workbook_file, read_only=True, data_only=True)
            for sheet in book.worksheets:
                rows = sheet.iter_rows(values_only=True)
                header = next(rows)
                if tuple(header[:len(ERCOT_HEADER)]) != ERCOT_HEADER:
                    raise ValueError(f"{zip_path.name}, sheet {sheet.title}: unexpected columns {header[:3]}...")
                for row in rows:
                    if row[0] is not None and str(row[0]).endswith("_" + zone):
                        kept.append(row[:len(ERCOT_HEADER)])
            book.close()

    frame = pd.DataFrame(kept, columns=["profile", "date", *INTERVALS, "added"])
    frame["profile"] = frame["profile"].str.removesuffix("_" + zone)
    frame["date"] = pd.to_datetime(frame["date"]).dt.strftime("%Y-%m-%d")
    return frame


def load_zone_rows(zone: str, years: list[int], refresh: bool) -> pd.DataFrame:
    """ERCOT rows for one zone and several years, from the per-year cache if present."""
    frames = []
    for year in years:
        if year not in ERCOT_ZIP_URLS:
            raise KeyError(f"No ERCOT download address for {year}: add it to ERCOT_ZIP_URLS")
        zip_path = download(ERCOT_ZIP_URLS[year], RAW_DIR / "ercot" / f"ERCOT_Backcasted_Load_Profiles_{year}.zip",
                            refresh)
        cache = RAW_DIR / "ercot" / f"ercot_{zone}_{year}_extract.csv"
        if refresh or not cache.exists() or cache.stat().st_mtime < zip_path.stat().st_mtime:
            print(f"    reading the {year} workbook (about a minute)...")
            started = time.perf_counter()
            extract_zone(zip_path, zone).to_csv(cache, index=False)
            print(f"    cached {zone} rows in {cache.name} ({time.perf_counter() - started:.0f} s)")
        frames.append(pd.read_csv(cache))
    return pd.concat(frames, ignore_index=True)


def ercot_rows_to_utc(rows: pd.DataFrame, tz: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """ERCOT day rows -> 15-minute kWh, one column per profile, indexed by each
    interval's UTC START. Also returns, per row, how many quarter-hours that day
    really had and how many values ERCOT gave (the checks compare the two).

    How daylight saving is handled:
    ERCOT numbers a day's quarter-hours in the order they really happen, starting
    at local midnight. A normal day has 96. The March day clocks jump from 02:00
    to 03:00 has 92 (that hour never happens), and the November day 01:00-02:00
    happens twice has 100. So we never read ERCOT's clock times: we find local
    midnight in UTC and count forward 15 minutes per interval. Midnight itself is
    never skipped or repeated, because US clocks change at 2 a.m. In UTC nothing
    is missing or doubled: the March day is simply 23 hours long, November's 25.
    """
    day = pd.DatetimeIndex(pd.to_datetime(rows["date"]))
    midnight = day.tz_localize(tz).tz_convert("UTC")
    next_midnight = (day + pd.Timedelta(days=1)).tz_localize(tz).tz_convert("UTC")
    n_used = ((next_midnight - midnight) // QUARTER_HOUR).to_numpy()      # 92, 96 or 100 per row

    kwh = rows[INTERVALS].to_numpy(dtype=float)       # (rows, 100); NaN where the cell is blank
    slot = np.arange(len(INTERVALS))                  # 0..99
    happened = slot < n_used[:, None]                 # True for quarter-hours that exist that day
    if np.isfinite(kwh[~happened]).any():
        late = rows.loc[np.isfinite(np.where(happened, np.nan, kwh)).any(axis=1), ["profile", "date"]]
        raise ValueError(f"ERCOT has values after the end of the day:\n{late.head()}")

    midnight_utc = midnight.tz_convert(None).to_numpy()        # plain datetime64 values, in UTC
    start = midnight_utc[:, None] + slot * np.timedelta64(15, "m")          # UTC start of every slot
    long = pd.DataFrame({
        "profile": np.broadcast_to(rows["profile"].to_numpy()[:, None], kwh.shape)[happened],
        "start_utc": pd.DatetimeIndex(start[happened]).tz_localize("UTC"),
        "kwh": kwh[happened],
    })
    quarter_hours = long.pivot(index="start_utc", columns="profile", values="kwh")  # fails on overlaps
    days = pd.DataFrame({"profile": rows["profile"].to_numpy(), "date": rows["date"].to_numpy(),
                         "quarter_hours": n_used, "values": np.isfinite(kwh).sum(axis=1)})
    return quarter_hours, days


def to_hourly_kw(quarter_hours: pd.DataFrame) -> pd.DataFrame:
    """15-minute kWh -> average kW over each UTC hour.

    The kWh used in an hour is the SUM of its four 15-minute kWh values, and
    kWh used in one hour / 1 h = the average kW over that hour. (Averaging the
    four values instead would give a quarter of the true kW.)
    Central time is a whole number of hours from UTC, so every UTC hour holds
    exactly four quarter-hours.
    """
    counts = quarter_hours.resample("1h").count()
    if not (counts == 4).all().all():
        raise ValueError("Some UTC hour does not hold exactly four quarter-hours")
    return quarter_hours.resample("1h").sum()


def load_ercot_profiles(zone: str, profiles: list[str], hours: pd.DatetimeIndex, tz: str,
                        refresh: bool) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Hourly kW of one average premise for each profile, for every hour in `hours`.
    Also returns the per-day value counts and how many quarter-hours were filled."""
    first_day = hours[0].tz_convert(tz).date()
    last_day = (hours[-1] + pd.Timedelta(hours=1) - QUARTER_HOUR).tz_convert(tz).date()
    rows = load_zone_rows(zone, list(range(first_day.year, last_day.year + 1)), refresh)

    # ERCOT can post a day twice (a re-run); keep its latest posting.
    rows = rows[rows["profile"].isin(profiles)]
    rows = rows.sort_values("added").drop_duplicates(["profile", "date"], keep="last")
    wanted_days = pd.date_range(first_day, last_day, freq="D").strftime("%Y-%m-%d")
    rows = rows[rows["date"].isin(wanted_days)].sort_values(["profile", "date"])

    quarter_hours, days = ercot_rows_to_utc(rows, tz)

    # The full 15-minute grid for the dataset: a missing day or interval shows up as NaN.
    grid = pd.date_range(hours[0], hours[-1] + pd.Timedelta(hours=1) - QUARTER_HOUR, freq="15min")
    quarter_hours = quarter_hours.reindex(index=grid, columns=profiles)
    filled = {}
    for profile in profiles:
        quarter_hours[profile], filled[profile] = fill_short_gaps(
            quarter_hours[profile], MAX_ERCOT_GAP_INTERVALS, what=f"ERCOT {profile}_{zone}")
    return to_hourly_kw(quarter_hours), days, filled


# ================================================================ 3. residential mix

def residential_weights(counts_zip: Path, zone: str, profiles: list[str],
                        first: pd.Timestamp, last: pd.Timestamp) -> tuple[dict, list[str]]:
    """Share of the zone's homes on each residential profile.

    ERCOT's "Profile Type Counts" zip holds a snapshot workbook every month or
    two. Each has a 'Data' sheet: WEATHERZONE, METERDATATYPE, TDSPNAME,
    PROFILETYPE, RECORDS. We add up the zone's records per profile in every
    snapshot dated from `first` to `last`, and average the shares. The caller
    passes the TRAIN dates, so no snapshot from the test year is used.
    """
    import openpyxl   # only this function and extract_zone need it

    shares, dates = [], []
    with zipfile.ZipFile(counts_zip) as archive:
        for name in sorted(archive.namelist()):
            # Names look like "Profile Type Counts 20230105.xlsx", but a few have extras
            # ("20220103 .xlsx", "20180312_corrected.xlsx") or typos ("201605614.xlsx").
            stamp = re.search(r"Counts (\d{8})\D*\.xlsx$", name)
            taken = pd.to_datetime(stamp.group(1), format="%Y%m%d", errors="coerce") if stamp else pd.NaT
            if pd.isna(taken) or not first <= taken <= last:
                continue
            book = openpyxl.load_workbook(BytesIO(archive.read(name)), read_only=True, data_only=True)
            rows = book["Data"].iter_rows(values_only=True)
            header = next(rows)
            if tuple(header[:5]) != ("WEATHERZONE", "METERDATATYPE", "TDSPNAME", "PROFILETYPE", "RECORDS"):
                raise ValueError(f"{name}: unexpected columns {header[:5]}")
            homes = dict.fromkeys(profiles, 0)
            for zone_name, _meter, _utility, profile, records in (row[:5] for row in rows):
                if zone_name == zone and profile in homes:
                    homes[profile] += records
            book.close()
            total = sum(homes.values())
            shares.append({profile: count / total for profile, count in homes.items()})
            dates.append(taken.strftime("%Y-%m-%d"))
    if not shares:
        raise ValueError(f"No Profile Type Counts snapshot is dated {first:%Y-%m-%d} .. {last:%Y-%m-%d}")
    mean = pd.DataFrame(shares).mean()
    return (mean / mean.sum()).to_dict(), dates


# ================================================================ 4. scaling

def scale_houses(profiles_kw: pd.DataFrame, n_houses: int, weights: dict,
                 kwh_per_house_year: float, fit: pd.Series) -> pd.Series:
    """kW of `n_houses` houses.

    SHAPE: the weighted blend of ERCOT's residential profiles.
    LEVEL: one constant k, so a house's average power over the FIT hours equals
    `kwh_per_house_year` / 8,760 h (from EIA, set in dream_city/settings/dataset.yaml).
    `fit` is True for the training hours only: k is a fitted number, like a
    scaler, so the test year must not help choose it. k is then applied to every
    hour, which lets the test year show its own real difference from training.
    ERCOT only uses its profiles for their shape when settling bills, so their
    own level (about 16,000 kWh a year) isn't a measured average.
    """
    blend = sum(weight * profiles_kw[profile] for profile, weight in weights.items())
    k = kwh_per_house_year / HOURS_PER_YEAR / blend[fit].mean()
    return n_houses * k * blend


def scale_facilities(profiles_kw: pd.DataFrame, facilities: list[dict], fit: pd.Series) -> pd.DataFrame:
    """kW of every facility: its ERCOT shape times one constant.

    The constant makes the facility's average power over the FIT (training) hours
    equal floor area x CBECS kWh per ft2 per year / 8,760 h. One constant for all
    years keeps the real differences between years (a hotter summer uses more).
    """
    columns = {}
    for facility in facilities:
        target_kw = facility["area_ft2"] * facility["kwh_per_ft2_year"] / HOURS_PER_YEAR
        shape = profiles_kw[facility["ercot_profile"]]
        columns[facility["id"]] = shape * (target_kw / shape[fit].mean())
    return pd.DataFrame(columns)


# ================================================================ 5. gaps

def missing_runs(missing: pd.Series) -> pd.Series:
    """Length of each run of consecutive missing values, labelled by where it starts."""
    starts = missing & ~missing.shift(1, fill_value=False)    # True where a run of NaNs begins
    run_number = starts.cumsum()                               # the same number all along a run
    lengths = run_number[missing].value_counts().sort_index()
    lengths.index = missing.index[starts]
    return lengths


def count_gaps(values: pd.Series, max_run: int, what: str) -> int:
    """How many values are missing. Raises if a hole is longer than `max_run`
    values or touches either end: we don't invent data we can't honestly interpolate."""
    missing = values.isna()
    if not missing.any():
        return 0
    runs = missing_runs(missing)
    if runs.max() > max_run:
        raise ValueError(f"{what}: {runs.max()} values missing in a row from {runs.idxmax()}; "
                         f"only {max_run} may be filled")
    if missing.iloc[0] or missing.iloc[-1]:
        raise ValueError(f"{what}: values missing at the very start or end; nothing to interpolate from")
    return int(missing.sum())


def fill_short_gaps(values: pd.Series, max_run: int, what: str) -> tuple[pd.Series, int]:
    """Fill holes of up to `max_run` values with a straight line in time."""
    count = count_gaps(values, max_run, what)
    return (values.interpolate(method="time") if count else values), count


def fill_weather_gaps(weather: pd.DataFrame, clear_sky: pd.Series) -> tuple[pd.DataFrame, dict]:
    """Fill short holes in the NASA data. Returns the table and {column: (count, method)}."""
    weather = weather.copy()
    report = {}
    for column in WEATHER_COLUMNS:
        if column != "solar_w_m2":
            weather[column], count = fill_short_gaps(weather[column], MAX_WEATHER_GAP_HOURS, column)
            report[column] = (count, "straight line in time")
            continue
        # Sunlight: a straight line in W/m2 across a hole at dawn would cut the corner
        # of the sunrise. Instead, interpolate the clear-sky index (actual / clear sky)
        # between daylight hours, then multiply back. Holes at night become 0.
        solar = weather[column]
        count = count_gaps(solar, MAX_WEATHER_GAP_HOURS, column)
        if count:
            day = clear_sky > 0
            index = (solar[day] / clear_sky[day]).interpolate(method="time")
            refill = (index * clear_sky[day]).reindex(solar.index, fill_value=0.0)
            weather[column] = solar.fillna(refill)
        report[column] = (count, "clear-sky index, straight line in time")
    return weather, report


# ================================================================ 6. calendar

def season_for(month: int) -> str:
    """Meteorological season for a month number (1 = January ... 12 = December).

    'winter' = Dec, Jan, Feb      'spring' = Mar, Apr, May
    'summer' = Jun, Jul, Aug      'fall'   = Sep, Oct, Nov
    Raises ValueError for anything that is not a month number 1-12.

    Written by Claude on build night; rewriting it is a drill in docs/walkthrough.md.
    Its test is dream_city/tests/test_season_for.py.
    """
    if month not in range(1, 13):
        raise ValueError(f"month must be a whole number from 1 to 12, got {month!r}")
    return ("winter", "spring", "summer", "fall")[month % 12 // 3]


def add_calendar(hours: pd.DatetimeIndex, tz: str) -> pd.DataFrame:
    """The time columns. Everything after timestamp_utc uses LOCAL time,
    because people (and so electricity use) live by the local clock."""
    local = hours.tz_convert(tz)
    calendar = pd.DataFrame(index=hours)
    calendar["timestamp_utc"] = hours
    calendar["local_time"] = local          # keeps its -05:00 / -06:00 offset: the November hour stays unambiguous
    calendar["date"] = local.strftime("%Y-%m-%d")
    calendar["hour"] = local.hour
    calendar["day_of_year"] = local.dayofyear
    calendar["day_of_week"] = local.day_of_week     # 0 = Monday ... 6 = Sunday
    calendar["is_weekend"] = local.day_of_week >= 5
    calendar["season"] = [season_for(month) for month in local.month]
    return calendar


# ================================================================ checks

def clear_sky_hourly(site: dict, hours: pd.DatetimeIndex, shift: pd.Timedelta = pd.Timedelta(0)) -> pd.Series:
    """Clear-sky sunlight (pvlib, Ineichen model) averaged over [t + shift, t + shift + 1 h), W/m2.

    Sampled in the middle of each 5-minute slice of the hour, then averaged.
    """
    location = Location(site["latitude"], site["longitude"], tz="UTC", altitude=site["elevation_m"])
    offsets = pd.to_timedelta(np.arange(2.5, 60, 5), unit="min")       # 12 samples per hour
    starts = hours + shift
    times = starts.repeat(len(offsets)) + np.tile(offsets, len(starts))
    ghi = location.get_clearsky(times, model="ineichen")["ghi"].to_numpy()
    return pd.Series(ghi.reshape(len(hours), len(offsets)).mean(axis=1), index=hours)


def solar_alignment(solar: pd.Series, site: dict) -> dict[int, float]:
    """Correlation of NASA's sunlight with clear-sky sunlight averaged over
    [t + shift, t + shift + 1 h), for shifts of -60 to +60 minutes.
    If NASA's labels really are hour starts, the best shift is 0."""
    return {minutes: float(solar.corr(clear_sky_hourly(site, solar.index, pd.Timedelta(minutes=minutes))))
            for minutes in (-60, -30, 0, 30, 60)}


def run_checks(table: pd.DataFrame, hours: pd.DatetimeIndex, clear_sky: pd.Series, config: dict,
               ercot_days: pd.DataFrame) -> None:
    """Print every check; stop the build if any fails."""
    results = []

    def check(ok, message):
        results.append(bool(ok))
        print(f"    [{'ok' if ok else 'FAIL'}] {message}")

    times, local = table["timestamp_utc"], table["local_time"]
    check(len(table) == len(hours) == 26_304, f"{len(table):,} rows (expected 26,304)")
    check(times.iloc[0] == hours[0] and times.iloc[-1] == hours[-1]
          and local.iloc[0].strftime("%Y-%m-%d %H:%M") == config["period_local"]["start"]
          and local.iloc[-1].strftime("%Y-%m-%d %H:%M") == config["period_local"]["end"],
          f"first and last hour: {local.iloc[0]} .. {local.iloc[-1]} local "
          f"= {times.iloc[0]} .. {times.iloc[-1]} UTC")
    check(times.is_unique, "no hour appears twice")
    check((times.diff().dropna() == pd.Timedelta(hours=1)).all(), "no hour is missing (every step is 1 h)")
    check(not table[OUTPUT_COLUMNS].isna().any().any(), "no blank values")

    for column, (low, high) in SENSIBLE_RANGES.items():
        check(table[column].between(low, high).all(),
              f"{column} within {low}..{high}: min {table[column].min():.2f}, max {table[column].max():.2f}")

    # The scale constants were fitted on the training dates, so the targets must hold there.
    # The test year is printed for comparison but not forced: it may differ, and should.
    train = table["date"].between(*config["split"]["train"])
    test = table["date"].between(*config["split"]["test"])
    n_houses = config["houses"]["count"]
    per_house = table["houses_kw"] / n_houses
    low, high = KW_PER_HOUSE_RANGE
    check(per_house.between(low, high).all(),
          f"kW per house within {low}..{high}: min {per_house.min():.2f}, max {per_house.max():.2f}")
    kwh_train = per_house[train].mean() * HOURS_PER_YEAR
    target_house = config["houses"]["kwh_per_house_year"]
    low, high = KWH_PER_HOUSE_YEAR_RANGE
    check(low <= target_house <= high and abs(kwh_train - target_house) < 1,
          f"one house uses {kwh_train:,.0f} kWh a year in the train years (target {target_house:,}); "
          f"test year: {per_house[test].mean() * HOURS_PER_YEAR:,.0f}")
    target = sum(f["area_ft2"] * f["kwh_per_ft2_year"] for f in config["facilities"]) / HOURS_PER_YEAR
    business_train = table.loc[train, "business_kw"].mean()
    check(abs(business_train - target) < 0.5,
          f"business_kw averages {business_train:,.1f} kW in the train years (target {target:,.1f} from CBECS); "
          f"test year: {table.loc[test, 'business_kw'].mean():,.1f}")
    check(table["business_kw"].gt(0).all(), f"business_kw always positive: min {table['business_kw'].min():,.1f}")
    check((table["town_kw"] - table["houses_kw"] - table["business_kw"]).abs().max() < 0.011,
          "town_kw = houses_kw + business_kw")
    year = pd.DatetimeIndex(hours).tz_convert(config["site"]["timezone"]).year
    it_kw = data_center_power.it_capacity_kw(np.asarray(year))
    pue = table["data_center_kw"].to_numpy() / it_kw
    settings = data_center_power.settings()
    free = 1 + settings["fan_fraction"] + settings["loss_fraction"] + settings["other_fraction"]
    check(table["data_center_kw"].notna().all() and pue.min() >= free - 1e-4 and pue.max() < 2.0,
          f"data_center_kw = formula at IT capacity: PUE {pue.min():.3f}..{pue.max():.3f} "
          f"({free:.2f} = free cooling, no chiller)")
    check((table["total_kw"] - table["town_kw"] - table["data_center_kw"]).abs().max() < 0.011,
          "total_kw = town_kw + data_center_kw")

    dst = ercot_days[ercot_days["quarter_hours"] != 96]
    dst_dates = sorted(dst["date"].unique())
    check(len(dst) and (dst["values"] == dst["quarter_hours"]).all(),
          f"ERCOT gives exactly 92 values on spring-forward days and 100 on fall-back days: {dst_dates}")
    rows_per_day = table.groupby("date").size()     # every local day is complete, first and last included
    short_days = list(rows_per_day[rows_per_day == 23].index)
    long_days = list(rows_per_day[rows_per_day == 25].index)
    check(set(rows_per_day) <= {23, 24, 25} and len(short_days) == len(long_days) == 3
          and len(rows_per_day) == 1096,
          f"{len(rows_per_day):,} local days; 23 hours on {short_days}; 25 hours on {long_days}")

    night = clear_sky == 0
    night_max = table.loc[night.to_numpy(), "solar_w_m2"].max()
    check(night_max <= NIGHT_SOLAR_TOLERANCE,
          f"sunlight is 0 when the sun is down all hour: max {night_max:.2f} W/m2 over {night.sum():,} night hours")
    scores = solar_alignment(table["solar_w_m2"].set_axis(hours), config["site"])
    best = max(scores, key=scores.get)
    check(best == 0, "NASA sunlight best matches the sun with no time shift: "
          + ", ".join(f"{m:+d} min r={r:.4f}" for m, r in scores.items()))

    if not all(results):
        raise SystemExit(f"{results.count(False)} of {len(results)} checks FAILED; the CSV was not written.")
    print(f"    all {len(results)} checks passed")


# ================================================================ plots

# Colours: the project's chart palette (light mode). Series take hues in a fixed order.
SURFACE, INK, INK_2, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"
GRID, AXIS = "#e1e0d9", "#c3c2b7"
SERIES = ["#2a78d6", "#eb6834"]   # slot 1 blue, slot 2 orange

WEATHER_PANELS = [   # one measure per panel, so every panel has one y-axis
    ("temp_c", "Temperature (°C)"),
    ("humidity_pct", "Relative humidity (%)"),
    ("cloud_pct", "Cloud cover (%)"),
    ("solar_w_m2", "Sunlight on the ground (W/m²)"),
    ("precip_mm", "Rain (mm in the hour)"),
    ("wind_m_s", "Wind at 10 m (m/s)"),
]


def extreme_week(table: pd.DataFrame, month: int, column: str, pick: str) -> pd.Timestamp:
    """Local midnight starting the 7 days around the highest ('max') or lowest
    ('min') value of `column` in any `month` of the dataset, kept inside that month."""
    in_month = table[table["local_time"].dt.month == month]
    row = in_month[column].idxmax() if pick == "max" else in_month[column].idxmin()
    day = in_month.loc[row, "local_time"].normalize()
    first = day.replace(day=1)
    last = first + pd.offsets.MonthEnd(0)
    return min(max(day - pd.Timedelta(days=3), first), last - pd.Timedelta(days=6))


def plot_week(table: pd.DataFrame, first_day: pd.Timestamp, title: str, path: Path, tz: str) -> None:
    """Weather and load for 7 local days, as stacked panels sharing the time axis."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mticker
    from zoneinfo import ZoneInfo

    local = table["local_time"]
    week = table[(local >= first_day) & (local < first_day + pd.Timedelta(days=7))]
    middle = week["timestamp_utc"] + pd.Timedelta(minutes=30)   # a value describes its whole hour

    plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 9})
    fig, axes = plt.subplots(len(WEATHER_PANELS) + 1, 1, figsize=(10, 13), sharex=True,
                             gridspec_kw={"height_ratios": [1] * len(WEATHER_PANELS) + [1.6]})
    fig.patch.set_facecolor(SURFACE)

    for ax, (column, label) in zip(axes, WEATHER_PANELS):
        if column == "precip_mm":
            ax.bar(week["timestamp_utc"], week[column], width=pd.Timedelta(minutes=50),
                   align="edge", color=SERIES[0])
        else:
            ax.plot(middle, week[column], color=SERIES[0], linewidth=1.5)
        ax.set_title(label, loc="left", color=INK_2, fontsize=9)

    power = axes[-1]
    for (column, name), colour in zip([("houses_kw", "Houses (2,000)"), ("business_kw", "Facilities (5)")],
                                      SERIES):
        power.plot(middle, week[column], color=colour, linewidth=1.5, label=name)
        power.annotate(name, xy=(middle.iloc[-1], week[column].iloc[-1]), xytext=(6, 0),
                       textcoords="offset points", va="center", color=INK_2, annotation_clip=False)
    power.set_title("Power (kW, average over each hour)", loc="left", color=INK_2, fontsize=9)
    power.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), frameon=False, ncols=2,
                 labelcolor=INK_2, borderaxespad=0.2)       # above the plot, clear of the lines
    power.yaxis.set_major_formatter(mticker.StrMethodFormatter("{x:,.0f}"))

    for ax in axes:
        ax.set_facecolor(SURFACE)
        ax.grid(axis="y", color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(AXIS)
        ax.tick_params(colors=MUTED, labelcolor=INK_2, length=3)
    for ax, (column, _label) in zip(axes, WEATHER_PANELS + [("power", "")]):
        if column.endswith("_pct"):
            ax.set_ylim(0, 100)
        elif column == "precip_mm":      # at least 0-1 mm, so a trace of drizzle doesn't look like a storm
            ax.set_ylim(0, max(1.0, 1.1 * week[column].max()))
        elif column != "temp_c":         # amounts start at zero; temperature has no natural zero
            ax.set_ylim(bottom=0)

    zone = ZoneInfo(tz)
    power.xaxis.set_major_locator(mdates.DayLocator(tz=zone))
    power.xaxis.set_major_formatter(mdates.DateFormatter("%a %d %b", tz=zone))
    power.set_xlim(week["timestamp_utc"].iloc[0], week["timestamp_utc"].iloc[-1] + pd.Timedelta(hours=1))
    fig.suptitle(title, x=0.06, ha="left", color=INK, fontsize=12)
    fig.text(0.06, 0.955, f"Local time ({tz}). Weather: NASA POWER. Load: ERCOT COAST profiles, scaled.",
             color=MUTED, fontsize=8)
    fig.tight_layout(rect=(0.02, 0, 0.9, 0.95))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130, facecolor=SURFACE)
    plt.close(fig)


# ================================================================ main

def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build the Dream City hourly dataset.")
    parser.add_argument("--refresh", action="store_true", help="download every source again")
    args = parser.parse_args(argv)

    config = load_config()
    site = config["site"]
    tz, zone = site["timezone"], config["ercot_weather_zone"]
    # The period is given in Houston time; every row is stored by its UTC start.
    # Midnight on 1 January and 23:00 on 31 December are never DST-ambiguous.
    first_hour = pd.Timestamp(config["period_local"]["start"], tz=tz).tz_convert("UTC")
    last_hour = pd.Timestamp(config["period_local"]["end"], tz=tz).tz_convert("UTC")
    hours = pd.date_range(first_hour, last_hour, freq="h")
    print(f"Dream City: {len(hours):,} hours, {config['period_local']['start']} .. "
          f"{config['period_local']['end']} {tz} = {hours[0]} .. {hours[-1]} UTC")

    # Training hours: the only hours any fitted number may look at.
    local_dates = hours.tz_convert(tz).strftime("%Y-%m-%d")
    train_first, train_last = config["split"]["train"]
    fit = pd.Series((local_dates >= train_first) & (local_dates <= train_last), index=hours)
    print(f"    train {train_first} .. {train_last}: {fit.sum():,} hours; "
          f"test {' .. '.join(config['split']['test'])}: {(~fit).sum():,} hours")

    print("1/7 Weather (NASA POWER)")
    weather = load_weather(site, hours, args.refresh)

    print("2/7 Load profiles (ERCOT backcasted, zone " + zone + ")")
    residential = config["houses"]["profiles"]
    business = sorted({f["ercot_profile"] for f in config["facilities"]})
    profiles_kw, ercot_days, ercot_filled = load_ercot_profiles(zone, residential + business, hours, tz,
                                                                args.refresh)

    print("3/7 Residential mix (ERCOT Profile Type Counts)")
    counts_zip = download(ERCOT_COUNTS_URL, RAW_DIR / "ercot" / "Profile_Type_Counts.zip", args.refresh)
    weights, snapshots = residential_weights(counts_zip, zone, residential,
                                             pd.Timestamp(train_first), pd.Timestamp(train_last))
    print("    " + ", ".join(f"{p} {w:.1%}" for p, w in weights.items())
          + f"  (mean of {len(snapshots)} train-period snapshots, {snapshots[0]} .. {snapshots[-1]})")

    print("4/7 Scaling to Dream City (constants fitted on the train hours only)")
    houses_kw = scale_houses(profiles_kw, config["houses"]["count"], weights,
                             config["houses"]["kwh_per_house_year"], fit)
    facilities_kw = scale_facilities(profiles_kw, config["facilities"], fit)
    summary = pd.DataFrame({"train_avg_kw": facilities_kw[fit].mean(), "test_avg_kw": facilities_kw[~fit].mean(),
                            "peak_kw": facilities_kw.max()})
    print(f"    houses: train average {houses_kw[fit].mean():,.0f} kW, test average {houses_kw[~fit].mean():,.0f} kW, "
          f"peak {houses_kw.max():,.0f} kW")
    print(textwrap.indent(summary.round(1).to_string(), "    "))

    print("5/7 Gaps")
    clear_sky = clear_sky_hourly(site, hours)
    weather, weather_filled = fill_weather_gaps(weather, clear_sky)
    print(f"    {'source':<22}{'filled':>7}  method")
    for column, (count, method) in weather_filled.items():
        print(f"    {'NASA ' + column:<22}{count:>7}  {method if count else '-'}")
    for profile, count in ercot_filled.items():
        print(f"    {'ERCOT ' + profile:<22}{count:>7}  {'straight line in time (15-min kWh)' if count else '-'}")

    table = add_calendar(hours, tz)
    table[WEATHER_COLUMNS] = weather.round(2)
    table["houses_kw"] = houses_kw.round(2)
    table["business_kw"] = facilities_kw.sum(axis=1).round(2)
    table["town_kw"] = (table["houses_kw"] + table["business_kw"]).round(2)
    # The data center is CALCULATED from the (rounded) temperature and the year's IT
    # capacity (dream_city/electricity_use/data_center_power.py), not measured.
    it_kw = data_center_power.it_capacity_kw(np.asarray(hours.tz_convert(tz).year))
    table["data_center_kw"] = np.round(data_center_power.power_kw(table["temp_c"].to_numpy(), it_kw)["total_kw"], 2)
    table["total_kw"] = (table["town_kw"] + table["data_center_kw"]).round(2)
    table = table[OUTPUT_COLUMNS].reset_index(drop=True)

    print("6/7 Checks")
    run_checks(table, hours, clear_sky, config, ercot_days)

    print("7/7 Writing")
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUTPUT_CSV, index=False)
    print(f"    {OUTPUT_CSV.relative_to(ROOT)}  ({OUTPUT_CSV.stat().st_size / 1e6:.1f} MB)")
    facilities = facilities_kw.round(2).add_suffix("_kw")
    facilities.insert(0, "timestamp_utc", hours)
    facilities.to_csv(FACILITIES_CSV, index=False)
    print(f"    {FACILITIES_CSV.relative_to(ROOT)}  (each facility's kW; they sum to business_kw)")
    for month, pick, name in [(7, "max", "july"), (1, "min", "january")]:
        first_day = extreme_week(table, month, "temp_c", pick)
        last_day = first_day + pd.Timedelta(days=6)
        label = "hottest" if pick == "max" else "coldest"
        title = f"Dream City, {first_day:%d}-{last_day:%d %B %Y}: the week around the {label} {name.title()} hour"
        path = FIGURES_DIR / f"dream_city_week_{name}.png"
        plot_week(table, first_day, title, path, tz)
        print(f"    {path.relative_to(ROOT)}  ({first_day:%Y-%m-%d} .. {last_day:%Y-%m-%d})")


if __name__ == "__main__":
    main()
