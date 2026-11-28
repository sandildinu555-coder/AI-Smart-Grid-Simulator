"""The weather generator: new, realistic years of Houston weather (step 5).

Replay mode can only show 2022-2024 as they happened. Generate mode needs
weather that never happened but COULD have: a new year with Houston's
climate. Two generators make it, both fitted ONLY on 2022-2023 (the training
years; nothing from 2024 is used, not even for a scaler):

1. AnalogDaysGenerator (the baseline, this file). A new year stitched from
   real days: for each new day, pick a real training day from the same time
   of year whose evening before looks like the evening we just generated, and
   copy its 24 hours. Every value is real, so it is realistic by construction;
   it can never invent a day that didn't happen.

2. LSTMWeatherGenerator (weather_lstm.py). A recurrent network reads the
   weather hour by hour and predicts a probability distribution for the NEXT
   hour; we sample from it and feed the sample back in. It can invent new
   days, so its years must be judged (weather_quality_checks.py,
   dream_city/weather/train_weather_lstm.py).

Physics limits apply to every generated hour, whichever generator made it
(enforce_physics): humidity and cloud 0-100 %, rain and wind >= 0, sunlight 0
at night and never above the pvlib clear-sky sunlight for that hour.

GeneratedWeather wraps either generator for the engine: .at(moment) and
.history(hour, n), one generated Houston calendar year at a time.

Engine side: never imports Pygame.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

from dream_city.city_engine import (
    HISTORY,
    HOUR,
    WEATHER_COLUMNS,
    ReplayWeather,
    clear_sky_hourly,
    clear_sky_index,
)
from dream_city.folders import WEATHER_LSTM

TZ = "America/Chicago"
# Analog days are Houston STANDARD-time days (UTC-6) all year: weather follows
# the sun, not daylight saving, and every such day has exactly 24 hours.
STANDARD_OFFSET = pd.Timedelta(hours=-6)
COLUMNS = WEATHER_COLUMNS            # temp_c, humidity_pct, precip_mm, cloud_pct, solar_w_m2, wind_m_s
TRAIN_LAST_DATE = "2023-12-31"       # the last training day (dream_city/settings/dataset.yaml split.train)
LEAD_HOURS = HISTORY                 # each generated year starts a week early: the demand model looks back 168 h
BRIGHT_W_M2 = 20.0                   # clear sky below this: dawn, dusk or night (same rule as clear_sky_index)
WET_MM = 0.01                        # the dataset's rain resolution: a wet hour has at least this much


# ======================================================================
# Shared pieces
# ======================================================================

def logit(p):
    return np.log(p) - np.log1p(-p)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def local_dates(index: pd.DatetimeIndex) -> np.ndarray:
    """Each hour's Houston calendar date as 'YYYY-MM-DD' (the dataset's `date` column)."""
    return np.asarray(index.tz_convert(TZ).strftime("%Y-%m-%d"))


def weather_table(dataset: pd.DataFrame, site, clear_w_m2=None) -> pd.DataFrame:
    """The dataset's six weather columns plus, for every hour, the clear-sky
    sunlight (pvlib Ineichen, W/m2) and the clear-sky index k = measured / clear.

    clear_w_m2: pass the engine's already computed clear sky to skip pvlib.
    """
    table = dataset.loc[:, list(COLUMNS)].astype(float)
    clear = clear_sky_hourly(site, table.index) if clear_w_m2 is None else np.asarray(clear_w_m2, dtype=float)
    table = table.assign(clear_w_m2=clear)
    table["k"] = clear_sky_index(table["solar_w_m2"].to_numpy(), clear)
    return table


def check_training_only(table: pd.DataFrame, last_date: str = TRAIN_LAST_DATE):
    """Refuse any table that reaches past the training years: the guard that
    keeps 2024 (the test year) out of every fitted number."""
    if len(table) == 0:
        raise ValueError("no training rows")
    latest = local_dates(table.index).max()
    if latest > last_date:
        raise ValueError(f"training data reaches {latest}: nothing after {last_date} (the test year) may be fitted")


def training_rows(table: pd.DataFrame, first_date: str | None = None, last_date: str = TRAIN_LAST_DATE):
    """Only the hours whose Houston date lies in [first_date, last_date]."""
    dates = local_dates(table.index)
    keep = dates <= last_date
    if first_date is not None:
        keep &= dates >= first_date
    rows = table[keep]
    if rows.empty:
        raise ValueError(f"no rows between {first_date} and {last_date}")
    return rows


def enforce_physics(frame: pd.DataFrame) -> pd.DataFrame:
    """The hard limits every generated hour obeys, whichever generator made it:

        humidity and cloud stay within 0..100 %
        rain and wind are never negative
        sunlight is 0 at night and never above the clear-sky sunlight (pvlib)

    `frame` needs a clear_w_m2 column. Returns a corrected copy.
    """
    out = frame.copy()
    out["humidity_pct"] = out["humidity_pct"].clip(0.0, 100.0)
    out["cloud_pct"] = out["cloud_pct"].clip(0.0, 100.0)
    out["precip_mm"] = out["precip_mm"].clip(lower=0.0)
    out["wind_m_s"] = out["wind_m_s"].clip(lower=0.0)
    clear = out["clear_w_m2"].clip(lower=0.0)
    out["solar_w_m2"] = np.minimum(out["solar_w_m2"].clip(lower=0.0), clear)   # clear = 0 at night
    return out


def physics_violations(frame: pd.DataFrame, tolerance: float = 1e-9) -> dict:
    """How many hours break each physics limit (a generated year must score all zeros)."""
    clear = frame["clear_w_m2"].to_numpy()
    solar = frame["solar_w_m2"].to_numpy()
    return {
        "humidity_outside_0_100": int(((frame["humidity_pct"] < 0) | (frame["humidity_pct"] > 100)).sum()),
        "cloud_outside_0_100": int(((frame["cloud_pct"] < 0) | (frame["cloud_pct"] > 100)).sum()),
        "rain_below_0": int((frame["precip_mm"] < 0).sum()),
        "wind_below_0": int((frame["wind_m_s"] < 0).sum()),
        "sun_at_night": int(((clear <= 0) & (solar > tolerance)).sum()),
        "sun_above_clear_sky": int((solar > clear + tolerance).sum()),
    }


def year_span(year: int, lead_hours: int = LEAD_HOURS):
    """(first hour, number of hours) of one Houston calendar year plus `lead_hours` before it.
    January is always standard time, so Jan 1 00:00 Houston = 06:00 UTC."""
    start = pd.Timestamp(f"{year}-01-01 00:00", tz=TZ).tz_convert("UTC")
    end = pd.Timestamp(f"{year + 1}-01-01 00:00", tz=TZ).tz_convert("UTC")
    first = start - lead_hours * HOUR
    return first, int((end - first) / HOUR)


def in_year(table: pd.DataFrame, year: int) -> pd.DataFrame:
    """The rows of one Houston calendar year (drops a generated year's lead week)."""
    dates = local_dates(table.index)
    return table[(dates >= f"{year}-01-01") & (dates <= f"{year}-12-31")]


# ======================================================================
# The baseline: analog days
# ======================================================================

class AnalogDaysGenerator:
    """A new year stitched together from real training days.

    For each new day D (a Houston standard-time day, 24 hours):
      1. Candidates: the training days within +-window_days of D's day of the
         year ("the same season"), from any training year.
      2. Continuity: compare the last `match_hours` hours of the day generated
         before D with the last hours of the day BEFORE each candidate
         (temperature, humidity, cloud; each divided by its training spread).
         Keep the k = sqrt(n) closest candidates and pick one at random with
         probability proportional to 1/rank (the closest is twice as likely as
         the second). This is the k-nearest-neighbour bootstrap of Lall and
         Sharma (1996): a new day follows a day like the one we just made.
      3. Copy the candidate's 24 hours. Sunlight is copied as its clear-sky
         index k and multiplied by D's own clear-sky curve, so the sun rises and
         sets on D's schedule and can never beat the clear sky.
    """

    name = "analog days"
    LIBRARY = ("temp_c", "humidity_pct", "precip_mm", "cloud_pct", "wind_m_s", "k")
    MATCHED = (0, 1, 3)                 # temperature, humidity, cloud (positions in LIBRARY)

    def __init__(self, train: pd.DataFrame, site, window_days: int = 15, match_hours: int = 3):
        check_training_only(train)
        self.site, self.window_days, self.match_hours = site, window_days, match_hours

        # Whole standard-time days only (24 hours each).
        day = (train.index.tz_convert(None) + STANDARD_OFFSET).normalize()
        counts = pd.Series(1, index=day).groupby(level=0).count()
        whole = counts.index[counts == 24]
        rows = train[day.isin(whole)].sort_index()
        self.days = pd.DatetimeIndex(whole).sort_values()
        self.values = rows[list(self.LIBRARY)].to_numpy(dtype=float).reshape(len(self.days), 24, len(self.LIBRARY))
        self.day_of_year = self.days.day_of_year.to_numpy()

        # How each library day ends: its last hours of temperature, humidity and
        # cloud, in units of each one's spread over the training hours.
        spread = rows[[self.LIBRARY[i] for i in self.MATCHED]].std().to_numpy()
        tail = self.values[:, -match_hours:, list(self.MATCHED)] / spread
        self.ending = tail.reshape(len(self.days), -1)

        # The library day before each library day (-1 if it isn't in the library).
        position = {d: i for i, d in enumerate(self.days)}
        self.day_before = np.array([position.get(d - pd.Timedelta(days=1), -1) for d in self.days])

    def candidates(self, day_of_year: int) -> np.ndarray:
        """Library days within +-window_days of the day of the year (wrapping round New Year)."""
        gap = np.abs(self.day_of_year - day_of_year)
        gap = np.minimum(gap, 365 - gap)
        found = np.flatnonzero(gap <= self.window_days)
        return found if len(found) else np.argsort(gap, kind="stable")[:10]

    def _pick(self, pool: np.ndarray, previous, rng) -> int:
        """One library day for the next generated day (steps 1 and 2 above)."""
        if previous is not None:
            linked = pool[self.day_before[pool] >= 0]
            if len(linked):
                distance = np.linalg.norm(self.ending[self.day_before[linked]] - self.ending[previous], axis=1)
                order = linked[np.argsort(distance, kind="stable")]
                k = max(1, int(round(math.sqrt(len(order)))))
                weights = 1.0 / np.arange(1, k + 1)
                return int(order[rng.choice(k, p=weights / weights.sum())])
        return int(rng.choice(pool))

    def generate(self, first_hour_utc, n_hours: int, seed: int = 0, return_sources: bool = False):
        """`n_hours` of weather from `first_hour_utc` (a standard-time midnight,
        06:00 UTC; n_hours a multiple of 24). Same seed, same weather."""
        first = pd.Timestamp(first_hour_utc).tz_convert("UTC")
        first_day = first.tz_convert(None) + STANDARD_OFFSET
        if n_hours % 24 or first_day.hour != 0 or first_day.minute != 0:
            raise ValueError("analog days are whole Houston standard-time days: start at 06:00 UTC, "
                             "n_hours a multiple of 24")
        rng = np.random.default_rng(seed)
        picked, previous = [], None
        for d in range(n_hours // 24):
            pool = self.candidates((first_day + pd.Timedelta(days=d)).day_of_year)
            previous = self._pick(pool, previous, rng)
            picked.append(previous)

        hours = pd.date_range(first, periods=n_hours, freq="h", name="hour_utc")
        table = pd.DataFrame(self.values[picked].reshape(n_hours, -1), index=hours, columns=list(self.LIBRARY))
        table["clear_w_m2"] = clear_sky_hourly(self.site, hours)
        table["solar_w_m2"] = table["k"] * table["clear_w_m2"]
        table = enforce_physics(table[list(COLUMNS) + ["clear_w_m2", "k"]])
        return (table, self.days[picked]) if return_sources else table

    def generate_many(self, first_hour_utc, n_hours: int, seeds) -> list[pd.DataFrame]:
        return [self.generate(first_hour_utc, n_hours, seed) for seed in seeds]


# ======================================================================
# For the engine: a generator's weather at any moment
# ======================================================================

class GeneratedWeather:
    """A generator's weather for the engine, one Houston calendar year at a time.

    Year Y is generated the first time any moment in it is asked for, with
    seed + Y (every year differs; the same seed always gives the same years),
    and LEAD_HOURS of weather before Jan 1, so the demand model has its week of
    history from the first hour. Two neighbouring years are generated
    separately, so New Year's Eve -> New Year's Day is a seam.

    .at(moment)        BaseWeather between hour middles (a generated year is
                       replayed exactly like a real one: ReplayWeather)
    .history(hour, n)  the n hours ending at `hour`, the six weather columns
    """

    def __init__(self, generator, site, seed: int = 2026):
        self.generator, self.site, self.seed = generator, site, seed
        self._years: dict[int, pd.DataFrame] = {}
        self._replays: dict[int, ReplayWeather] = {}

    @property
    def label(self) -> str:
        return f"{self.generator.name}, seed {self.seed}"

    @staticmethod
    def year_of(when_utc) -> int:
        return pd.Timestamp(when_utc).tz_convert(TZ).year

    def has_year(self, year: int) -> bool:
        """Is that year generated already? (The app shows a message before a slow one.)"""
        return year in self._years

    def year(self, year: int) -> pd.DataFrame:
        """The generated year (with its lead week), made on first use."""
        if year not in self._years:
            first, n_hours = year_span(year)
            table = self.generator.generate(first, n_hours, seed=self.seed + year)
            self._years[year] = table
            self._replays[year] = ReplayWeather(table, self.site, clear_w_m2=table["clear_w_m2"].to_numpy())
        return self._years[year]

    def history(self, hour, n: int) -> pd.DataFrame:
        hour = pd.Timestamp(hour).tz_convert("UTC").floor("h")
        table = self.year(self.year_of(hour))
        return table.loc[:hour, list(COLUMNS)].iloc[-n:]

    def at(self, when_utc):
        year = self.year_of(when_utc)
        self.year(year)
        return self._replays[year].at(when_utc)


def load_weather_generator(dataset: pd.DataFrame, site, seed: int = 2026, kind: str = "analog",
                           clear_w_m2=None, path: Path = WEATHER_LSTM) -> GeneratedWeather:
    """Generate mode's weather.

    kind="analog"  analog days built from the dataset's training years: the
                   default, because it won the 2023 validation judge (step 5,
                   docs/decisions.md)
    kind="lstm"    the trained LSTM, dream_city/weather/trained_model/weather_lstm.pt from
                   dream_city/weather/train_weather_lstm.py (FileNotFoundError if not trained)
    """
    if kind not in ("lstm", "analog"):
        raise ValueError(f"kind must be 'analog' or 'lstm', got {kind!r}")
    if kind == "lstm":
        from dream_city.weather.weather_lstm import LSTMWeatherGenerator
        return GeneratedWeather(LSTMWeatherGenerator.load(site, path), site, seed)
    table = weather_table(dataset, site, clear_w_m2)
    return GeneratedWeather(AnalogDaysGenerator(training_rows(table), site), site, seed)
