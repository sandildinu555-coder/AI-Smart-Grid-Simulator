"""The Virtual City Engine: Dream City's weather and electricity, hour by hour.

Step 1 of the build: the REPLAY weather the app runs on. Real Houston hours
from the Dream City dataset (data_for_city/processed/), at any moment.
The full engine (per-tile demand, solar, net load, overrides, generate mode)
is built on top of this in later steps.

Engine side: never imports Pygame.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from pvlib.location import Location

from smart_grid.core.conditions import BaseWeather

ROOT = Path(__file__).resolve().parents[3]
DATASET_CSV = ROOT / "data_for_city" / "processed" / "dream_city_hourly_2022_2024.csv"

HOUR = pd.Timedelta(hours=1)


def load_dataset(path: Path = DATASET_CSV) -> pd.DataFrame:
    """The Dream City CSV, indexed by each hour's UTC start."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} is missing. Build it first (downloads ~125 MB the first time):\n"
            "    python scripts/build_dataset.py")
    table = pd.read_csv(path)
    table.index = pd.DatetimeIndex(pd.to_datetime(table["timestamp_utc"], utc=True), name="hour_utc")
    return table


def clear_sky_hourly(site, hours_utc: pd.DatetimeIndex) -> np.ndarray:
    """Clear-sky sunlight (pvlib Ineichen) averaged over each hour [t, t + 1 h), W/m2.

    Sampled in the middle of each 5-minute slice of the hour (12 samples), then
    averaged: the same way the dataset's hourly sunlight is an hourly average.
    """
    location = Location(site.latitude, site.longitude, tz="UTC", altitude=site.elevation_m)
    offsets = pd.to_timedelta(np.arange(2.5, 60, 5), unit="min")
    times = hours_utc.repeat(len(offsets)) + np.tile(offsets, len(hours_utc))
    ghi = location.get_clearsky(times, model="ineichen")["ghi"].to_numpy()
    return ghi.reshape(len(hours_utc), len(offsets)).mean(axis=1)


def clear_sky_index(solar_w_m2: np.ndarray, clear_w_m2: np.ndarray, min_clear_w_m2: float = 20.0) -> np.ndarray:
    """Measured / clear-sky sunlight per hour, between 0 and 1.

    In the dim hours at dawn and dusk (clear sky under 20 W/m2) the ratio is
    noisy, so those hours borrow the nearest daylight hour's value; at night
    it doesn't matter (there is no sunlight to scale).
    """
    k = np.full(len(solar_w_m2), np.nan)
    bright = clear_w_m2 >= min_clear_w_m2
    k[bright] = np.clip(solar_w_m2[bright] / clear_w_m2[bright], 0.0, 1.0)
    return pd.Series(k).ffill().bfill().fillna(1.0).to_numpy()


class ReplayWeather:
    """Real hourly Houston weather from the Dream City dataset, at any moment.

    Each row describes one hour [t, t + 1 h). For smooth animation, each value
    is treated as sitting in the middle of its hour (t + 30 min) and we draw
    straight lines between those points. Moments before the first or after the
    last hour get the first or last hour's weather.
    """

    def __init__(self, table: pd.DataFrame, site):
        self.hours = table.index
        middles = self.hours + pd.Timedelta(minutes=30)
        # Seconds since 1970 (what datetime.timestamp() gives), whatever unit pandas stores.
        self._seconds = np.asarray((middles - pd.Timestamp("1970-01-01", tz="UTC")) / pd.Timedelta(seconds=1),
                                   dtype=float)
        self._columns = {name: table[name].to_numpy(dtype=float) for name in
                         ("temp_c", "humidity_pct", "precip_mm", "cloud_pct", "wind_m_s", "solar_w_m2")}
        clear = clear_sky_hourly(site, self.hours)
        self._columns["clear_sky_index"] = clear_sky_index(self._columns["solar_w_m2"], clear)

    @property
    def first_hour_utc(self):
        return self.hours[0].to_pydatetime()

    @property
    def last_moment_utc(self):
        """The last moment the data covers: the end of the last hour, minus a second."""
        return (self.hours[-1] + HOUR - pd.Timedelta(seconds=1)).to_pydatetime()

    def _value(self, name, seconds):
        return float(np.interp(seconds, self._seconds, self._columns[name]))

    def at(self, when_utc) -> BaseWeather:
        s = when_utc.timestamp()
        return BaseWeather(
            temp_c=self._value("temp_c", s),
            humidity_pct=self._value("humidity_pct", s),
            precip_mm_h=self._value("precip_mm", s),          # mm in the hour = mm/h
            cloud_fraction=self._value("cloud_pct", s) / 100.0,
            wind_m_s=self._value("wind_m_s", s),
            clear_sky_index=self._value("clear_sky_index", s),
        )


# ======================================================================
# Step 2: every house tile's demand, rooftop solar and net load
# ======================================================================

def tile_hour(tiles, fleet, hour_weather, town_houses_kw: float) -> pd.DataFrame:
    """One hour, one row per tile: demand, rooftop solar and net load, in kW.

    tiles           virtual_city_engine.house_tiles.HouseTiles (shares and panel sizes)
    fleet           solar.rooftop_solar.RooftopSolarFleet for the same tiles
    hour_weather    solar.rooftop_solar.weather_for_hour(...) for this hour
    town_houses_kw  the town's total house demand this hour

    net = demand - solar: positive means the tile draws from the grid,
    negative means its roofs push power back into it.
    """
    demand = town_houses_kw * tiles.weights
    output = fleet.update(hour_weather)
    solar = np.array([output.tile_ac_kw[tile_id] for tile_id in tiles.ids])
    return pd.DataFrame({"homes": tiles.homes, "demand_kw": demand, "solar_kw": solar,
                         "net_kw": demand - solar}, index=pd.Index(tiles.ids, name="tile"))
