"""The Virtual City Engine: Dream City's weather and electricity, hour by hour.

Built in steps (docs/walkthrough.md):
  step 1  ReplayWeather: real Houston hours from the Dream City dataset
          (dream_city/data_to_train_the_city/clean_dataset/), at any moment
  step 2  tile_hour: every house tile's demand, rooftop solar and net load
  step 4  VirtualCityEngine: the whole town per hour, weather overrides
  step 5  generate mode: weather from weather_generator.GeneratedWeather
  7B      two more overrides for the what-if (bridge/control_room/what_if.py): a
          temperature OFFSET and SNOW (which covers the solar panels)

Engine side: never imports Pygame.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from pvlib.location import Location

from dream_city.weather.live_weather import BaseWeather
from dream_city.electricity_use import data_center_power
from dream_city.folders import DATASET_CSV, DEMAND_MODEL, FACILITIES_CSV

HOUR = pd.Timedelta(hours=1)


def load_dataset(path: Path = DATASET_CSV) -> pd.DataFrame:
    """The Dream City CSV, indexed by each hour's UTC start."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} is missing. Build it first (downloads ~125 MB the first time):\n"
            "    python dream_city/data_to_train_the_city/build_dataset.py")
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

    def __init__(self, table: pd.DataFrame, site, clear_w_m2=None):
        """clear_w_m2: each hour's clear-sky sunlight if already known (a generated
        year carries its own), else worked out here with pvlib."""
        self.hours = table.index
        middles = self.hours + pd.Timedelta(minutes=30)
        # Seconds since 1970 (what datetime.timestamp() gives), whatever unit pandas stores.
        self._seconds = np.asarray((middles - pd.Timestamp("1970-01-01", tz="UTC")) / pd.Timedelta(seconds=1),
                                   dtype=float)
        self._columns = {name: table[name].to_numpy(dtype=float) for name in
                         ("temp_c", "humidity_pct", "precip_mm", "cloud_pct", "wind_m_s", "solar_w_m2")}
        self.clear_w_m2 = (clear_sky_hourly(site, self.hours) if clear_w_m2 is None
                           else np.asarray(clear_w_m2, dtype=float))     # kept: the engine reuses it
        self._columns["clear_sky_index"] = clear_sky_index(self._columns["solar_w_m2"], self.clear_w_m2)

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

    tiles           dream_city.electricity_use.house_tiles.HouseTiles (shares and panel sizes)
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


# ======================================================================
# Step 4: the Virtual City Engine
# ======================================================================

WEATHER_COLUMNS = ("temp_c", "humidity_pct", "precip_mm", "cloud_pct", "solar_w_m2", "wind_m_s")
SLIDER_COLUMNS = {"temperature": "temp_c", "cloud": "cloud_pct", "rain": "precip_mm", "wind": "wind_m_s",
                  "temperature_offset": "temp_offset_c", "snow": "snow_cm_h"}
# Overrides that are not a dataset column (Stage 7B, the what-if):
#   temp_offset_c  added to every hour's temperature, so nights stay cooler than afternoons
#   snow_cm_h      snowfall held at this rate (cm of snow per hour)
EXTRA_OVERRIDES = ("temp_offset_c", "snow_cm_h")
# WHY a fixed order: the temperature must be final before snow asks "is it cold enough to snow?".
OVERRIDE_ORDER = ("temp_c", "temp_offset_c", "cloud_pct", "precip_mm", "wind_m_s", "humidity_pct", "solar_w_m2",
                  "snow_cm_h")
DATASET_HOUSES = 2000          # the dataset's own house count (dream_city/settings/dataset.yaml houses.count)
HISTORY = 168                  # hours of weather the demand model looks back over


def load_facilities(path: Path = FACILITIES_CSV) -> pd.DataFrame:
    """Each facility's kW per hour (the dataset's companion file), indexed by UTC hour."""
    if not Path(path).exists():
        raise FileNotFoundError(f"{path} is missing. Rebuild the dataset:\n    python dream_city/data_to_train_the_city/build_dataset.py")
    table = pd.read_csv(path)
    table.index = pd.DatetimeIndex(pd.to_datetime(table.pop("timestamp_utc"), utc=True), name="hour_utc")
    table.columns = [column.removesuffix("_kw") for column in table.columns]
    return table


def facility_shares(facilities: pd.DataFrame, train_last_date: str = "2023-12-31") -> pd.DataFrame:
    """Each facility's share of business_kw for every (local hour, weekend, season),
    averaged over the TRAINING years only. Generate mode uses it to split the demand
    model's business_kw into buildings."""
    local = facilities.index.tz_convert("America/Chicago")
    train = local.strftime("%Y-%m-%d") <= train_last_date
    rows = facilities[train]
    shares = rows.div(rows.sum(axis=1), axis=0)
    loc = local[train]
    keys = [loc.hour, loc.day_of_week >= 5, np.array(["winter", "spring", "summer", "fall"])[(loc.month % 12) // 3]]
    return shares.groupby(keys).mean()


@dataclass(frozen=True)
class CityState:
    """Everything the city is doing during one hour (all power in kW, averaged over the hour)."""
    hour_utc: pd.Timestamp
    local: object                      # the hour's start, Houston time
    mode: str                          # "replay" or "generate"
    weather: dict                      # this hour's weather after any slider override
    overridden: tuple                  # which weather values a slider is setting
    tiles: pd.DataFrame                # per house tile: homes, demand_kw, solar_kw, net_kw
    solar: object                      # the rooftop fleet's full output (FleetOutput)
    facilities_kw: dict                # hospital, police, school, town_hall, mall
    data_center_kw: float              # kW drawn (positive): IT + cooling + overheads
    demand_source: str                 # where the demand came from (see VirtualCityEngine)
    data_center: dict = None           # its breakdown: it_kw, cooling_kw, fans_kw, losses_kw, other_kw,
                                       # total_kw, pue (data_center_power.power_kw at this hour's temperature)

    @property
    def houses_kw(self):
        return float(self.tiles["demand_kw"].sum())

    @property
    def rooftop_solar_kw(self):
        return float(self.tiles["solar_kw"].sum())

    @property
    def business_kw(self):
        return float(sum(self.facilities_kw.values()))

    @property
    def total_demand_kw(self):
        """Everything the town uses: houses + facilities + data center.
        (What SUPPLIES it, second by second, is the grid's job: bridge/control_room/.)"""
        return self.houses_kw + self.business_kw + self.data_center_kw


class VirtualCityEngine:
    """Dream City, hour by hour. The engine never imports Pygame.

    mode="replay"    the real Houston hours of 2022-2024 (the dataset): weather, house
                     demand and every facility, exactly as they were.
    mode="generate"  new weather from a generator (weather_generator.GeneratedWeather:
                     analog days or the LSTM) on the same calendar; demand from the
                     demand model, facilities split by their training-years shares.

    A Control Panel slider overrides a weather value (set_override). In replay the
    hour's demand then becomes:
        real demand x model(weather with the override) / model(the real weather)
    so the slider changes demand the way the model learned, while the hour keeps
    its own real quirks. An override enters the weather history from the hour it
    was set, so a heat wave you start keeps warming the houses over the next hours.

    step() advances one hour; state_at(t) jumps to the hour holding t (cached).
    """

    def __init__(self, mode="replay", start=None, seed=2026, city=None, dataset=None, facilities=None,
                 demand_model=None, generator=None):
        from dream_city.town_map.city_layout import load_city
        from dream_city.time_and_sky.town_location import load_site
        from dream_city.solar_panels.rooftop_solar import RooftopSolarFleet
        from dream_city.electricity_use.house_tiles import load_house_tiles

        if mode not in ("replay", "generate"):
            raise ValueError(f"mode must be 'replay' or 'generate', got {mode!r}")
        self.site = load_site()
        self.city = city or load_city()
        self.tiles = load_house_tiles(self.city)
        self.fleet = RooftopSolarFleet.from_city(self.city, dc_kw_per_home=self.tiles.panel_kw_per_home)
        self.table = dataset if dataset is not None else load_dataset()
        self.facilities = facilities if facilities is not None else load_facilities()
        self.replay = ReplayWeather(self.table, self.site)
        self._clear = pd.Series(self.replay.clear_w_m2, index=self.table.index)
        self._shares = facility_shares(self.facilities)
        self.seed = seed
        self.generator = generator
        self._demand_model = demand_model
        self.mode = mode
        if mode == "generate" and generator is None:
            raise RuntimeError("generate mode needs a weather generator")

        # The data center has no placeholder: _compute works it out every hour (data_center_power.py).
        # The supply side (reactor, battery, flywheels) is the grid's: bridge/control_room/.

        self.overrides = {}            # weather column -> value in real units
        self.override_since = {}       # weather column -> first UTC hour it applies
        self._cache = {}
        self._weather_settings = self._snow_model = None       # read on first use (rain or snow, panel snow)
        first = self.table.index[0]
        self.hour = self._clamp(pd.Timestamp(start).tz_convert("UTC").floor("h") if start is not None else first)

    # ------------------------------------------------------------------ settings

    @property
    def demand_model(self):
        """The saved demand model (dream_city/electricity_use/trained_model/demand_model.joblib), loaded on first use."""
        if self._demand_model is None:
            from dream_city.electricity_use.electricity_demand_mlp import load
            try:
                self._demand_model = load(DEMAND_MODEL)
            except FileNotFoundError:
                self._demand_model = False          # remembered: no model, sliders can't change demand
        return self._demand_model or None

    def use_generator(self, generator):
        """Plug in generate mode's weather (a weather_generator.GeneratedWeather)."""
        self.generator = generator
        self._cache.clear()

    def set_mode(self, mode):
        if mode == "generate" and self.generator is None:
            raise RuntimeError("generate mode needs a weather generator")
        if mode not in ("replay", "generate"):
            raise ValueError(f"mode must be 'replay' or 'generate', got {mode!r}")
        self.mode = mode
        self._cache.clear()

    def set_override(self, name, value, since_utc=None):
        """Set (value in real units) or release (None) one weather value.
        name: "temperature", "cloud", "rain", "wind", "temperature_offset", "snow"
        (or the column name). The real city never gets one (run_modes.py); the what-if's
        copy of the engine does (bridge/control_room/what_if.py)."""
        column = SLIDER_COLUMNS.get(name, name)
        if column not in WEATHER_COLUMNS and column not in EXTRA_OVERRIDES:
            raise ValueError(f"unknown weather value {name!r}")
        if value is None:
            self.overrides.pop(column, None)
            self.override_since.pop(column, None)
        else:
            if column not in self.overrides:
                since = since_utc if since_utc is not None else self.hour
                self.override_since[column] = pd.Timestamp(since).tz_convert("UTC").floor("h")
            self.overrides[column] = float(value)
        self._cache.clear()

    def clear_overrides(self):
        self.overrides.clear()
        self.override_since.clear()
        self._cache.clear()

    # ------------------------------------------------------------------ time

    def _clamp(self, hour):
        """Replay can only show hours the dataset has, so it stays inside them.
        Generate mode makes weather for any year (LIVE runs on today's date)."""
        if self.mode != "replay":
            return hour
        return min(max(hour, self.table.index[0]), self.table.index[-1])

    def step(self) -> CityState:
        """Advance one hour and return the city during it."""
        self.hour = self._clamp(self.hour + HOUR)
        return self.state_at(self.hour)

    def state_at(self, when_utc) -> CityState:
        """The city during the hour that holds `when_utc` (computed once, then cached)."""
        hour = self._clamp(pd.Timestamp(when_utc).tz_convert("UTC").floor("h"))
        key = (hour, self.mode, tuple(sorted(self.overrides.items())))
        if key not in self._cache:
            if len(self._cache) > 48:
                self._cache.clear()
            self._cache[key] = self._compute(hour)
        return self._cache[key]

    def base_weather(self):
        """What AUTO follows in the live weather, at any moment (smooth between hours)."""
        return self.replay if self.mode == "replay" else self.generator

    # ------------------------------------------------------------------ the hour

    def _base_history(self, hour) -> pd.DataFrame:
        """The weather of the HISTORY hours ending at `hour`, before any slider."""
        if self.mode == "generate":
            return self.generator.history(hour, HISTORY)
        return self.table.loc[:hour, list(WEATHER_COLUMNS)].iloc[-HISTORY:]

    def _settings(self):
        """dream_city/settings/city.yaml weather: (rain or snow) and dream_city/settings/solar.yaml snow_model:."""
        if self._weather_settings is None:
            import yaml

            from dream_city.weather.live_weather import load_weather_settings
            from dream_city.folders import SOLAR_SETTINGS
            self._weather_settings = load_weather_settings()
            with open(SOLAR_SETTINGS, encoding="utf-8") as file:
                self._snow_model = yaml.safe_load(file)["snow_model"]
        return self._weather_settings, self._snow_model

    def _snow_share(self, temp_c):
        """How much of what falls is snow at this temperature (0..1), the project's one rule."""
        from dream_city.weather.live_weather import split_precipitation
        return split_precipitation(1.0, float(temp_c), self._settings()[0])[0]

    def _with_overrides(self, history: pd.DataFrame) -> pd.DataFrame:
        """The same hours with each override applied from the hour it was set.
        A cloud, rain or snow override also resets the sunlight to Kasten & Czeplak's.

        Snow (cm/h) adds its WATER to the precipitation (10 cm of snow = 1 cm of
        water, dream_city/settings/city.yaml snow_to_liquid_ratio), so the demand model and the
        clouds see it, and it needs clouds like rain does."""
        history = history.copy()
        sky_changed = np.zeros(len(history), dtype=bool)
        wet = None
        for column in OVERRIDE_ORDER:
            if column not in self.overrides:
                continue
            value = self.overrides[column]
            active = history.index >= self.override_since[column]
            if column == "temp_offset_c":
                history.loc[active, "temp_c"] = history.loc[active, "temp_c"] + value
            elif column == "snow_cm_h":
                ratio = float(self._settings()[0].get("snow_to_liquid_ratio", 10))
                history.loc[active, "precip_mm"] = history.loc[active, "precip_mm"] + value * 10.0 / ratio
                if value > 0:                   # WHY: "no snow" must not swap the measured sunlight for a formula
                    sky_changed |= active
            else:
                history.loc[active, column] = value
                if column in ("cloud_pct", "precip_mm"):
                    sky_changed |= active
            if column in ("precip_mm", "snow_cm_h"):
                wet = active if wet is None else wet | active
        if sky_changed.any():
            rows = history.index[sky_changed]
            cover = history.loc[rows, "cloud_pct"].to_numpy() / 100.0
            if wet is not None:
                rain = history.loc[rows, "precip_mm"].to_numpy()
                cover = np.where(rain > 0, np.maximum(cover, 0.8 + 0.2 * np.minimum(1.0, rain / 2.5)), cover)
            history.loc[rows, "cloud_pct"] = cover * 100.0
            clear = self._clear.reindex(rows)
            if clear.isna().any():
                clear = pd.Series(clear_sky_hourly(self.site, rows), index=rows)
            history.loc[rows, "solar_w_m2"] = clear.to_numpy() * (1.0 - 0.75 * cover ** 3.4)
        return history

    def _rain_and_snow(self, weather: dict, overridden: tuple) -> dict:
        """This hour's rain (mm/h), snow (cm/h) and the share of the panels under snow.

        No override: what falls is split by the temperature (all snow at or below 0 C,
        all rain from 2 C: core.conditions.split_precipitation).
        A RAIN override stays rain (below 0 C that is freezing rain, as in Houston's
        February 2021 and 2023 ice storms). A SNOW override is snow only where it is
        cold enough: in warmer hours the same water falls as rain.
        """
        from dream_city.weather.live_weather import split_precipitation

        settings, snow_model = self._settings()
        precip, temp = max(float(weather["precip_mm"]), 0.0), float(weather["temp_c"])
        if "snow_cm_h" in overridden:
            ratio = float(settings.get("snow_to_liquid_ratio", 10))
            water = self.overrides["snow_cm_h"] * 10.0 / ratio
            snow_water = water * self._snow_share(temp)
            rain, snow_cm_h = precip - snow_water, snow_water * ratio / 10.0
        elif "precip_mm" in overridden:
            rain, snow_cm_h = precip, 0.0
        else:
            _, rain, _, snow_cm_h = split_precipitation(precip, temp, settings)
        # ASSUMPTION: panels under falling snow are covered in proportion to the snowfall, fully
        # from 1 cm/h (NREL, Marion et al. 2013: dream_city/settings/solar.yaml snow_model.bury_above_cm_per_h).
        # WHY nothing slides off: the what-if holds the snow for every hour, so a new layer keeps
        # falling; a covered panel gives almost nothing, because a centimetre or two of snow blocks
        # nearly all the light. Only an override covers panels: the recorded and generated years
        # keep their own sunlight (Houston's real snow hours are already in it).
        cover = 0.0
        if "snow_cm_h" in overridden:
            cover = min(1.0, snow_cm_h / float(snow_model["bury_above_cm_per_h"]))
        return {"rain_mm_h": max(rain, 0.0), "snow_cm_h": snow_cm_h, "panel_snow": cover}

    def _compute(self, hour) -> CityState:
        from dream_city.solar_panels.rooftop_solar import weather_for_hour

        base = self._base_history(hour)
        effective = self._with_overrides(base) if self.overrides else base
        weather = effective.iloc[-1].to_dict()
        overridden = tuple(sorted(c for c, since in self.override_since.items() if hour >= since))
        weather.update(self._rain_and_snow(weather, overridden))
        # The model (and PyTorch) only loads when something needs it: a slider or generate mode.
        model = self.demand_model if (overridden or self.mode == "generate") else None

        if self.mode == "replay":
            per_house = float(self.table.at[hour, "houses_kw"]) / DATASET_HOUSES
            facilities = self.facilities.loc[hour].to_dict()
            source = "dataset"
            if overridden and model is not None:
                ratio = (model.predict(effective).iloc[-1] / model.predict(base).iloc[-1]).to_dict()
                per_house *= ratio["per_house_kw"]
                facilities = {name: kw * ratio["business_kw"] for name, kw in facilities.items()}
                source = "dataset x model ratio"
            elif overridden:
                source = "dataset (no demand model: run dream_city/electricity_use/train_electricity_demand_mlp.py)"
        else:
            if model is None:
                raise RuntimeError("generate mode needs the demand model: python dream_city/electricity_use/train_electricity_demand_mlp.py")
            predicted = model.predict(effective).iloc[-1]
            per_house = float(predicted["per_house_kw"])
            local = hour.tz_convert("America/Chicago")
            season = ("winter", "spring", "summer", "fall")[(local.month % 12) // 3]
            shares = self._shares.loc[(local.hour, local.day_of_week >= 5, season)]
            facilities = (shares * float(predicted["business_kw"])).to_dict()
            source = "model"

        town = per_house * self.tiles.total_homes
        # The data center from its formula, at this hour's temperature AFTER any slider (so the
        # temperature slider moves its cooling too) and the server capacity of this Houston year.
        year = hour.tz_convert(self.site.zone).year
        dc = data_center_power.power_kw(weather["temp_c"], data_center_power.it_capacity_kw(year))
        sky = weather_for_hour(self.site, hour, weather["solar_w_m2"], weather["temp_c"], weather["wind_m_s"])
        output = self.fleet.update(sky, snow_cover=weather["panel_snow"] or None)
        solar = np.array([output.tile_ac_kw[t] for t in self.tiles.ids])
        demand = town * self.tiles.weights
        tiles = pd.DataFrame({"homes": self.tiles.homes, "demand_kw": demand, "solar_kw": solar,
                              "net_kw": demand - solar}, index=pd.Index(self.tiles.ids, name="tile"))
        return CityState(hour_utc=hour, local=hour.tz_convert(self.site.zone).to_pydatetime(), mode=self.mode,
                         weather=weather, overridden=overridden, tiles=tiles, solar=output,
                         facilities_kw={k: float(v) for k, v in facilities.items()},
                         data_center_kw=dc["total_kw"], demand_source=source,
                         data_center=dc)
