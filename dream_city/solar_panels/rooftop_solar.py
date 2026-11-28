"""Rooftop solar power for the town's homes: real panels, real physics.

From sunlight to the socket. These are the same steps NREL's PVWatts and SAM
models use, built from pvlib's implementations:

  1. Sunlight on the tilted roof ("plane of array", POA): the Sun's direct
     beam plus light from the sky and bounced off the ground (Perez 1990).
  2. Reflection off the panel glass when the sun hits at a low angle
     (PVWatts "physical" model).
  3. Cell temperature from sunlight, air temperature and wind (SAM NOCT
     model). Hot cells make less power, by each panel's datasheet
     temperature coefficient.
  4. DC power: datasheet Pmax x (sunlight / 1000) x temperature factor, with
     the panel's low-light behaviour (PVWatts DC model, Marion's correction).
  5. System losses (dust, wiring, mismatch...) and the panels' ageing.
  6. Inverter: DC -> AC through its real efficiency curve, capped at its
     rating. On bright, cool days the panels can make more than the inverter
     can pass. That is "clipping".

The panels, inverters and the town's mix of roofs are in dream_city/settings/solar.yaml,
each with its source. The sky (sun position, sunlight) comes from
dream_city.time_and_sky.sunlight; the Virtual City Engine feeds in the measured weather.

Engine-side physics: never imports Pygame.
"""

import math
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import lru_cache

import numpy as np
import pandas as pd
import yaml
from pvlib import atmosphere, iam, inverter, irradiance, pvsystem, solarposition, temperature

from dream_city.folders import SOLAR_SETTINGS
from dream_city.time_and_sky.sun_and_moon import SunPosition
from dream_city.time_and_sky.town_location import load_site
from dream_city.time_and_sky.sunlight import SkyModel, split_ghi

TIMEZONE = "America/Chicago"           # Dream City (Houston); kept for older code and tests

DEFAULT_PANEL = "rec_alpha_pure_r_430"


# ======================================================================
# Products and settings (from dream_city/settings/solar.yaml)
# ======================================================================

@dataclass(frozen=True)
class Panel:
    key: str
    brand: str
    model: str
    technology: str
    pmax_w: float           # power at Standard Test Conditions
    efficiency: float       # 0..1
    gamma_pmax: float       # fractional power change per deg C (negative)
    noct_c: float           # cell temperature at 800 W/m2, 20 C air, 1 m/s
    low_light_200: float    # relative efficiency at 200 W/m2
    lid: float              # one-off light-induced degradation (fraction)
    source: str

    @property
    def n_type(self):
        return "n-type" in self.technology

    @property
    def low_light_k(self):
        """PVWatts/Marion 'k': power lost at 200 W/m2 as a fraction of Pmax."""
        return 0.2 * (1.0 - self.low_light_200)

    @property
    def label(self):
        return f"{self.brand} {self.model}"


@dataclass(frozen=True)
class Inverter:
    key: str
    name: str
    kind: str               # "micro" (one per panel) or "string" (one per house)
    ac_w: float             # rating: per panel for micro, per house for string
    efficiency: float       # CEC weighted efficiency
    source: str


@dataclass(frozen=True)
class SolarSettings:
    loss_fraction: float          # constant system losses except dirt (0..1)
    soiling: float                # typical dirt loss when nothing else is known (0..1)
    degradation_per_year: float
    mount_standoff_in: float
    array_height_stories: int
    transmittance_absorptance: float
    reflection_n: float
    reflection_K: float
    reflection_L: float
    albedo: float


@dataclass(frozen=True)
class SolarCatalog:
    panels: dict
    inverters: dict
    micro_pairing: dict
    string_inverter: str
    fleet: dict
    settings: SolarSettings


def load_catalog(path=SOLAR_SETTINGS):
    with open(path, encoding="utf-8") as file:
        data = yaml.safe_load(file)

    panels = {
        key: Panel(key=key, brand=p["brand"], model=p["model"], technology=p["technology"],
                   pmax_w=float(p["pmax_w"]), efficiency=float(p["efficiency"]),
                   gamma_pmax=float(p["gamma_pmax"]), noct_c=float(p["noct_c"]),
                   low_light_200=float(p["low_light_200"]), lid=float(p["lid"]),
                   source=p["source"])
        for key, p in data["panels"].items()
    }
    inverters = {
        key: Inverter(key=key, name=i["name"], kind=i["kind"], ac_w=float(i["ac_w"]),
                      efficiency=float(i["efficiency"]), source=i["source"])
        for key, i in data["inverters"].items()
    }

    losses = data["losses_percent"]
    # Dirt (soiling) is kept separate: live weather can wash it off.
    loss_fraction = pvsystem.pvwatts_losses(
        soiling=0, shading=losses["shading"], snow=losses["snow"],
        mismatch=losses["mismatch"], wiring=losses["wiring"],
        connections=losses["connections"], lid=0, nameplate_rating=losses["nameplate_rating"],
        age=0, availability=0,
    ) / 100.0

    thermal, reflection = data["thermal"], data["reflection"]
    settings = SolarSettings(
        loss_fraction=float(loss_fraction),
        soiling=float(losses["soiling"]) / 100.0,
        degradation_per_year=float(data["degradation_per_year"]),
        mount_standoff_in=float(thermal["mount_standoff_in"]),
        array_height_stories=int(thermal["array_height_stories"]),
        transmittance_absorptance=float(thermal["transmittance_absorptance"]),
        reflection_n=float(reflection["n"]),
        reflection_K=float(reflection["K"]),
        reflection_L=float(reflection["L"]),
        albedo=float(data["albedo"]),
    )

    for panel_key, inverter_key in data["micro_pairing"].items():
        if panel_key not in panels or inverters[inverter_key].kind != "micro":
            raise ValueError(f"bad micro pairing {panel_key} -> {inverter_key}")
    if inverters[data["string_inverter"]].kind != "string":
        raise ValueError("string_inverter must be a 'string' inverter")

    return SolarCatalog(panels=panels, inverters=inverters,
                        micro_pairing=dict(data["micro_pairing"]),
                        string_inverter=data["string_inverter"],
                        fleet=data["fleet"], settings=settings)


# ======================================================================
# The physics, for many roofs at once (numpy arrays, one entry per home)
# ======================================================================

@dataclass
class RoofArrays:
    """N home systems side by side. Every field is a numpy array of length N."""
    tilt: np.ndarray            # degrees from horizontal
    azimuth: np.ndarray         # degrees clockwise from north
    panels: np.ndarray          # number of panels on the roof
    pdc0_w: np.ndarray          # nameplate DC = panels x Pmax
    gamma: np.ndarray           # temperature coefficient (1/C)
    noct: np.ndarray
    efficiency: np.ndarray
    low_light_k: np.ndarray
    lid: np.ndarray
    install_year: np.ndarray
    is_micro: np.ndarray        # bool
    ac_w: np.ndarray            # inverter rating: per panel (micro) or per house (string)
    inverter_eta: np.ndarray    # CEC efficiency

    def __len__(self):
        return len(self.tilt)

    @property
    def ac_limit_w(self):
        """The most AC each system can ever deliver."""
        return np.where(self.is_micro, self.ac_w * self.panels, self.ac_w)


def _age_years(install_year, local_date):
    """Years since mid-year of installation (never negative)."""
    years = local_date.year + (local_date.timetuple().tm_yday - 182) / 365.25 - install_year
    return np.maximum(years, 0.0)


def roof_power(roofs, weather, settings, air_temperature_c=None, wind_speed_m_s=None,
               beam_factor=None, soiling=None, albedo=None, snow_cover=0.0):
    """Run the whole chain for every roof at one moment.

    weather       WeatherNow or Conditions (sun position, sunlight, air, wind)
    beam_factor   per roof, 0..1: share of the sun's beam getting through the
                  clouds at that roof (needs Conditions.dni_sun). None = use the
                  town-average sunlight for every roof.
    soiling       fraction lost to dirt (None = typical 2 %)
    albedo        ground reflectance (None = grass; snow is much brighter)
    snow_cover    share of the panel height under snow (0..1)

    Returns a dict of arrays (one value per roof):
        poa        sunlight reaching the panel surface, W/m2
        effective  sunlight that gets into the cells (after glass reflection), W/m2
        cell_temp  deg C
        dc_w       DC power after losses and ageing, W
        ac_w       AC power out of the inverter(s), W
        clipped_w  power lost because the inverter was at its limit, W
    """
    n = len(roofs)
    t_air = weather.air_temperature_c if air_temperature_c is None else air_temperature_c
    wind = weather.wind_speed_m_s if wind_speed_m_s is None else wind_speed_m_s
    zeros = np.zeros(n)

    sun = weather.sun
    if weather.ghi <= 0.0 or sun.apparent_zenith >= 90.0:
        # Night (or the sun exactly on the horizon): no power, cells at air temperature.
        return {"poa": zeros, "effective": zeros, "cell_temp": np.full(n, float(t_air)),
                "dc_w": zeros, "ac_w": zeros, "clipped_w": zeros}

    # 1. Sunlight on each tilted roof (Perez sky model). Under a passing cloud
    #    a roof loses the sun's beam but keeps the light from the sky.
    if beam_factor is not None:
        dni = weather.dni_sun * np.asarray(beam_factor, dtype=float)
        ghi = weather.dhi + dni * max(np.cos(np.radians(sun.apparent_zenith)), 0.0)
    else:
        dni, ghi = weather.dni, weather.ghi

    sky = irradiance.get_total_irradiance(
        roofs.tilt, roofs.azimuth, sun.apparent_zenith, sun.azimuth,
        dni, ghi, weather.dhi,
        dni_extra=weather.dni_extra, airmass=weather.airmass,
        albedo=settings.albedo if albedo is None else albedo, model="perez",
    )
    direct = np.clip(np.nan_to_num(np.asarray(sky["poa_direct"], dtype=float)), 0.0, None)
    diffuse = np.clip(np.nan_to_num(np.asarray(sky["poa_diffuse"], dtype=float)), 0.0, None)
    poa = direct + diffuse

    # 2. Glass reflects more of the beam when it arrives at a steep angle.
    angle = irradiance.aoi(roofs.tilt, roofs.azimuth, sun.apparent_zenith, sun.azimuth)
    transmitted = iam.physical(angle, n=settings.reflection_n, K=settings.reflection_K,
                               L=settings.reflection_L)
    effective = direct * np.nan_to_num(transmitted) + diffuse

    # 3. Cell temperature (SAM NOCT model). Guard the poa = 0 case.
    lit = poa > 0.0
    safe_poa = np.where(lit, poa, 1.0)
    cell_temp = temperature.noct_sam(
        safe_poa, t_air, wind, roofs.noct, roofs.efficiency,
        effective_irradiance=np.where(lit, effective, 1.0),
        transmittance_absorptance=settings.transmittance_absorptance,
        array_height=settings.array_height_stories,
        mount_standoff=settings.mount_standoff_in,
    )
    cell_temp = np.where(lit, cell_temp, t_air)

    # 4. DC power from the datasheet values (PVWatts DC + low-light correction).
    dc = pvsystem.pvwatts_dc(effective, cell_temp, roofs.pdc0_w, roofs.gamma,
                             k=roofs.low_light_k, cap_adjustment=True)

    # 5. System losses, dirt, first-year LID, yearly ageing, and snow on the panels
    #    (with per-panel electronics a buried panel just drops out: loss = cover).
    age = _age_years(roofs.install_year, weather.local.date())
    dirt = settings.soiling if soiling is None else soiling
    derate = ((1.0 - settings.loss_fraction) * (1.0 - dirt) * (1.0 - roofs.lid)
              * (1.0 - settings.degradation_per_year * age) * (1.0 - min(max(snow_cover, 0.0), 1.0)))
    dc = np.asarray(dc, dtype=float) * derate

    # 6. Inverter: a microinverter sees one panel's DC; a string inverter the whole roof's.
    dc_in = np.where(roofs.is_micro, dc / roofs.panels, dc)
    pdc0_inverter = roofs.ac_w / roofs.inverter_eta
    ac_one = inverter.pvwatts(dc_in, pdc0_inverter, eta_inv_nom=roofs.inverter_eta)
    ac = np.where(roofs.is_micro, ac_one * roofs.panels, ac_one)

    # What the inverter could have delivered without its cap (same efficiency curve).
    zeta = np.where(dc_in > 0, dc_in / pdc0_inverter, 1.0)
    eta_curve = roofs.inverter_eta / 0.9637 * (-0.0162 * zeta - 0.0059 / zeta + 0.9858)
    uncapped = np.maximum(eta_curve * dc_in, 0.0) * np.where(roofs.is_micro, roofs.panels, 1)
    clipped = np.maximum(uncapped - ac, 0.0)

    return {"poa": poa, "effective": effective, "cell_temp": cell_temp,
            "dc_w": dc, "ac_w": ac, "clipped_w": clipped}


# ======================================================================
# One home (handy for experiments and tests)
# ======================================================================

@lru_cache(maxsize=1)
def default_weather():
    """The town's sky model (dream_city/settings/city.yaml site), built once: the haze climatology takes ~30 ms."""
    return SkyModel(load_site())


@lru_cache(maxsize=1)
def default_catalog():
    return load_catalog()


class RoofSolarModel:
    """One home's rooftop solar system.

    Example: RoofSolarModel(30, 180).calculate(pd.Timestamp("2024-06-21 13:00", tz=TIMEZONE))
    """

    def __init__(self, roof_tilt_deg=30.0, roof_azimuth_deg=180.0, panel=DEFAULT_PANEL,
                 inverter_key=None, panel_count=None, install_year=2025,
                 catalog=None, weather=None):
        if not math.isfinite(roof_tilt_deg) or not 0 <= roof_tilt_deg <= 90:
            raise ValueError("Roof tilt must be between 0 and 90.")
        if not math.isfinite(roof_azimuth_deg) or not 0 <= roof_azimuth_deg < 360:
            raise ValueError("Roof azimuth must be between 0 and less than 360.")

        self.catalog = catalog or default_catalog()
        self.weather = weather or default_weather()

        self.panel = self.catalog.panels[panel]
        self.inverter = self.catalog.inverters[inverter_key or self.catalog.micro_pairing[panel]]
        target_w = float(self.catalog.fleet["target_dc_kw_per_home"]) * 1000.0
        self.panel_count = panel_count or int(round(target_w / self.panel.pmax_w))
        self.roof_tilt_deg = roof_tilt_deg
        self.roof_azimuth_deg = roof_azimuth_deg

        micro = self.inverter.kind == "micro"
        self.roofs = RoofArrays(
            tilt=np.array([roof_tilt_deg], dtype=float),
            azimuth=np.array([roof_azimuth_deg], dtype=float),
            panels=np.array([self.panel_count], dtype=float),
            pdc0_w=np.array([self.panel_count * self.panel.pmax_w]),
            gamma=np.array([self.panel.gamma_pmax]),
            noct=np.array([self.panel.noct_c]),
            efficiency=np.array([self.panel.efficiency]),
            low_light_k=np.array([self.panel.low_light_k]),
            lid=np.array([self.panel.lid]),
            install_year=np.array([install_year], dtype=float),
            is_micro=np.array([micro]),
            ac_w=np.array([self.inverter.ac_w]),
            inverter_eta=np.array([self.inverter.efficiency]),
        )

    @property
    def dc_capacity_kw(self):
        return self.panel_count * self.panel.pmax_w / 1000.0

    @property
    def ac_limit_kw(self):
        return float(self.roofs.ac_limit_w[0]) / 1000.0

    def calculate(self, timestamp, cloud_cover_percent=0.0, air_temperature_c=None, wind_speed_m_s=None):
        timestamp = pd.Timestamp(timestamp)
        if timestamp.tzinfo is None:
            raise ValueError("Timestamp must include a timezone.")
        if not math.isfinite(cloud_cover_percent) or not 0 <= cloud_cover_percent <= 100:
            raise ValueError("Cloud cover must be between 0 and 100.")
        if air_temperature_c is not None and not math.isfinite(air_temperature_c):
            raise ValueError("Air temperature must be finite.")
        if wind_speed_m_s is not None and (not math.isfinite(wind_speed_m_s) or wind_speed_m_s < 0):
            raise ValueError("Wind speed must be finite and nonnegative.")

        now = self.weather.now(timestamp.to_pydatetime().astimezone(timezone.utc), cloud_cover_percent,
                               **({} if air_temperature_c is None else {"air_temperature_c": air_temperature_c}),
                               **({} if wind_speed_m_s is None else {"wind_speed_m_s": wind_speed_m_s}))
        result = roof_power(self.roofs, now, self.catalog.settings, air_temperature_c, wind_speed_m_s)

        return {
            "solar_elevation_deg": now.sun.elevation,
            "solar_azimuth_deg": now.sun.azimuth,
            "ghi_w_m2": now.ghi,
            "poa_irradiance_w_m2": float(result["poa"][0]),
            "cell_temperature_c": float(result["cell_temp"][0]),
            "air_temperature_c": now.air_temperature_c if air_temperature_c is None else air_temperature_c,
            "dc_power_kw": float(result["dc_w"][0]) / 1000.0,
            "ac_power_kw": float(result["ac_w"][0]) / 1000.0,
            "ac_limit_kw": self.ac_limit_kw,
        }


# ======================================================================
# The whole town
# ======================================================================

@dataclass(frozen=True)
class FleetOutput:
    when_utc: datetime
    total_ac_kw: float
    total_dc_kw: float
    clipped_kw: float
    mean_poa_w_m2: float
    tile_ac_kw: dict           # tile id -> kW
    tile_cell_temp_c: dict     # tile id -> average cell temperature
    home_ac_kw: np.ndarray     # every home, kW


class RooftopSolarFleet:
    """Every rooftop system in town, built from dream_city/settings/solar.yaml.

    Each home gets its own panel brand, inverter type, roof direction, roof
    pitch and install year, drawn from the real US shares in the config with
    a fixed seed. So the town is realistic, varied, and the same every run.
    """

    def __init__(self, house_tiles, catalog=None, dc_kw_per_home=None):
        """dc_kw_per_home: one panel size per tile (kW DC per home), or None for
        dream_city/settings/solar.yaml's target_dc_kw_per_home on every roof."""
        self.catalog = catalog or default_catalog()
        fleet = self.catalog.fleet
        rng = np.random.default_rng(int(fleet["seed"]))

        self.tile_ids = [tile.id for tile in house_tiles]
        homes_per_tile = [int(tile.homes) for tile in house_tiles]
        self.tile_index = np.repeat(np.arange(len(house_tiles)), homes_per_tile)
        n = int(sum(homes_per_tile))
        self.homes = n

        # --- Panels -----------------------------------------------------
        panel_keys = list(fleet["panel_shares"])
        panel_p = self._probabilities(fleet["panel_shares"], panel_keys)
        self.panel_key = np.array(panel_keys)[rng.choice(len(panel_keys), size=n, p=panel_p)]
        panels = [self.catalog.panels[key] for key in self.panel_key]

        if dc_kw_per_home is None:
            target_w = np.full(n, float(fleet["target_dc_kw_per_home"]) * 1000.0)
        else:
            per_tile = np.asarray(dc_kw_per_home, dtype=float)
            if per_tile.shape != (len(house_tiles),):
                raise ValueError(f"{per_tile.size} panel sizes for {len(house_tiles)} tiles")
            target_w = per_tile[self.tile_index] * 1000.0
        # Whole panels: as many as get closest to the target size.
        count = np.array([round(w / p.pmax_w) for w, p in zip(target_w, panels)], dtype=float)

        # --- Roof direction and pitch -----------------------------------
        groups = list(fleet["orientation"])
        group_p = self._probabilities({g: fleet["orientation"][g]["share"] for g in groups}, groups)
        self.orientation = np.array(groups)[rng.choice(len(groups), size=n, p=group_p)]
        low = np.array([fleet["orientation"][g]["azimuth"][0] for g in self.orientation], dtype=float)
        high = np.array([fleet["orientation"][g]["azimuth"][1] for g in self.orientation], dtype=float)
        azimuth = rng.uniform(low, high) % 360.0

        tilts = [float(t) for t in fleet["tilt_shares"]]
        tilt_p = self._probabilities({t: fleet["tilt_shares"][k] for t, k in zip(tilts, fleet["tilt_shares"])}, tilts)
        tilt = np.array(tilts)[rng.choice(len(tilts), size=n, p=tilt_p)]

        # --- Inverters ----------------------------------------------------
        is_micro = rng.random(n) < float(fleet["microinverter_share"])
        string = self.catalog.inverters[self.catalog.string_inverter]
        inverters = [self.catalog.inverters[self.catalog.micro_pairing[key]] if micro else string
                     for key, micro in zip(self.panel_key, is_micro)]
        self.inverter_key = np.array([inv.key for inv in inverters])

        # --- Install year (drives ageing) --------------------------------
        years = fleet["install_years"]
        ntype = np.array([p.n_type for p in panels])
        lo = np.where(ntype, years["n-type"][0], years["p-type"][0])
        hi = np.where(ntype, years["n-type"][1], years["p-type"][1])
        install_year = rng.integers(lo, hi + 1).astype(float)

        self.roofs = RoofArrays(
            tilt=tilt,
            azimuth=azimuth,
            panels=count,
            pdc0_w=count * np.array([p.pmax_w for p in panels]),
            gamma=np.array([p.gamma_pmax for p in panels]),
            noct=np.array([p.noct_c for p in panels]),
            efficiency=np.array([p.efficiency for p in panels]),
            low_light_k=np.array([p.low_light_k for p in panels]),
            lid=np.array([p.lid for p in panels]),
            install_year=install_year,
            is_micro=is_micro,
            ac_w=np.array([inv.ac_w for inv in inverters], dtype=float),
            inverter_eta=np.array([inv.efficiency for inv in inverters], dtype=float),
        )

    @staticmethod
    def _probabilities(shares, keys):
        p = np.array([float(shares[k]) for k in keys])
        if np.any(p < 0) or not math.isclose(p.sum(), 1.0, abs_tol=1e-6):
            raise ValueError(f"shares must be >= 0 and add up to 1, got {p.sum():.4f}")
        return p / p.sum()

    @classmethod
    def from_city(cls, city, catalog=None, dc_kw_per_home=None):
        return cls(city.house_tiles, catalog, dc_kw_per_home)

    @property
    def dc_capacity_kw(self):
        return float(self.roofs.pdc0_w.sum()) / 1000.0

    def update(self, weather, air_temperature_c=None, wind_speed_m_s=None, tile_beam=None, snow_cover=None):
        """Power from every roof at the weather's moment.

        With live Conditions, pass tile_beam (one 0..1 value per house tile, in
        self.tile_ids order) for passing cloud shadows; snow, dirt and snowy
        ground are read from the Conditions.
        snow_cover: the share of the panels under snow (0..1) for an hour of the
        engine (a what-if's snow); None = no snow on the panels.
        """
        extra = {}
        if hasattr(weather, "panel_snow"):            # live Conditions
            extra = {"soiling": weather.soiling, "albedo": weather.albedo,
                     "snow_cover": weather.panel_snow}
            if tile_beam is not None:
                extra["beam_factor"] = np.asarray(tile_beam, dtype=float)[self.tile_index]
        if snow_cover is not None:
            extra["snow_cover"] = float(snow_cover)

        result = roof_power(self.roofs, weather, self.catalog.settings,
                            air_temperature_c, wind_speed_m_s, **extra)

        ac_kw = result["ac_w"] / 1000.0
        tiles = len(self.tile_ids)
        tile_ac = np.bincount(self.tile_index, weights=ac_kw, minlength=tiles)
        tile_temp = (np.bincount(self.tile_index, weights=result["cell_temp"], minlength=tiles)
                     / np.maximum(np.bincount(self.tile_index, minlength=tiles), 1))

        return FleetOutput(
            when_utc=weather.when_utc,
            total_ac_kw=float(ac_kw.sum()),
            total_dc_kw=float(result["dc_w"].sum()) / 1000.0,
            clipped_kw=float(result["clipped_w"].sum()) / 1000.0,
            mean_poa_w_m2=float(result["poa"].mean()),
            tile_ac_kw=dict(zip(self.tile_ids, tile_ac.tolist())),
            tile_cell_temp_c=dict(zip(self.tile_ids, tile_temp.tolist())),
            home_ac_kw=ac_kw,
        )

    def tile_summary(self, tile_id):
        """What is on one tile's roofs: panel brands, roof directions, inverters."""
        mask = self.tile_index == self.tile_ids.index(tile_id)
        homes = int(mask.sum())

        def shares(values):
            keys, counts = np.unique(values[mask], return_counts=True)
            order = np.argsort(-counts)
            return [(str(keys[i]), counts[i] / homes) for i in order]

        return {
            "homes": homes,
            "dc_kw": float(self.roofs.pdc0_w[mask].sum()) / 1000.0,
            "panels": [(self.catalog.panels[k], s) for k, s in shares(self.panel_key)],
            "orientation": shares(self.orientation),
            "micro_share": float(self.roofs.is_micro[mask].mean()),
        }


# ======================================================================
# One measured hour (the Dream City dataset) as the chain's input
# ======================================================================

@dataclass(frozen=True)
class HourWeather:
    """What roof_power() needs for one hour of measured weather."""
    when_utc: datetime
    local: datetime
    sun: SunPosition
    ghi: float
    dni: float
    dhi: float
    dni_extra: float
    airmass: float
    air_temperature_c: float
    wind_speed_m_s: float


def weather_for_hour(site, hour_start_utc, ghi_w_m2, air_temperature_c, wind_speed_m_s):
    """One measured hour [t, t + 1 h) as the solar chain's input.

    The dataset's sunlight is the AVERAGE over the hour. The sun moves during the
    hour, so we take its position averaged over the part of the hour when it is
    up (12 samples, one in the middle of each 5 minutes): at dawn that is the
    end of the hour, not its middle, when the sun may still be below the horizon.
    The measured GHI is split into beam (DNI) and sky light (DHI) with DISC.
    """
    start = pd.Timestamp(hour_start_utc)
    start = start.tz_localize("UTC") if start.tzinfo is None else start.tz_convert("UTC")
    times = start + pd.to_timedelta(np.arange(2.5, 60, 5), unit="min")
    position = solarposition.get_solarposition(times, site.latitude, site.longitude, altitude=site.elevation_m)
    up = (position["apparent_elevation"] > 0).to_numpy()
    middle = start + pd.Timedelta(minutes=30)
    local = middle.tz_convert(site.zone).to_pydatetime()

    if not up.any() or ghi_w_m2 <= 0.0:
        row = position.iloc[len(position) // 2]
        sun = SunPosition(elevation=float(row["apparent_elevation"]), azimuth=float(row["azimuth"]),
                          zenith=float(row["zenith"]), apparent_zenith=max(float(row["apparent_zenith"]), 90.0))
        return HourWeather(middle.to_pydatetime(), local, sun, 0.0, 0.0, 0.0, 0.0, 40.0,
                           float(air_temperature_c), float(wind_speed_m_s))

    lit = position[up]
    angle = np.radians(lit["azimuth"].to_numpy())
    azimuth = float(np.degrees(np.arctan2(np.sin(angle).mean(), np.cos(angle).mean())) % 360.0)
    apparent_zenith = float(lit["apparent_zenith"].mean())
    sun = SunPosition(elevation=90.0 - apparent_zenith, azimuth=azimuth,
                      zenith=float(lit["zenith"].mean()), apparent_zenith=apparent_zenith)
    pressure = float(atmosphere.alt2pres(site.elevation_m))
    dni, dhi = split_ghi(float(ghi_w_m2), apparent_zenith, local.timetuple().tm_yday, pressure)
    return HourWeather(
        when_utc=middle.to_pydatetime(),
        local=local,
        sun=sun,
        ghi=float(ghi_w_m2), dni=dni, dhi=dhi,
        dni_extra=float(irradiance.get_extra_radiation(middle)),
        airmass=float(atmosphere.get_relative_airmass(apparent_zenith)),
        air_temperature_c=float(air_temperature_c),
        wind_speed_m_s=float(wind_speed_m_s),
    )


# ======================================================================
# Demo: python -m dream_city.solar_panels.rooftop_solar
# ======================================================================

def main():
    roofs = {"East": RoofSolarModel(26.6, 90), "South": RoofSolarModel(26.6, 180),
             "West": RoofSolarModel(26.6, 270)}
    first = roofs["South"]
    print(f"One home: {first.panel_count} x {first.panel.label} "
          f"({first.dc_capacity_kw:.2f} kW DC), {first.inverter.name}")

    for day in ("2024-06-21", "2024-12-21"):
        print(f"\n{day}  AC power per house (kW), clear sky, 25 C air")
        print("Time  | East  | South | West  | air C")
        energy = dict.fromkeys(roofs, 0.0)
        for minute in range(0, 24 * 60, 15):
            t = pd.Timestamp(day, tz=TIMEZONE) + pd.Timedelta(minutes=minute)
            res = {name: roof.calculate(t) for name, roof in roofs.items()}
            for name in roofs:
                energy[name] += res[name]["ac_power_kw"] * 0.25
            if minute % 120 == 0 and 4 * 60 <= minute <= 22 * 60:
                print(f"{t:%H:%M} | {res['East']['ac_power_kw']:5.2f} | {res['South']['ac_power_kw']:5.2f} | "
                      f"{res['West']['ac_power_kw']:5.2f} | {res['South']['air_temperature_c']:5.1f}")
        print("Day   | " + " | ".join(f"{energy[name]:5.1f}" for name in roofs) + " | kWh")


if __name__ == "__main__":
    main()
