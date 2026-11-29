"""Live weather: the weather sliders and how the town's weather evolves.

The base weather comes from the Virtual City Engine (real Houston hours from
the Dream City dataset, or the weather generator). Each of the five sliders
is either AUTO (follow that base weather) or set by hand. Since Stage 7B they
live in the Graphs tab's CONTROLS window and only ever change a what-if copy
of the world (bridge/control_room/what_if.py) and its preview; the real city runs on
AUTO. They run 0..100 (the project brief's spec) and map to real units:

    cloud        0..100 %      cloud cover (share of the sky)
    rain         0..50 mm/h    squared scale, so the light-rain end is easy to set
                               (AMS: light < 2.5, moderate 2.6-7.6, heavy > 7.6 mm/h;
                               violent > 50 mm/h). Hand-set rain stays RAIN (below
                               0 C that is freezing rain)
    snow         0..10 cm/h    squared scale. Snow only where it is cold enough:
                               above 2 C the same water falls as rain
    wind         0..35 m/s     the whole Beaufort scale (hurricane force from 32.7)
    temperature  -10..+45 C    Houston's realistic range (2022-2024: -8.8 to 44.6 C)

What the town feels, each step (see dream_city/settings/city.yaml `weather:` and
dream_city/settings/solar.yaml for every number's source):

    - A rain slider needs clouds: any rain means at least 80 % cloud, and
      steady moderate rain or snow (2.5 mm/h and up) means fully overcast.
    - Below 2 C rain starts turning to snow, all snow at 0 C (50/50 at 1 C).
    - Snow piles up on the ground (10 cm of snow per cm of water) and melts
      by 3 mm of water per degree above freezing per day.
    - Heavy snowfall buries the panels; the snow slides off in sunshine
      (NREL model).
    - A wet day (> 6 mm of rain) washes the panels clean; dirt then builds up
      again after two weeks (Kimber model).
    - Broken clouds drift with the wind; their shadows block the sun's beam.

Engine side: never imports Pygame.
"""

import math
from dataclasses import dataclass, field
from datetime import datetime, timedelta

import yaml

from dream_city.time_and_sky.sun_and_moon import SunEvents, SunPosition
from dream_city.time_and_sky.moving_clouds import CloudField
from dream_city.folders import CITY_SETTINGS, SOLAR_SETTINGS

SLIDERS = ("cloud", "rain", "snow", "wind", "temperature")
SNOW_MAX_CM_H = 10.0          # the snow slider's top: about the heaviest snowfall rates measured (5-10 cm/h)


def clamp(x, lo=0.0, hi=1.0):
    return max(lo, min(hi, x))


# ======================================================================
# Slider <-> real units
# ======================================================================

def cloud_percent(slider):
    return clamp(slider, 0.0, 100.0)


def rain_mm_h(slider):
    return 50.0 * (clamp(slider, 0.0, 100.0) / 100.0) ** 2


def snow_cm_h(slider):
    return SNOW_MAX_CM_H * (clamp(slider, 0.0, 100.0) / 100.0) ** 2


def wind_m_s(slider):
    return 0.35 * clamp(slider, 0.0, 100.0)


TEMPERATURE_RANGE_C = (-10.0, 45.0)


def temperature_c(slider):
    low, high = TEMPERATURE_RANGE_C
    return low + (high - low) * clamp(slider, 0.0, 100.0) / 100.0


def slider_for(name, value):
    """The slider position (0..100) that gives a real value."""
    if name == "cloud":
        return clamp(value, 0.0, 100.0)
    if name == "rain":
        return clamp(100.0 * math.sqrt(max(value, 0.0) / 50.0), 0.0, 100.0)
    if name == "snow":
        return clamp(100.0 * math.sqrt(max(value, 0.0) / SNOW_MAX_CM_H), 0.0, 100.0)
    if name == "wind":
        return clamp(value / 0.35, 0.0, 100.0)
    if name == "temperature":
        low, high = TEMPERATURE_RANGE_C
        return clamp((value - low) / (high - low) * 100.0, 0.0, 100.0)
    raise ValueError(f"unknown slider {name!r}")


# ======================================================================
# Plain-English names
# ======================================================================

def cloud_name(cover_fraction):
    """Meteorologists count cloud in eighths of the sky (oktas)."""
    oktas = round(cover_fraction * 8)
    if oktas == 0:
        return "Clear"
    if oktas <= 2:
        return "Mostly clear"
    if oktas <= 4:
        return "Partly cloudy"
    if oktas <= 7:
        return "Mostly cloudy"
    return "Overcast"


def precipitation_name(rate_mm_h, snow_share=0.0):
    if rate_mm_h < 0.05:
        return "Dry"
    if rate_mm_h <= 2.5:
        strength = "Light"
    elif rate_mm_h <= 7.6:
        strength = "Moderate"
    elif rate_mm_h <= 50.0:
        strength = "Heavy"
    else:
        strength = "Violent"

    if snow_share >= 0.9:
        kind = "snow"
    elif snow_share > 0.1:
        kind = "sleet (rain and snow)"
    else:
        kind = "rain"
    return f"{strength} {kind}"


BEAUFORT = (  # (upper limit m/s, name), WMO
    (0.2, "Calm"), (1.5, "Light air"), (3.3, "Light breeze"), (5.4, "Gentle breeze"),
    (7.9, "Moderate breeze"), (10.7, "Fresh breeze"), (13.8, "Strong breeze"),
    (17.1, "Near gale"), (20.7, "Gale"), (24.4, "Strong gale"), (28.4, "Storm"),
    (32.6, "Violent storm"), (float("inf"), "Hurricane force"),
)


def beaufort(speed_m_s):
    """(Beaufort number, name) for a 10-minute mean wind speed at 10 m."""
    for number, (limit, name) in enumerate(BEAUFORT):
        if speed_m_s <= limit:
            return number, name
    return 12, BEAUFORT[-1][1]


def visibility_km(rain_mm_h, snowfall_cm_h, humidity_pct, settings):
    """How far you can see (km) in this rain, snow and humidity (dream_city/settings/city.yaml
    weather.visibility_km). Extinctions add up (Koschmieder), so 1/V = sum of 1/V."""
    v = settings["visibility_km"]
    humid = clamp((humidity_pct - 60.0) / 40.0)
    inverse = 1.0 / (float(v["dry_air"]) + (float(v["humid_air"]) - float(v["dry_air"])) * humid)
    if rain_mm_h > 0.05:
        a, b = v["rain"]
        inverse += 1.0 / (float(a) * rain_mm_h ** float(b))
    if snowfall_cm_h > 0.05:
        a, b = v["snow"]
        inverse += 1.0 / (float(a) * snowfall_cm_h ** float(b))
    return 1.0 / inverse


# ======================================================================
# The base weather (what AUTO follows)
# ======================================================================

COMPASS_DEGREES = {"N": 0.0, "NE": 45.0, "E": 90.0, "SE": 135.0,
                   "S": 180.0, "SW": 225.0, "W": 270.0, "NW": 315.0}


@dataclass(frozen=True)
class BaseWeather:
    """The weather the engine says it is, before any slider."""
    temp_c: float
    humidity_pct: float
    precip_mm_h: float
    cloud_fraction: float             # 0..1
    wind_m_s: float
    clear_sky_index: float = None     # measured GHI / clear-sky GHI for the hour; None = unknown


class CalmWeather:
    """A fixed, calm, dry, clear 20 C day: the base weather for tests and demos."""

    def __init__(self, temp_c=20.0, humidity_pct=60.0, wind_m_s=2.0):
        self.weather = BaseWeather(temp_c, humidity_pct, 0.0, 0.0, wind_m_s, None)

    def at(self, when_utc):
        return self.weather


def load_weather_settings(path=CITY_SETTINGS):
    """The `weather:` section of dream_city/settings/city.yaml."""
    with open(path, encoding="utf-8") as file:
        return yaml.safe_load(file)["weather"]


def split_precipitation(precip_mm_h, air_c, settings):
    """Rain or snow? One rule for the whole project (dream_city/settings/city.yaml weather:,
    Jennings et al. 2018): all snow at or below 0 C, all rain from 2 C, a straight
    blend between. Returns (snow share 0..1, rain mm/h, snow as water mm/h,
    snowfall cm/h). WHY one function: the drawn weather, the Graphs tab's snow
    line and the what-if must all agree on what falls."""
    cold = float(settings.get("all_snow_below_c", 0.0))
    warm = float(settings.get("all_rain_above_c", 2.0))
    snow_share = clamp((warm - air_c) / (warm - cold)) if precip_mm_h > 0 else 0.0
    rain = precip_mm_h * (1.0 - snow_share)
    snow_water = precip_mm_h * snow_share                       # mm of water per hour
    snowfall_cm_h = snow_water * float(settings.get("snow_to_liquid_ratio", 10)) / 10.0
    return snow_share, rain, snow_water, snowfall_cm_h


# ======================================================================
# The state the user controls, and the conditions they produce
# ======================================================================

@dataclass
class WeatherControls:
    """Slider positions 0..100, or None for AUTO."""
    cloud: float = None
    rain: float = None
    snow: float = None
    wind: float = None
    temperature: float = None

    def set(self, name, value):
        if name not in SLIDERS:
            raise ValueError(f"unknown slider {name!r}")
        setattr(self, name, None if value is None else clamp(float(value), 0.0, 100.0))

    def is_auto(self, name):
        return getattr(self, name) is None

    def reset(self):
        """Every slider back to AUTO (the CONTROLS window's RESET TO REAL VALUES)."""
        for name in SLIDERS:
            setattr(self, name, None)

    @property
    def all_auto(self):
        return all(getattr(self, name) is None for name in SLIDERS)


@dataclass(frozen=True)
class Conditions:
    """The weather right now, as the town experiences it."""
    when_utc: datetime
    local: datetime
    sun: SunPosition
    events: SunEvents

    # Sunlight, town average (W/m2). dni is the average beam; dni_sun is the
    # beam where the sun is NOT behind a cloud.
    ghi: float
    dni: float
    dhi: float
    dni_sun: float
    ghi_clear: float
    dni_extra: float
    airmass: float

    cloud_fraction: float          # effective cover, 0..1 (includes rain's clouds)
    precip_mm_h: float             # water falling, rain + melted-snow equivalent
    snow_share: float              # 0 = all rain, 1 = all snow
    rain_mm_h: float
    snowfall_cm_h: float

    air_temperature_c: float
    humidity_pct: float
    wind_speed_m_s: float          # at 10 m
    wind_from_deg: float           # direction it blows FROM (180 = from the south)

    albedo: float                  # ground reflectance (grass 0.2, snow 0.65)
    ground_snow_cm: float
    ground_snow_cover: float       # 0..1, how white the ground is
    panel_snow: float              # 0..1, share of panel height under snow
    soiling: float                 # fraction of power lost to dirt
    wetness: float                 # 0..1, wet roads after rain

    cloud_offset: tuple            # how far the cloud pattern has drifted (tiles)
    auto: dict = field(default_factory=dict)

    @property
    def day_of_year(self):
        return self.local.timetuple().tm_yday

    @property
    def precip_name(self):
        return precipitation_name(self.precip_mm_h, self.snow_share)

    @property
    def cloud_name(self):
        return cloud_name(self.cloud_fraction)


def _split(ghi, apparent_zenith, day_of_year, pressure):
    """Beam and diffuse from a GHI (dream_city.time_and_sky.sunlight.split_ghi; imported here to avoid a cycle)."""
    from dream_city.time_and_sky.sunlight import split_ghi
    return split_ghi(ghi, apparent_zenith, day_of_year, pressure)


def _load_panel_models(path=SOLAR_SETTINGS):
    with open(path, encoding="utf-8") as file:
        data = yaml.safe_load(file)
    return data["snow_model"], data["soiling_model"], data["losses_percent"]["soiling"] / 100.0


class LiveWeather:
    """Turns the engine's base weather plus the sliders into the conditions right now.

    sky     dream_city.time_and_sky.sunlight.SkyModel: the sun and clear-sky sunlight
    base    anything with .at(when_utc) -> BaseWeather (the engine's replay or
            generated weather); None = CalmWeather

    Call step(time) every frame. It remembers what builds up over time:
    snow on the ground and panels, recent rain, dirt, wet roads, and where
    the drifting clouds are.
    """

    TYPICAL_TILT_DEG = 26.6      # the town's most common roof pitch (6/12)

    def __init__(self, sky, base=None, controls=None, seed=2026, settings=None):
        self.sky = sky
        self.base = base or CalmWeather()
        self.models = settings or load_weather_settings()
        self.controls = controls or WeatherControls()
        self.snow_model, self.soiling_model, self.typical_soiling = _load_panel_models()
        self.clouds = CloudField(feature_tiles=float(self.models.get("cloud_feature_tiles", 9)), seed=seed)
        self.wind_from_by_month = [COMPASS_DEGREES[d] for d in self.models["wind_from_by_month"]]

        self.cloud_offset = [0.0, 0.0]
        self._last = None
        self._reset_build_up()

    # ------------------------------------------------------------------

    def _reset_build_up(self):
        """Forget snow, rain and dirt history (after a jump in time)."""
        self.snow_water_mm = 0.0         # snow on the ground, as water
        self.panel_snow = 0.0
        self.wetness = 0.0
        self.soiling = self.typical_soiling
        self.clean_until = None          # Kimber's 14-day grace period
        self.rain_by_hour = {}           # hour number -> mm, for the last 24 h

    def prime(self, when_utc, snow_cm=0.0, panel_snow=0.0):
        """Start from a given build-up (e.g. 'the morning after a snowstorm')."""
        self._reset_build_up()
        ratio = float(self.models.get("snow_to_liquid_ratio", 10))
        self.snow_water_mm = snow_cm * 10.0 / ratio
        self.panel_snow = clamp(panel_snow)
        self._last = when_utc

    def shade(self, cols, rows, conditions):
        """0 = sunny, 1 = in cloud shadow, at map points."""
        return self.clouds.shade(cols, rows, conditions.cloud_offset, conditions.cloud_fraction)

    def step(self, when_utc):
        sky = self.sky.now(when_utc, 0.0)            # where the sun is, and the clear-sky light
        local = sky.local
        base = self.base.at(when_utc)
        m = self.models

        # How much simulated time passed. A big jump (picking a scenario date)
        # resets what builds up over time, rather than inventing its history.
        hours = 0.0
        if self._last is not None:
            seconds = (when_utc - self._last).total_seconds()
            if seconds < 0 or seconds > 3 * 3600:
                self._reset_build_up()
            else:
                hours = seconds / 3600.0
        self._last = when_utc

        c = self.controls

        # --- Precipitation and cloud: a slider wins, else the engine's weather ---
        air = temperature_c(c.temperature) if c.temperature is not None else base.temp_c
        wind = wind_m_s(c.wind) if c.wind is not None else max(base.wind_m_s, 0.0)
        wind_from = self.wind_from_by_month[local.month - 1]
        ratio = float(m.get("snow_to_liquid_ratio", 10))

        # --- Rain or snow ----------------------------------------------------------
        # No slider: what falls is split by the temperature (all snow <= 0 C, all rain >= 2 C).
        # A rain slider stays rain; a snow slider is snow only where it is cold enough.
        precip = rain_mm_h(c.rain) if c.rain is not None else max(base.precip_mm_h, 0.0)
        snow_share, rain, snow_water, snowfall_cm_h = split_precipitation(precip, air, m)
        if c.rain is not None:
            rain, snow_water = precip, 0.0
        if c.snow is not None:
            water = snow_cm_h(c.snow) * 10.0 / ratio
            share = split_precipitation(1.0, air, m)[0]
            snow_water, rain = water * share, rain + water * (1.0 - share)
        if c.rain is not None or c.snow is not None:
            precip = rain + snow_water
            snow_share = snow_water / precip if precip > 0 else 0.0
            snowfall_cm_h = snow_water * ratio / 10.0

        cover = cloud_percent(c.cloud) / 100.0 if c.cloud is not None else clamp(base.cloud_fraction)
        if (c.rain is not None or c.snow is not None) and precip > 0.0:
            # A hand-set rain or snow needs clouds (real hours already come with their own clouds).
            minimum = float(m.get("min_cloud_when_raining", 0.8))
            overcast = float(m.get("overcast_from_mm_h", 2.5))
            cover = max(cover, minimum + (1.0 - minimum) * min(1.0, precip / overcast))

        # --- Sunlight through broken clouds -----------------------------------------
        # Two states: in a gap the sun's beam gets through; under a cloud only sky
        # light does. With real hours (no cloud or rain slider) the town average
        # follows the MEASURED sunlight: clear sky now x the hour's clear-sky index,
        # split into beam and diffuse with DISC. A cloud or rain slider uses
        # Kasten & Czeplak for the chosen cover instead.
        cos_z = max(math.cos(math.radians(sky.sun.apparent_zenith)), 0.0)
        no_snow_slider = c.snow is None or snow_cm_h(c.snow) < 0.05
        measured = c.cloud is None and c.rain is None and no_snow_slider and base.clear_sky_index is not None
        if sky.ghi_clear <= 0.0:
            dni_sun = dhi = 0.0
        elif measured:
            ghi_target = sky.ghi_clear * clamp(base.clear_sky_index, 0.0, 1.0)
            dni_mean, dhi = _split(ghi_target, sky.sun.apparent_zenith, local.timetuple().tm_yday,
                                   self.sky.pressure)
            dni_sun = 0.0 if cover >= 0.999 else min(sky.dni, dni_mean / max(1.0 - cover, 1e-3))
            dhi = max(ghi_target - (1.0 - cover) * dni_sun * cos_z, 0.0)
        else:
            ghi_target = sky.ghi_clear * (1.0 - 0.75 * cover ** 3.4)          # Kasten & Czeplak
            if cover >= 0.999:
                dni_sun, dhi = 0.0, ghi_target
            else:
                dni_sun = sky.dni
                dhi = max(sky.dhi, ghi_target - (1.0 - cover) * dni_sun * cos_z)
        ghi_mean = dhi + (1.0 - cover) * dni_sun * cos_z
        dni_mean = (1.0 - cover) * dni_sun

        # --- Build-up over time ---------------------------------------------------
        self._update_snow(hours, air, snow_water, snowfall_cm_h, ghi_mean)
        self._update_soiling(hours, when_utc, rain)
        self.wetness = 1.0 if rain > 0.05 else clamp(self.wetness - hours / 2.0)   # dries in ~2 h

        # --- Clouds drift with the wind ------------------------------------------
        if hours > 0:
            speed = float(m.get("cloud_speed_factor", 1.5)) * max(wind, 1.0) / float(m.get("tile_size_m", 100))
            toward = math.radians(wind_from + 180.0)
            # East = +col, north = -row.
            self.cloud_offset[0] += math.sin(toward) * speed * hours * 3600.0
            self.cloud_offset[1] += -math.cos(toward) * speed * hours * 3600.0

        depth_cm = self.snow_water_mm * ratio / 10.0
        cover_ground = clamp(depth_cm / 2.5)               # grass hidden under ~2.5 cm (assumption)

        return Conditions(
            when_utc=when_utc,
            local=local,
            sun=sky.sun,
            events=sky.events,
            ghi=ghi_mean, dni=dni_mean, dhi=dhi, dni_sun=dni_sun,
            ghi_clear=sky.ghi_clear,
            dni_extra=sky.dni_extra,
            airmass=sky.airmass,
            cloud_fraction=cover,
            precip_mm_h=precip,
            snow_share=snow_share,
            rain_mm_h=rain,
            snowfall_cm_h=snowfall_cm_h,
            air_temperature_c=air,
            humidity_pct=float(base.humidity_pct),
            wind_speed_m_s=wind,
            wind_from_deg=wind_from,
            albedo=0.2 + (0.65 - 0.2) * cover_ground,    # pvlib: grass 0.20, snow 0.65
            ground_snow_cm=depth_cm,
            ground_snow_cover=cover_ground,
            panel_snow=self.panel_snow,
            soiling=self.soiling,
            wetness=self.wetness,
            cloud_offset=tuple(self.cloud_offset),
            auto={name: c.is_auto(name) for name in SLIDERS},
        )

    # ------------------------------------------------------------------

    def _update_snow(self, hours, air, snow_water, snowfall_cm_h, ghi):
        if hours <= 0:
            return
        ratio = float(self.models.get("snow_to_liquid_ratio", 10))
        melt = float(self.models.get("snowmelt_mm_per_c_day", 3.0))

        # Ground: add new snow, melt by degree-days.
        self.snow_water_mm += snow_water * hours
        if air > 0:
            self.snow_water_mm = max(0.0, self.snow_water_mm - melt * air * hours / 24.0)
        depth_cm = self.snow_water_mm * ratio / 10.0

        # Panels (NREL, Marion et al. 2013).
        s = self.snow_model
        if snowfall_cm_h > float(s["bury_above_cm_per_h"]) and depth_cm >= float(s["min_ground_depth_cm"]):
            self.panel_snow = 1.0
        elif self.panel_snow > 0:
            if depth_cm < float(s["min_ground_depth_cm"]):
                self.panel_snow = 0.0
            elif air > ghi / float(s["slide_coefficient"]):     # sunlight on the panel ~ GHI
                slide = float(s["slide_per_hour"]) * math.sin(math.radians(self.TYPICAL_TILT_DEG)) * hours
                self.panel_snow = max(0.0, self.panel_snow - slide)

    def _update_soiling(self, hours, when_utc, rain_mm_h):
        if hours <= 0:
            return
        model = self.soiling_model
        hour_now = int(when_utc.timestamp() // 3600)
        self.rain_by_hour[hour_now] = self.rain_by_hour.get(hour_now, 0.0) + rain_mm_h * hours
        for hour in [h for h in self.rain_by_hour if h <= hour_now - 24]:
            del self.rain_by_hour[hour]

        if sum(self.rain_by_hour.values()) > float(model["cleaning_rain_mm"]):
            self.soiling = 0.0
            self.clean_until = when_utc + timedelta(days=float(model["grace_days"]))
        elif self.clean_until is None or when_utc >= self.clean_until:
            self.soiling = min(self.typical_soiling,
                               self.soiling + float(model["loss_per_day"]) * hours / 24.0)
