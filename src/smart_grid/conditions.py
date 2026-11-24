"""Live weather: the Control Panel sliders and how the town's weather evolves.

The four sliders run 0..100 (the CLAUDE.md spec) and map to real units:

    cloud        0..100 %      cloud cover (share of the sky)
    rain         0..50 mm/h    squared scale, so the light-rain end is easy to set
                               (AMS: light < 2.5, moderate 2.6-7.6, heavy > 7.6 mm/h;
                               violent > 50 mm/h)
    wind         0..35 m/s     the whole Beaufort scale (hurricane force from 32.7)
    temperature  -20..+40 C    Kentucky's realistic range

Each slider is either AUTO (follow Berea's typical weather) or set by hand.
AUTO cloud and rain mean "clear and dry" until the random weather generator
arrives in Phase 2.

What the town feels, each step (see config/climate.yaml and solar.yaml for
every number's source):

    - Rain needs clouds: any rain means at least 80 % cloud, and steady
      moderate rain or snow (2.5 mm/h and up) means fully overcast.
    - Below 2 C rain starts turning to snow, all snow at 0 C (50/50 at 1 C).
    - Snow piles up on the ground (11 cm of snow per cm of water) and melts
      by 3 mm of water per degree above freezing per day.
    - Heavy snowfall buries the panels; the snow slides off in sunshine
      (NREL model).
    - A wet day (> 6 mm of rain) washes the panels clean; dirt then builds up
      again after two weeks (Kimber model).
    - Clouds shrink the day's temperature swing (when temperature is AUTO).
    - Broken clouds drift with the wind; their shadows block the sun's beam.

Engine side: never imports Pygame.
"""

import math
from dataclasses import dataclass, field
from datetime import datetime, timedelta

import yaml

from smart_grid.astronomy import SunEvents, SunPosition
from smart_grid.clouds import CloudField
from smart_grid.site import CONFIG_DIR

SLIDERS = ("cloud", "rain", "wind", "temperature")


def clamp(x, lo=0.0, hi=1.0):
    return max(lo, min(hi, x))


# ======================================================================
# Slider <-> real units
# ======================================================================

def cloud_percent(slider):
    return clamp(slider, 0.0, 100.0)


def rain_mm_h(slider):
    return 50.0 * (clamp(slider, 0.0, 100.0) / 100.0) ** 2


def wind_m_s(slider):
    return 0.35 * clamp(slider, 0.0, 100.0)


def temperature_c(slider):
    return -20.0 + 0.6 * clamp(slider, 0.0, 100.0)


def slider_for(name, value):
    """The slider position (0..100) that gives a real value."""
    if name == "cloud":
        return clamp(value, 0.0, 100.0)
    if name == "rain":
        return clamp(100.0 * math.sqrt(max(value, 0.0) / 50.0), 0.0, 100.0)
    if name == "wind":
        return clamp(value / 0.35, 0.0, 100.0)
    if name == "temperature":
        return clamp((value + 20.0) / 0.6, 0.0, 100.0)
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


# ======================================================================
# The state the user controls, and the conditions they produce
# ======================================================================

@dataclass
class WeatherControls:
    """Slider positions 0..100, or None for AUTO."""
    cloud: float = None
    rain: float = None
    wind: float = None
    temperature: float = None

    def set(self, name, value):
        if name not in SLIDERS:
            raise ValueError(f"unknown slider {name!r}")
        setattr(self, name, None if value is None else clamp(float(value), 0.0, 100.0))

    def is_auto(self, name):
        return getattr(self, name) is None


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


def _load_panel_models(path=CONFIG_DIR / "solar.yaml"):
    with open(path, encoding="utf-8") as file:
        data = yaml.safe_load(file)
    return data["snow_model"], data["soiling_model"], data["losses_percent"]["soiling"] / 100.0


class LiveWeather:
    """Turns the sliders plus Berea's typical weather into the conditions right now.

    Call step(time) every frame. It remembers what builds up over time:
    snow on the ground and panels, recent rain, dirt, wet roads, and where
    the drifting clouds are.
    """

    TYPICAL_TILT_DEG = 26.6      # the town's most common roof pitch (6/12)

    def __init__(self, weather_model, controls=None, seed=2026):
        self.weather = weather_model
        self.climate = weather_model.climate
        self.models = self.climate.models
        self.controls = controls or WeatherControls()
        self.snow_model, self.soiling_model, self.typical_soiling = _load_panel_models()
        self.clouds = CloudField(feature_tiles=float(self.models.get("cloud_feature_tiles", 9)), seed=seed)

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
        ratio = float(self.models.get("snow_to_liquid_ratio", 11))
        self.snow_water_mm = snow_cm * 10.0 / ratio
        self.panel_snow = clamp(panel_snow)
        self._last = when_utc

    def shade(self, cols, rows, conditions):
        """0 = sunny, 1 = in cloud shadow, at map points."""
        return self.clouds.shade(cols, rows, conditions.cloud_offset, conditions.cloud_fraction)

    def step(self, when_utc):
        typical = self.weather.now(when_utc, 0.0)     # clear-sky sun, typical temperature/wind
        local = typical.local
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

        # --- Precipitation and cloud ----------------------------------------
        precip = rain_mm_h(c.rain) if c.rain is not None else 0.0
        cover = cloud_percent(c.cloud) / 100.0 if c.cloud is not None else 0.0
        if precip > 0.0:
            minimum = float(m.get("min_cloud_when_raining", 0.8))
            overcast = float(m.get("overcast_from_mm_h", 2.5))
            cover = max(cover, minimum + (1.0 - minimum) * min(1.0, precip / overcast))

        # --- Temperature ---------------------------------------------------------
        if c.temperature is not None:
            air = temperature_c(c.temperature)
        else:
            low, high = self.climate.daily_extremes(local.date())
            mean = (low + high) / 2.0
            k = float(m.get("diurnal_range_cloud_effect", 0.25))
            # Clear days swing more than normal, overcast days less (Dai et al. 1999).
            air = mean + (typical.air_temperature_c - mean) * (1.0 + k * (1.0 - 2.0 * cover))

        # --- Wind ------------------------------------------------------------------
        wind = wind_m_s(c.wind) if c.wind is not None else typical.wind_speed_m_s
        wind_from = self.climate.wind_direction(local.date())

        # --- Rain or snow ----------------------------------------------------------
        cold, warm = float(m.get("all_snow_below_c", 0.0)), float(m.get("all_rain_above_c", 2.0))
        snow_share = clamp((warm - air) / (warm - cold)) if precip > 0 else 0.0
        rain = precip * (1.0 - snow_share)
        snow_water = precip * snow_share                       # mm of water per hour
        ratio = float(m.get("snow_to_liquid_ratio", 11))
        snowfall_cm_h = snow_water * ratio / 10.0

        # --- Sunlight through broken clouds -----------------------------------------
        # Two states: in a gap the sun's full clear-sky beam gets through; under a
        # cloud only sky light does. Sky light rises with cloud (light scattered by
        # bright cloud sides). The mix is set so the AVERAGE equals Kasten & Czeplak.
        cos_z = max(math.cos(math.radians(typical.sun.apparent_zenith)), 0.0)
        ghi_mean = typical.ghi_clear * (1.0 - 0.75 * cover ** 3.4)
        if typical.ghi_clear <= 0.0:
            dni_sun = dhi = ghi_mean = 0.0
        elif cover >= 0.999:
            dni_sun, dhi = 0.0, ghi_mean
        else:
            dni_sun = typical.dni
            dhi = max(typical.dhi, ghi_mean - (1.0 - cover) * dni_sun * cos_z)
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
            sun=typical.sun,
            events=typical.events,
            ghi=ghi_mean, dni=dni_mean, dhi=dhi, dni_sun=dni_sun,
            ghi_clear=typical.ghi_clear,
            dni_extra=typical.dni_extra,
            airmass=typical.airmass,
            cloud_fraction=cover,
            precip_mm_h=precip,
            snow_share=snow_share,
            rain_mm_h=rain,
            snowfall_cm_h=snowfall_cm_h,
            air_temperature_c=air,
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
        ratio = float(self.models.get("snow_to_liquid_ratio", 11))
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
