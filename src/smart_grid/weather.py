"""Weather for the town: air temperature, wind, and sunlight through the sky.

Air temperature and wind
    Real NOAA climate normals for Berea (config/climate.yaml) give each day's
    typical high and low. Parton & Logan's (1981) model turns them into an
    hour-by-hour curve: coldest just before sunrise, warmest mid-afternoon,
    cooling exponentially through the night.

Sunlight
    1. Clear sky: Ineichen-Perez model (used by pvlib and NREL) with the
       Linke turbidity (haziness) climatology for the site's location.
    2. Clouds: Kasten & Czeplak (1980), from 10 years of hourly measurements:
           GHI = GHI_clear * (1 - 0.75 * N**3.4),  N = cloud cover fraction (0..1)
       100 % overcast leaves 25 % of the clear-sky sunlight.
    3. The beam/diffuse split under clouds: Maxwell's DISC model, scaled so a
       clear sky gives exactly the clear-sky beam.

    GHI = global horizontal irradiance (all sunlight on flat ground), W/m2
    DNI = direct normal irradiance (the sun's beam, on a surface facing it)
    DHI = diffuse horizontal irradiance (light from the rest of the sky)
    They satisfy  GHI = DNI * cos(zenith) + DHI.

Engine side: never imports Pygame.
"""

import calendar
import math
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone

import numpy as np
import pandas as pd
import yaml
from pvlib import atmosphere, clearsky, irradiance

from smart_grid.astronomy import SunDay, SunEvents, SunPosition
from smart_grid.site import CONFIG_DIR

CLIMATE_CONFIG = CONFIG_DIR / "climate.yaml"

MPH_TO_M_S = 0.44704


def f_to_c(fahrenheit):
    return (np.asarray(fahrenheit, dtype=float) - 32.0) * 5.0 / 9.0


def _mid_month_days(year=2026):
    """Day-of-year at the middle of each month (where monthly normals apply)."""
    days, start = [], 0
    for month in range(1, 13):
        length = calendar.monthrange(year, month)[1]
        days.append(start + length / 2.0)
        start += length
    return np.array(days)


MID_MONTH = _mid_month_days()


def _monthly_to_daily(values, day_of_year):
    """Interpolate 12 monthly values to one day of the year (wrapping Dec -> Jan)."""
    x = np.concatenate(([MID_MONTH[-1] - 365.0], MID_MONTH, [MID_MONTH[0] + 365.0]))
    y = np.concatenate(([values[-1]], values, [values[0]]))
    return float(np.interp(day_of_year, x, y))


# ======================================================================
# Climate: typical temperature and wind
# ======================================================================

COMPASS_DEGREES = {"N": 0.0, "NE": 45.0, "E": 90.0, "SE": 135.0,
                   "S": 180.0, "SW": 225.0, "W": 270.0, "NW": 315.0}


class Climate:
    def __init__(self, tmax_c, tmin_c, wind_m_s, a=1.86, b=2.20, c=-0.17,
                 wind_from_deg=None, models=None):
        self.tmax_c = np.asarray(tmax_c, dtype=float)
        self.tmin_c = np.asarray(tmin_c, dtype=float)
        self.wind_m_s = np.asarray(wind_m_s, dtype=float)
        self.a, self.b, self.c = a, b, c
        # Direction the wind usually blows FROM, by month (degrees; 180 = from the south).
        self.wind_from_deg = np.asarray(wind_from_deg if wind_from_deg is not None else [180.0] * 12, dtype=float)
        self.models = dict(models or {})   # live-weather settings (config/climate.yaml)

        for name, values in (("tmax", self.tmax_c), ("tmin", self.tmin_c), ("wind", self.wind_m_s)):
            if values.shape != (12,):
                raise ValueError(f"{name} needs 12 monthly values, got {values.shape}")
        if np.any(self.tmin_c > self.tmax_c):
            raise ValueError("a monthly minimum temperature is above the maximum")

    @classmethod
    def from_config(cls, path=CLIMATE_CONFIG):
        with open(path, encoding="utf-8") as file:
            data = yaml.safe_load(file)

        temp, wind, diurnal = data["temperature"], data["wind"], data["diurnal"]
        convert = f_to_c if temp["units"].upper() == "F" else np.asarray
        to_m_s = MPH_TO_M_S if wind["units"] == "mph" else 1.0

        directions = wind.get("direction")
        return cls(
            tmax_c=convert(temp["tmax"]),
            tmin_c=convert(temp["tmin"]),
            wind_m_s=np.asarray(wind["mean"], dtype=float) * to_m_s,
            a=diurnal["a"], b=diurnal["b"], c=diurnal["c"],
            wind_from_deg=[COMPASS_DEGREES[d] for d in directions] if directions else None,
            models=data.get("weather_models"),
        )

    def wind_direction(self, local_date):
        """Most frequent direction the wind blows FROM in this month (degrees)."""
        return float(self.wind_from_deg[local_date.month - 1])

    def daily_extremes(self, local_date):
        """Typical (low, high) air temperature for a calendar day, in deg C."""
        doy = local_date.timetuple().tm_yday
        return (_monthly_to_daily(self.tmin_c, doy), _monthly_to_daily(self.tmax_c, doy))

    def wind_speed(self, local_date):
        """Typical wind speed at 10 m for a calendar day, m/s."""
        return _monthly_to_daily(self.wind_m_s, local_date.timetuple().tm_yday)

    def air_temperature(self, local_dt, sun_hours):
        """Air temperature at a local time, deg C (Parton & Logan 1981).

        sun_hours(date) -> (sunrise, sunset) as decimal local hours.
        Daytime:   T = Tmin + (Tmax - Tmin) * sin(pi * m / (Y + 2a))
                   m = hours since the minimum (sunrise + c), Y = day length.
        Night:     exponential cooling from the sunset temperature down to the
                   next morning's minimum. (We scale the exponential so it meets
                   that minimum exactly, removing a ~1 C jump at dawn that the
                   original equations have.)
        """
        day = local_dt.date()
        hour = local_dt.hour + local_dt.minute / 60.0 + local_dt.second / 3600.0
        sunrise, sunset = sun_hours(day)
        coldest = sunrise + self.c

        if hour < coldest:
            # Still last night: cooling since yesterday's sunset towards today's low.
            yesterday = day - timedelta(days=1)
            y_rise, y_set = sun_hours(yesterday)
            sunset_temp = self._sunset_temperature(yesterday, y_rise, y_set)
            low_today, _ = self.daily_extremes(day)
            return self._night(sunset_temp, low_today, hour + 24.0 - y_set, coldest + 24.0 - y_set)

        if hour <= sunset:
            low, high = self.daily_extremes(day)
            return self._day(low, high, hour - coldest, sunset - sunrise)

        # After today's sunset: cooling towards tomorrow's low.
        tomorrow = day + timedelta(days=1)
        t_rise, _ = sun_hours(tomorrow)
        sunset_temp = self._sunset_temperature(day, sunrise, sunset)
        low_tomorrow, _ = self.daily_extremes(tomorrow)
        return self._night(sunset_temp, low_tomorrow, hour - sunset, t_rise + self.c + 24.0 - sunset)

    # ------------------------------------------------------------------

    def _day(self, low, high, hours_since_min, day_length):
        return low + (high - low) * math.sin(math.pi * hours_since_min / (day_length + 2.0 * self.a))

    def _sunset_temperature(self, day, sunrise, sunset):
        low, high = self.daily_extremes(day)
        return self._day(low, high, sunset - (sunrise + self.c), sunset - sunrise)

    def _night(self, sunset_temp, next_low, hours_since_sunset, night_length):
        decay = math.exp(-self.b * hours_since_sunset / night_length)
        floor = math.exp(-self.b)
        return next_low + (sunset_temp - next_low) * (decay - floor) / (1.0 - floor)


# ======================================================================
# Sunlight: clear sky and clouds
# ======================================================================

class LinkeTurbidity:
    """How hazy the air is (Linke turbidity factor), for every day of the year.

    pvlib ships a world climatology (Remund et al.); reading it takes ~30 ms,
    so we read all 366 days once at start-up.
    """

    def __init__(self, site):
        days = pd.date_range("2024-01-01", periods=366, freq="D", tz="UTC")  # a leap year
        values = clearsky.lookup_linke_turbidity(days, site.latitude, site.longitude)
        self.by_day = values.to_numpy()

    def on(self, local_date):
        return float(self.by_day[local_date.timetuple().tm_yday - 1])


class SkyDay:
    """Clear-sky sunlight for one local day, minute by minute."""

    def __init__(self, site, sun_day, linke_turbidity):
        apparent_zenith = pd.Series(sun_day.apparent_zenith, index=sun_day.times)

        self.airmass_relative = atmosphere.get_relative_airmass(apparent_zenith)
        pressure = atmosphere.alt2pres(site.elevation_m)
        airmass_absolute = atmosphere.get_absolute_airmass(self.airmass_relative, pressure)
        self.dni_extra = irradiance.get_extra_radiation(sun_day.times)

        sky = clearsky.ineichen(apparent_zenith, airmass_absolute, linke_turbidity,
                                altitude=site.elevation_m, dni_extra=self.dni_extra)

        self.ghi = sky["ghi"].fillna(0.0).to_numpy()
        self.dni = sky["dni"].fillna(0.0).to_numpy()
        self.dhi = sky["dhi"].fillna(0.0).to_numpy()
        self.airmass_relative = self.airmass_relative.to_numpy()
        self.dni_extra = self.dni_extra.to_numpy()
        self.linke_turbidity = linke_turbidity


def cloudy_sky(ghi_clear, dni_clear, apparent_zenith, day_of_year, cloud_fraction, pressure):
    """Sunlight under clouds: returns (GHI, DNI, DHI) in W/m2.

    cloud_fraction: 0 = clear, 1 = fully overcast (that's N/8 in oktas).
    """
    if ghi_clear <= 0.0:
        return 0.0, 0.0, 0.0

    n = min(max(cloud_fraction, 0.0), 1.0)
    ghi = ghi_clear * (1.0 - 0.75 * n ** 3.4)          # Kasten & Czeplak (1980)

    if n <= 0.0:
        dni = dni_clear
    else:
        disc = irradiance.disc(np.array([ghi, ghi_clear]), np.array([apparent_zenith] * 2),
                               day_of_year, pressure=pressure)["dni"]
        ratio = disc[0] / disc[1] if disc[1] > 0 else 0.0
        dni = dni_clear * min(1.0, max(0.0, float(ratio)))

    cos_zenith = max(math.cos(math.radians(apparent_zenith)), 0.0)
    dhi = max(ghi - dni * cos_zenith, 0.0)
    return ghi, dni, dhi


# ======================================================================
# The weather right now
# ======================================================================

@dataclass(frozen=True)
class WeatherNow:
    when_utc: datetime
    local: datetime
    sun: SunPosition
    events: SunEvents
    cloud_fraction: float      # 0..1
    ghi: float                 # W/m2 under the current clouds
    dni: float
    dhi: float
    ghi_clear: float           # what a clear sky would give right now
    dni_extra: float           # sunlight above the atmosphere, W/m2
    airmass: float             # relative air mass (path length through air)
    air_temperature_c: float
    wind_speed_m_s: float      # at 10 m

    @property
    def day_of_year(self):
        return self.local.timetuple().tm_yday


class WeatherModel:
    """Typical weather at the site, at any moment, for any cloud cover."""

    def __init__(self, site, climate=None):
        self.site = site
        self.climate = climate or Climate.from_config()
        self.pressure = float(atmosphere.alt2pres(site.elevation_m))
        self.linke = LinkeTurbidity(site)
        self._days = {}      # local date -> (SunDay, SkyDay), a few kept

    def day(self, local_date):
        """The (SunDay, SkyDay) tables for a local date (built once, then cached)."""
        if local_date not in self._days:
            sun_day = SunDay(self.site, local_date)
            sky_day = SkyDay(self.site, sun_day, self.linke.on(local_date))
            self._days[local_date] = (sun_day, sky_day)

            while len(self._days) > 4:                       # keep memory small
                self._days.pop(next(iter(self._days)))
        return self._days[local_date]

    def sun_hours(self, local_date):
        """Sunrise and sunset as decimal local hours (for the temperature curve)."""
        events = self.day(local_date)[0].events

        def hours(moment):
            return moment.hour + moment.minute / 60.0 + moment.second / 3600.0

        return hours(events.sunrise), hours(events.sunset)

    def now(self, when_utc, cloud_cover_percent=0.0):
        if when_utc.tzinfo is None:
            raise ValueError("when_utc must be timezone-aware")

        local = when_utc.astimezone(self.site.zone)
        sun_day, sky_day = self.day(local.date())
        sun = sun_day.position(when_utc)

        s = when_utc.timestamp()
        ghi_clear = float(np.interp(s, sun_day.seconds, sky_day.ghi))
        dni_clear = float(np.interp(s, sun_day.seconds, sky_day.dni))
        dni_extra = float(np.interp(s, sun_day.seconds, sky_day.dni_extra))
        airmass = float(np.interp(s, sun_day.seconds, np.nan_to_num(sky_day.airmass_relative, nan=40.0)))

        cloud = min(max(cloud_cover_percent / 100.0, 0.0), 1.0)
        ghi, dni, dhi = cloudy_sky(ghi_clear, dni_clear, sun.apparent_zenith,
                                   local.timetuple().tm_yday, cloud, self.pressure)

        return WeatherNow(
            when_utc=when_utc,
            local=local,
            sun=sun,
            events=sun_day.events,
            cloud_fraction=cloud,
            ghi=ghi, dni=dni, dhi=dhi,
            ghi_clear=ghi_clear,
            dni_extra=dni_extra,
            airmass=airmass,
            air_temperature_c=self.climate.air_temperature(local, self.sun_hours),
            wind_speed_m_s=self.climate.wind_speed(local.date()),
        )
