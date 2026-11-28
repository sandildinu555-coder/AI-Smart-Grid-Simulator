"""Sunlight through the sky over the town, at any moment.

The weather itself (temperature, humidity, rain, cloud cover, measured
sunlight, wind) comes from the Virtual City Engine: real Houston hours from
the Dream City dataset, or the weather generator. This module only does the
sky physics both of them need:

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

import math
from dataclasses import dataclass
from datetime import datetime

import numpy as np
import pandas as pd
from pvlib import atmosphere, clearsky, irradiance

from dream_city.time_and_sky.sun_and_moon import SunDay, SunEvents, SunPosition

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


def split_ghi(ghi, apparent_zenith, day_of_year, pressure):
    """Beam and diffuse from a measured GHI (W/m2): returns (DNI, DHI).

    DISC (Maxwell 1987) estimates the beam from how clear the sky is; the rest
    of the light is diffuse: DHI = GHI - DNI * cos(zenith).
    """
    if ghi <= 0.0 or apparent_zenith >= 90.0:
        return 0.0, 0.0
    dni = float(irradiance.disc(ghi, apparent_zenith, day_of_year, pressure=pressure)["dni"])
    cos_zenith = math.cos(math.radians(apparent_zenith))
    dni = min(max(dni, 0.0), ghi / max(cos_zenith, 1e-6))
    return dni, max(ghi - dni * cos_zenith, 0.0)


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


class SkyModel:
    """The sky over the site: where the sun is and how much sunlight gets through."""

    def __init__(self, site):
        self.site = site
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

    def now(self, when_utc, cloud_cover_percent=0.0, air_temperature_c=25.0, wind_speed_m_s=2.0):
        """The sky at one moment under a given cloud cover.

        Air temperature and wind don't come from the sky: the engine supplies
        them. The defaults (25 C, 2 m/s) are only for tests and the demo.
        """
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
            air_temperature_c=float(air_temperature_c),
            wind_speed_m_s=float(wind_speed_m_s),
        )
