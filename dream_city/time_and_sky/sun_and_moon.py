"""The Sun and the Moon in the town's sky, at any moment.

SUN: NREL's Solar Position Algorithm (SPA), through pvlib. It is accurate to
about 0.0003 degrees; Houston's sunrise and sunset come out within 30 seconds
of the US Naval Observatory's published times (see dream_city/tests/test_sun_and_moon.py).

MOON: the low-precision formulas of the Astronomical Almanac (accurate to
about 0.3 degrees), corrected for parallax (the Moon is close enough that
where you stand on Earth shifts it by up to 1 degree). Good to a few
minutes for moonrise/moonset, and to well under 1 % for the lit fraction.

Conventions used everywhere in this project:
    elevation  degrees above the horizon (negative = below it)
    azimuth    degrees clockwise from north: 90 east, 180 south, 270 west
    times      timezone-aware datetimes; physics uses UTC, the clock shows local time

Engine side: never imports Pygame.
"""

import math
from dataclasses import dataclass
from datetime import datetime, time, timedelta, timezone

import numpy as np
import pandas as pd
from pvlib import solarposition

# The sun "rises" when its top edge touches the horizon. Refraction lifts it
# by 34 arcminutes and its radius is 16 arcminutes, so that happens when the
# centre is 0.8333 degrees below the geometric horizon.
SUNRISE_ELEVATION = -0.8333

CIVIL_TWILIGHT = -6.0          # enough light to work outdoors
NAUTICAL_TWILIGHT = -12.0      # horizon still visible at sea
ASTRONOMICAL_TWILIGHT = -18.0  # sky fully dark

# Terrestrial Time minus Universal Time in 2026 (seconds). The Moon formulas
# are written in TT; the Earth's rotation (sidereal time) uses UT.
DELTA_T_SECONDS = 69.0

UNIX_EPOCH = pd.Timestamp("1970-01-01", tz="UTC")


def julian_date(when_utc):
    """Days since noon, 1 January 4713 BC (the astronomers' running day count)."""
    return when_utc.timestamp() / 86400.0 + 2440587.5


def sky_phase(sun_elevation):
    """A plain-English name for how bright the sky is."""
    if sun_elevation >= 6:
        return "Daylight"
    if sun_elevation >= SUNRISE_ELEVATION:
        return "Golden hour"
    if sun_elevation >= CIVIL_TWILIGHT:
        return "Civil twilight"
    if sun_elevation >= NAUTICAL_TWILIGHT:
        return "Nautical twilight"
    if sun_elevation >= ASTRONOMICAL_TWILIGHT:
        return "Astronomical twilight"
    return "Night"


def compass_point(azimuth):
    """90 -> 'E', 135 -> 'SE', etc. (8 points)."""
    names = ("N", "NE", "E", "SE", "S", "SW", "W", "NW")
    return names[int(((azimuth % 360) + 22.5) // 45) % 8]


# ======================================================================
# The Sun
# ======================================================================

@dataclass(frozen=True)
class SunPosition:
    elevation: float          # apparent (with refraction), degrees
    azimuth: float            # degrees clockwise from north
    zenith: float             # true zenith angle = 90 - true elevation
    apparent_zenith: float    # 90 - apparent elevation


@dataclass(frozen=True)
class SunEvents:
    """Sunrise, solar noon, sunset and twilights for one day (local times, or None)."""
    sunrise: datetime
    solar_noon: datetime
    sunset: datetime
    civil_dawn: datetime
    civil_dusk: datetime
    nautical_dawn: datetime
    nautical_dusk: datetime
    astronomical_dawn: datetime
    astronomical_dusk: datetime

    @property
    def day_length_hours(self):
        return (self.sunset - self.sunrise).total_seconds() / 3600.0


class SunDay:
    """The Sun's path over one local calendar day, minute by minute.

    Working out the Sun's position for a whole day takes ~10 ms, so the
    simulator does it once per simulated day and then interpolates between
    minutes, which costs microseconds per frame.
    """

    def __init__(self, site, local_date):
        self.site = site
        self.date = local_date

        zone = site.zone
        start = datetime.combine(local_date, time(0), zone)
        end = datetime.combine(local_date + timedelta(days=1), time(0), zone)

        # One sample per minute, in UTC (a daylight-saving day has 23 or 25 hours).
        self.times = pd.date_range(start.astimezone(timezone.utc),
                                   end.astimezone(timezone.utc), freq="1min")
        position = solarposition.get_solarposition(
            self.times, site.latitude, site.longitude, altitude=site.elevation_m)

        self.seconds = (self.times - UNIX_EPOCH).total_seconds().to_numpy()
        self.elevation = position["apparent_elevation"].to_numpy()
        self.zenith = position["zenith"].to_numpy()
        self.apparent_zenith = position["apparent_zenith"].to_numpy()
        # "Unwrap" so the azimuth doesn't jump 359 -> 0 between two samples,
        # which would break interpolation around midnight in summer.
        self.azimuth_unwrapped = np.degrees(
            np.unwrap(np.radians(position["azimuth"].to_numpy())))

        self.events = self._find_events(local_date)

    def position(self, when_utc):
        """Where the Sun is at a moment on this day."""
        s = when_utc.timestamp()
        return SunPosition(
            elevation=float(np.interp(s, self.seconds, self.elevation)),
            azimuth=float(np.interp(s, self.seconds, self.azimuth_unwrapped) % 360.0),
            zenith=float(np.interp(s, self.seconds, self.zenith)),
            apparent_zenith=float(np.interp(s, self.seconds, self.apparent_zenith)),
        )

    def path(self, step_minutes=10):
        """(azimuth, elevation) pairs through the day, for drawing the Sun's arc."""
        idx = slice(None, None, step_minutes)
        return list(zip(self.azimuth_unwrapped[idx] % 360.0, self.elevation[idx]))

    # ------------------------------------------------------------------

    def _find_events(self, local_date):
        zone = self.site.zone
        index = pd.DatetimeIndex([pd.Timestamp(local_date).tz_localize(zone)])
        spa = solarposition.sun_rise_set_transit_spa(
            index, self.site.latitude, self.site.longitude)

        def local(column):
            value = spa[column].iloc[0]
            if pd.isna(value):
                return None
            # Python datetimes stop at microseconds; drop SPA's extra nanoseconds.
            return value.floor("us").to_pydatetime().astimezone(zone)

        return SunEvents(
            sunrise=local("sunrise"),
            solar_noon=local("transit"),
            sunset=local("sunset"),
            civil_dawn=self._crossing(CIVIL_TWILIGHT, rising=True),
            civil_dusk=self._crossing(CIVIL_TWILIGHT, rising=False),
            nautical_dawn=self._crossing(NAUTICAL_TWILIGHT, rising=True),
            nautical_dusk=self._crossing(NAUTICAL_TWILIGHT, rising=False),
            astronomical_dawn=self._crossing(ASTRONOMICAL_TWILIGHT, rising=True),
            astronomical_dusk=self._crossing(ASTRONOMICAL_TWILIGHT, rising=False),
        )

    def _crossing(self, elevation, rising):
        """When the Sun passes an elevation (linear between minutes), or None."""
        above = self.elevation >= elevation
        changes = np.flatnonzero(above[1:] != above[:-1])

        for i in changes:
            if bool(above[i + 1]) == rising:
                e0, e1 = self.elevation[i], self.elevation[i + 1]
                fraction = (elevation - e0) / (e1 - e0)
                seconds = self.seconds[i] + fraction * (self.seconds[i + 1] - self.seconds[i])
                return datetime.fromtimestamp(seconds, tz=timezone.utc).astimezone(self.site.zone)

        return None


# ======================================================================
# The Moon
# ======================================================================

MOON_PHASES = (
    # (from elongation, name). Elongation = how far east of the Sun the Moon
    # is, 0..360 degrees. Primary phases cover +/- 6 degrees (about +/- 12 h).
    (354.0, "New Moon"), (6.0, "Waxing Crescent"), (84.0, "First Quarter"),
    (96.0, "Waxing Gibbous"), (174.0, "Full Moon"), (186.0, "Waning Gibbous"),
    (264.0, "Last Quarter"), (276.0, "Waning Crescent"),
)

EARTH_RADIUS_KM = 6378.14
AU_KM = 149_597_870.7


@dataclass(frozen=True)
class MoonState:
    elevation: float        # apparent, degrees (topocentric, with refraction)
    azimuth: float          # degrees clockwise from north
    illumination: float     # lit fraction of the disc, 0..1
    elongation: float       # degrees east of the Sun, 0..360 (0 new, 180 full)
    waxing: bool            # growing (evening Moon) or shrinking
    phase_name: str
    distance_km: float


def moon_phase_name(elongation):
    e = elongation % 360.0
    if e >= 354.0 or e < 6.0:
        return "New Moon"
    name = "New Moon"
    for start, phase in MOON_PHASES[1:]:
        if e >= start:
            name = phase
    return name


def _sin(deg):
    return math.sin(math.radians(deg))


def _cos(deg):
    return math.cos(math.radians(deg))


def sun_ecliptic_longitude(jd):
    """Sun's apparent ecliptic longitude (deg) and distance (AU). Astronomical
    Almanac low-precision formula, good to 0.01 degree."""
    n = jd - 2451545.0
    mean_longitude = 280.460 + 0.9856474 * n
    g = 357.528 + 0.9856003 * n                      # mean anomaly
    longitude = mean_longitude + 1.915 * _sin(g) + 0.020 * _sin(2 * g)
    distance = 1.00014 - 0.01671 * _cos(g) - 0.00014 * _cos(2 * g)
    return longitude % 360.0, distance


def moon_ecliptic(jd_tt):
    """Moon's geocentric ecliptic longitude, latitude and horizontal parallax
    (all degrees). Astronomical Almanac low-precision formulas: longitude to
    0.3 deg, latitude 0.2 deg, parallax 0.003 deg (1900-2100)."""
    t = (jd_tt - 2451545.0) / 36525.0

    longitude = (218.32 + 481267.881 * t
                 + 6.29 * _sin(135.0 + 477198.87 * t)
                 - 1.27 * _sin(259.3 - 413335.36 * t)
                 + 0.66 * _sin(235.7 + 890534.22 * t)
                 + 0.21 * _sin(269.9 + 954397.74 * t)
                 - 0.19 * _sin(357.5 + 35999.05 * t)
                 - 0.11 * _sin(186.5 + 966404.03 * t))

    latitude = (5.13 * _sin(93.3 + 483202.02 * t)
                + 0.28 * _sin(228.2 + 960400.89 * t)
                - 0.28 * _sin(318.3 + 6003.15 * t)
                - 0.17 * _sin(217.6 - 407332.21 * t))

    parallax = (0.9508
                + 0.0518 * _cos(135.0 + 477198.87 * t)
                + 0.0095 * _cos(259.3 - 413335.36 * t)
                + 0.0078 * _cos(235.7 + 890534.22 * t)
                + 0.0028 * _cos(269.9 + 954397.74 * t))

    return longitude % 360.0, latitude, parallax


def greenwich_sidereal_degrees(jd_ut):
    """Greenwich mean sidereal time in degrees (Meeus, eq. 12.4)."""
    t = (jd_ut - 2451545.0) / 36525.0
    gmst = (280.46061837 + 360.98564736629 * (jd_ut - 2451545.0)
            + 0.000387933 * t * t - t ** 3 / 38710000.0)
    return gmst % 360.0


def refraction_degrees(true_elevation):
    """How much the air lifts a body near the horizon (Saemundsson 1986)."""
    if true_elevation < -1.0:
        return 0.0
    arcmin = 1.02 / math.tan(math.radians(true_elevation + 10.3 / (true_elevation + 5.11)))
    return arcmin / 60.0


def moon_topocentric(when_utc, site):
    """Moon's true (no refraction) elevation and azimuth seen from the site,
    plus its parallax and distance. Separated out so tests can check rise/set."""
    jd_ut = julian_date(when_utc)
    jd_tt = jd_ut + DELTA_T_SECONDS / 86400.0
    longitude, latitude, parallax = moon_ecliptic(jd_tt)

    # Ecliptic -> equatorial direction cosines (obliquity of 2000: 23.439 deg).
    eps = 23.439
    l = _cos(latitude) * _cos(longitude)
    m = _cos(eps) * _cos(latitude) * _sin(longitude) - _sin(eps) * _sin(latitude)
    n = _sin(eps) * _cos(latitude) * _sin(longitude) + _cos(eps) * _sin(latitude)

    # Geocentric position in Earth radii, then shift to the observer (parallax).
    distance_radii = 1.0 / _sin(parallax)
    lst = greenwich_sidereal_degrees(jd_ut) + site.longitude
    phi = site.latitude
    x = distance_radii * l - _cos(phi) * _cos(lst)
    y = distance_radii * m - _cos(phi) * _sin(lst)
    z = distance_radii * n - _sin(phi)
    r = math.sqrt(x * x + y * y + z * z)
    right_ascension = math.degrees(math.atan2(y, x))
    declination = math.degrees(math.asin(z / r))

    # Equatorial -> horizon (hour angle H is measured westward).
    hour_angle = lst - right_ascension
    sin_el = (_sin(phi) * _sin(declination)
              + _cos(phi) * _cos(declination) * _cos(hour_angle))
    elevation = math.degrees(math.asin(max(-1.0, min(1.0, sin_el))))
    azimuth = math.degrees(math.atan2(
        -_cos(declination) * _sin(hour_angle),
        _cos(phi) * _sin(declination) - _sin(phi) * _cos(declination) * _cos(hour_angle),
    )) % 360.0

    return elevation, azimuth, parallax, r * EARTH_RADIUS_KM, longitude, latitude


def moon_state(when_utc, site):
    """Where the Moon is and how much of it is lit, seen from the site."""
    elevation, azimuth, _, distance_km, longitude, latitude = moon_topocentric(when_utc, site)

    sun_longitude, sun_distance_au = sun_ecliptic_longitude(julian_date(when_utc))
    elongation = (longitude - sun_longitude) % 360.0

    # Phase angle i = angle Sun-Moon-Earth; lit fraction k = (1 + cos i) / 2.
    cos_psi = _cos(latitude) * _cos(longitude - sun_longitude)   # Sun-Earth-Moon angle
    psi = math.acos(max(-1.0, min(1.0, cos_psi)))
    sun_km = sun_distance_au * AU_KM
    phase_angle = math.atan2(sun_km * math.sin(psi), distance_km - sun_km * math.cos(psi))
    illumination = (1.0 + math.cos(phase_angle)) / 2.0

    return MoonState(
        elevation=elevation + refraction_degrees(elevation),
        azimuth=azimuth,
        illumination=illumination,
        elongation=elongation,
        waxing=elongation < 180.0,
        phase_name=moon_phase_name(elongation),
        distance_km=distance_km,
    )
