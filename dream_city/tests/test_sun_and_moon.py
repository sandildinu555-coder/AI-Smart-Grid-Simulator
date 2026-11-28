"""Sun and Moon for Dream City (Houston), checked against the US Naval Observatory.

Reference data: USNO Astronomical Applications API (aa.usno.navy.mil),
"Sun and Moon Data for One Day" at 29.76 N, 95.37 W (requested 2026-11-23,
tz=-6 with daylight saving), and the USNO moon-phase list for 2026.
USNO rounds times to the nearest minute.
"""

from datetime import date, datetime, timedelta, timezone

import pytest

from dream_city.time_and_sky.sun_and_moon import (
    SunDay,
    compass_point,
    moon_state,
    moon_topocentric,
    sky_phase,
)
from dream_city.time_and_sky.town_location import load_site

SITE = load_site()
CDT = timezone(timedelta(hours=-5))
CST = timezone(timedelta(hours=-6))

# date, zone, civil dawn, sunrise, solar noon, sunset, civil dusk  (USNO, Houston)
USNO_SUN = [
    (date(2026, 6, 21), CDT, "05:54", "06:22", "13:23", "20:25", "20:53"),
    (date(2026, 12, 21), CST, "06:46", "07:13", "12:20", "17:27", "17:53"),
    (date(2026, 3, 20), CDT, "07:01", "07:25", "13:29", "19:33", "19:57"),
    (date(2026, 9, 22), CDT, "06:46", "07:10", "13:14", "19:18", "19:42"),
]

# date, zone, [(event, time)]  (USNO moonrise / moonset, Houston)
USNO_MOON = [
    (date(2026, 6, 21), CDT, [("set", "00:54"), ("rise", "13:17")]),
    (date(2026, 12, 21), CST, [("set", "04:33"), ("rise", "15:02")]),
    (date(2026, 3, 20), CDT, [("rise", "08:12"), ("set", "21:36")]),
    (date(2026, 9, 22), CDT, [("set", "03:09"), ("rise", "17:07")]),
]

# USNO primary phases, Universal Time
USNO_PHASES = [
    ("Full Moon", "2026-01-03 10:03", 180), ("New Moon", "2026-01-18 19:52", 0),
    ("Full Moon", "2026-03-03 11:38", 180), ("First Quarter", "2026-06-21 21:55", 90),
    ("New Moon", "2026-08-12 17:37", 0), ("Full Moon", "2026-08-28 04:18", 180),
    ("Last Quarter", "2026-09-04 07:51", 270), ("Full Moon", "2026-12-24 01:28", 180),
]


def at(day, zone, hhmm):
    hour, minute = map(int, hhmm.split(":"))
    return datetime(day.year, day.month, day.day, hour, minute, tzinfo=zone)


def minutes_apart(a, b):
    return abs((a - b).total_seconds()) / 60.0


# ---------------------------------------------------------------
# The Sun
# ---------------------------------------------------------------

@pytest.mark.parametrize("day, zone, dawn, rise, noon, sunset, dusk", USNO_SUN)
def test_sun_times_match_usno(day, zone, dawn, rise, noon, sunset, dusk):
    events = SunDay(SITE, day).events

    # USNO rounds to the minute (+-0.5 min). Solar noon doesn't depend on the
    # horizon, so 1 minute is the honest tolerance there. Sunrise and sunset do:
    # how much the air bends light at the horizon is an assumption, and NREL's
    # SPA (pvlib, ours) and USNO differ by up to ~1 minute. In Houston our
    # sunsets come out 0.8-1.3 min later than USNO's around 21-22 September
    # (other test dates agree within 0.7 min), so rise/set get 1.5 minutes.
    assert minutes_apart(events.sunrise, at(day, zone, rise)) <= 1.5
    assert minutes_apart(events.solar_noon, at(day, zone, noon)) <= 1.0
    assert minutes_apart(events.sunset, at(day, zone, sunset)) <= 1.5
    assert minutes_apart(events.civil_dawn, at(day, zone, dawn)) <= 1.5
    assert minutes_apart(events.civil_dusk, at(day, zone, dusk)) <= 1.5


@pytest.mark.parametrize("day, expected", [
    # Hand calculation: elevation at solar noon = 90 - latitude + declination.
    (date(2026, 6, 21), 90 - 29.76 + 23.44),      # 83.68 deg (summer solstice)
    (date(2026, 12, 21), 90 - 29.76 - 23.44),     # 36.80 deg (winter solstice)
])
def test_noon_sun_height_matches_hand_calculation(day, expected):
    sun_day = SunDay(SITE, day)
    noon = sun_day.position(sun_day.events.solar_noon.astimezone(timezone.utc))

    # +0.05 deg allowance for refraction (the air lifts the sun slightly).
    assert noon.elevation == pytest.approx(expected, abs=0.1)
    assert noon.azimuth == pytest.approx(180.0, abs=0.5)       # due south


def test_sun_rises_north_of_east_in_summer_and_south_of_east_in_winter():
    summer = SunDay(SITE, date(2026, 6, 21))
    winter = SunDay(SITE, date(2026, 12, 21))

    summer_rise = summer.position(summer.events.sunrise.astimezone(timezone.utc))
    winter_rise = winter.position(winter.events.sunrise.astimezone(timezone.utc))

    assert 55 < summer_rise.azimuth < 65       # north-east
    assert 115 < winter_rise.azimuth < 125     # south-east


def test_sun_is_below_the_horizon_at_midnight():
    sun_day = SunDay(SITE, date(2026, 6, 21))
    midnight = datetime(2026, 6, 21, 0, 30, tzinfo=CDT).astimezone(timezone.utc)
    assert sun_day.position(midnight).elevation < -18      # astronomical night


# ---------------------------------------------------------------
# The Moon
# ---------------------------------------------------------------

@pytest.mark.parametrize("name, when, elongation", USNO_PHASES)
def test_moon_phases_match_usno(name, when, elongation):
    moon = moon_state(datetime.fromisoformat(when).replace(tzinfo=timezone.utc), SITE)

    difference = (moon.elongation - elongation + 180.0) % 360.0 - 180.0
    assert abs(difference) < 0.5
    assert moon.phase_name == name

    expected_lit = {0: 0.0, 90: 0.5, 180: 1.0, 270: 0.5}[elongation]
    assert moon.illumination == pytest.approx(expected_lit, abs=0.01)


def moon_events(day, zone):
    """Moonrise/moonset found minute by minute, the way USNO defines them:
    the top edge of the Moon on the horizon, with 34' of refraction."""
    start = datetime(day.year, day.month, day.day, tzinfo=zone)
    events, previous = [], None

    for minute in range(24 * 60 + 1):
        moment = start + timedelta(minutes=minute)
        elevation, _, parallax, *_ = moon_topocentric(moment.astimezone(timezone.utc), SITE)
        height = elevation + 34 / 60 + 0.2725 * parallax

        if previous is not None and (previous[1] < 0) != (height < 0):
            fraction = previous[1] / (previous[1] - height)
            events.append(("rise" if height > 0 else "set", previous[0] + timedelta(minutes=fraction)))
        previous = (moment, height)

    return events


@pytest.mark.parametrize("day, zone, expected", USNO_MOON)
def test_moonrise_and_moonset_match_usno(day, zone, expected):
    events = moon_events(day, zone)

    assert [kind for kind, _ in events] == [kind for kind, _ in expected]
    for (_, ours), (_, theirs) in zip(events, expected):
        assert minutes_apart(ours, at(day, zone, theirs)) <= 3.0


def test_waxing_moon_is_east_of_the_sun():
    first_quarter = moon_state(datetime(2026, 6, 21, 21, 55, tzinfo=timezone.utc), SITE)
    last_quarter = moon_state(datetime(2026, 9, 4, 7, 51, tzinfo=timezone.utc), SITE)

    assert first_quarter.waxing
    assert not last_quarter.waxing


# ---------------------------------------------------------------
# Names
# ---------------------------------------------------------------

@pytest.mark.parametrize("elevation, name", [
    (30, "Daylight"), (3, "Golden hour"), (-3, "Civil twilight"),
    (-9, "Nautical twilight"), (-15, "Astronomical twilight"), (-40, "Night"),
])
def test_sky_phase_names(elevation, name):
    assert sky_phase(elevation) == name


@pytest.mark.parametrize("azimuth, point", [(0, "N"), (90, "E"), (135, "SE"), (180, "S"), (290, "W"), (350, "N")])
def test_compass_points(azimuth, point):
    assert compass_point(azimuth) == point
