"""Day/night lighting rules for the city view (pure maths, no window needed).

Compass on the map: +col = east, +row = south. The "left" wall faces south,
the "right" wall faces east.
"""

import pytest

from dream_city.city_drawing.day_night_lighting import Lighting


def brightness(light, face):
    return sum(light.face_mult[face])


def clear_sun(elevation, azimuth, hour=12.0):
    return Lighting(elevation, azimuth, ghi=800.0, dni=750.0, dhi=120.0, local_hour=hour)


def night(hour=22.0):
    return Lighting(-25.0, 330.0, ghi=0.0, dni=0.0, dhi=0.0, local_hour=hour)


def test_noon_sun_from_the_south_lights_south_walls():
    noon = clear_sun(70, 180)
    assert brightness(noon, "left") > brightness(noon, "right")       # south wall > east wall


def test_morning_sun_from_the_east_lights_east_walls():
    morning = clear_sun(25, 90, hour=8.5)
    assert brightness(morning, "right") > brightness(morning, "left")


def test_roofs_are_brightest_at_noon():
    noon = clear_sun(70, 180)
    assert brightness(noon, "roof") > brightness(noon, "left")


@pytest.mark.parametrize("azimuth, direction", [
    (180, "north"),   # noon sun in the south -> shadows point north (-row)
    (90, "west"),     # morning sun in the east -> shadows point west (-col)
    (270, "east"),    # evening sun in the west -> shadows point east (+col)
])
def test_shadows_point_away_from_the_sun(azimuth, direction):
    dc, dr = clear_sun(30, azimuth).shadow_per_px
    if direction == "north":
        assert dr < 0 and abs(dc) < 1e-9
    elif direction == "west":
        assert dc < 0 and abs(dr) < 1e-9
    else:
        assert dc > 0 and abs(dr) < 1e-9


def test_low_sun_casts_longer_shadows():
    high = clear_sun(60, 200).shadow_per_px
    low = clear_sun(15, 200).shadow_per_px
    assert abs(low[1]) > 3 * abs(high[1])


def test_no_shadows_at_night_or_under_overcast():
    assert night().shadow_alpha == 0
    overcast = Lighting(50, 180, ghi=200.0, dni=0.0, dhi=200.0, cloud_fraction=1.0)
    assert overcast.shadow_alpha == 0


def test_lights_off_by_day_and_on_in_the_evening():
    assert clear_sun(50, 200, hour=14.0).lights_share("home") == 0.0
    assert night(hour=21.0).lights_share("home") > 0.8
    assert night(hour=3.0).lights_share("home") < 0.15          # most people asleep
    assert night(hour=3.0).lights_share("always") > 0.7         # hospital never closes
    assert night().street_lights_on


def test_lights_switch_off_soon_after_sunrise():
    # 25 min after sunrise: sun 3.5 deg up, ~27 W/m2 = ~3000 lux, bright enough.
    morning = Lighting(3.5, 63, ghi=27.0, dni=150.0, dhi=18.0, local_hour=6.7)
    assert morning.lights_share("home") < 0.1
    assert not morning.street_lights_on


def test_street_lamps_follow_civil_twilight():
    # Photocells switch on below ~30 lux: the sun about 3-4 deg below the horizon.
    assert not Lighting(-2.0, 300, 0, 0, 0).street_lights_on
    assert Lighting(-4.5, 300, 0, 0, 0).street_lights_on


def test_night_is_darker_than_day():
    day, dark = clear_sun(50, 200), night()
    assert brightness(dark, "roof") < 0.4 * brightness(day, "roof")
    assert sum(dark.sky_top) < sum(day.sky_top) / 3
    assert dark.star_alpha > 0.9 and day.star_alpha == 0


def test_a_full_moon_brightens_the_night():
    moonless = Lighting(-30, 0, 0, 0, 0, moon_elevation=-10, moon_illumination=0.0)
    full_moon = Lighting(-30, 0, 0, 0, 0, moon_elevation=60, moon_illumination=1.0)
    assert brightness(full_moon, "roof") > brightness(moonless, "roof")


def test_cache_key_ignores_tiny_changes_but_not_big_ones():
    a = clear_sun(40.0, 200.0)
    assert a.key == clear_sun(40.2, 200.3).key
    assert a.key != clear_sun(45.0, 200.0).key
