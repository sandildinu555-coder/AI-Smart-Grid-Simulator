"""Day and night for the city view: how bright each surface is, the sky's
colour, the shadows, and which lights are switched on.

Pure maths (no Pygame), driven by the engine's real sunlight numbers:

    brightness of a surface = sunlight landing on it:
        direct beam  DNI * cos(angle between the sun and the surface)
      + sky light    DHI * (how much sky the surface sees)
      + ground glow  GHI * albedo * (how much ground it sees)
    turned into a screen brightness with a square-root curve (like eyes and
    cameras, which compress bright light). Low sun -> warm orange light;
    shade and twilight -> blue sky light; night -> faint moonlight.

Compass on the map: +col = EAST, +row = SOUTH (north is up-right on screen).
Directions below are (east, north, up) unit vectors.
"""

import math

from dream_city.city_drawing.isometric_math import HALF_HEIGHT, HALF_WIDTH

# Which way each kind of surface faces.
_S = math.sqrt(0.5)
FACES = {
    "roof": (0.0, 0.0, 1.0),       # flat roofs and the ground
    "left": (0.0, -1.0, 0.0),      # walls facing +row = south
    "right": (1.0, 0.0, 0.0),      # walls facing +col = east
    "slope_s": (0.0, -_S, _S),     # pitched roof halves
    "slope_n": (0.0, _S, _S),
    "slope_e": (_S, 0.0, _S),
    "slope_w": (-_S, 0.0, _S),
}

ALBEDO = 0.2                       # grass

SUN_HIGH = (1.00, 0.98, 0.94)      # midday sunlight
SUN_LOW = (1.00, 0.68, 0.42)       # golden hour
SKY_DAY = (0.90, 0.95, 1.05)       # blue sky light in the shade
SKY_TWILIGHT = (0.80, 0.70, 1.02)
NIGHT = (0.50, 0.60, 1.00)         # moonlight / town glow

# Screen pixels of height per tile of height, for this projection (64 x 48 tiles).
PIXELS_PER_TILE_HEIGHT = math.sqrt(2.0 * (HALF_WIDTH ** 2 - HALF_HEIGHT ** 2))

# Share of windows lit by building kind, for each local hour (when it's dark).
HOME_EVENINGS = (0.18, 0.12, 0.08, 0.06, 0.08, 0.25, 0.55, 0.60, 0.40, 0.35, 0.35, 0.35,
                 0.35, 0.35, 0.35, 0.35, 0.40, 0.70, 0.85, 0.90, 0.90, 0.85, 0.65, 0.40)

# Sky colours (top, bottom of the screen) by sun elevation.
SKY_KEYS = (
    (-90.0, (5, 7, 22), (14, 16, 40)),
    (-18.0, (5, 7, 22), (14, 16, 40)),
    (-12.0, (12, 16, 44), (36, 34, 78)),
    (-6.0, (36, 44, 100), (140, 92, 122)),
    (-1.0, (66, 88, 158), (236, 148, 112)),
    (4.0, (98, 138, 200), (248, 192, 140)),
    (12.0, (94, 154, 224), (184, 212, 240)),
    (90.0, (78, 144, 222), (176, 208, 240)),
)
OVERCAST_TOP = (132, 140, 156)
OVERCAST_BOTTOM = (172, 178, 188)


def clamp(x, lo=0.0, hi=1.0):
    return max(lo, min(hi, x))


def smoothstep(edge0, edge1, x):
    """0 below edge0, 1 above edge1, a smooth S-curve between (edges may be reversed)."""
    t = clamp((x - edge0) / (edge1 - edge0))
    return t * t * (3.0 - 2.0 * t)


def lerp(a, b, t):
    return tuple(x + (y - x) * t for x, y in zip(a, b))


def tone(irradiance):
    """Screen brightness (0..~1) of a surface receiving this much light (W/m2).

    A square-root curve, like eyes and cameras that compress bright light.
    """
    if irradiance <= 0:
        return 0.0
    return 0.36 + 0.64 * math.sqrt(min(irradiance, 1100.0) / 1000.0)


def _sky_colours(elevation):
    for (e0, top0, bot0), (e1, top1, bot1) in zip(SKY_KEYS, SKY_KEYS[1:]):
        if e0 <= elevation <= e1:
            t = (elevation - e0) / (e1 - e0)
            return lerp(top0, top1, t), lerp(bot0, bot1, t)
    return SKY_KEYS[-1][1], SKY_KEYS[-1][2]


SNOW = (244, 246, 252)
STORM_SKY_TOP = (66, 72, 86)
STORM_SKY_BOTTOM = (104, 110, 122)


class Lighting:
    def __init__(self, sun_elevation, sun_azimuth, ghi, dni, dhi,
                 moon_elevation=-90.0, moon_illumination=0.0, local_hour=12.0, cloud_fraction=0.0,
                 snow_cover=0.0, panel_snow=0.0, wetness=0.0, storm=0.0, mean_ghi=None):
        # ghi/dni/dhi light the surfaces. On a partly cloudy day pass the light
        # of a SUNNY spot (cloud shadows are drawn on top, per frame) and give
        # the town-average sunlight as mean_ghi, which decides when lights go on.
        self.sun_elevation = sun_elevation
        self.sun_azimuth = sun_azimuth
        self.local_hour = local_hour
        self.cloud = clamp(cloud_fraction)

        # Weather on the ground (from dream_city.weather.live_weather): how white the
        # ground and roofs are, how much snow sits on the panels, how wet the
        # roads are, and how stormy the sky looks (0..1 each).
        self.snow_cover = clamp(snow_cover)
        self.panel_snow = clamp(panel_snow)
        self.wetness = clamp(wetness)
        self.storm = clamp(storm)

        el, az = math.radians(sun_elevation), math.radians(sun_azimuth)
        sun = (math.sin(az) * math.cos(el), math.cos(az) * math.cos(el), math.sin(el))

        # Outdoor light level in lux. Daylight: about 110 lumens per watt of
        # sunlight. Twilight: ~400 lux at sunset falling to ~3.4 lux at the end
        # of civil twilight (sun 6 deg down), i.e. 10x per ~3 deg.
        average = ghi if mean_ghi is None else mean_ghi
        self.outdoor_lux = max(average * 110.0, 400.0 * 10.0 ** (0.343 * min(sun_elevation, 2.0)))

        # Indoor lights come on below ~3000 lux and are all on below ~300.
        # Street lamps have light sensors that switch on below ~30 lux.
        self.darkness = smoothstep(3000.0, 300.0, self.outdoor_lux)
        self.street_lights_on = self.outdoor_lux < 30.0

        # Light floor from the sky after sunset: twilight fades into moonlight.
        moon_glow = moon_illumination * max(0.0, math.sin(math.radians(moon_elevation)))
        self.moon_glow = moon_glow * (1.0 - self.cloud)
        night_level = 0.13 + 0.10 * self.moon_glow
        floor = night_level + (0.48 - night_level) * smoothstep(-12.0, 0.0, sun_elevation)

        ambient_tint = (lerp(NIGHT, SKY_TWILIGHT, smoothstep(-12.0, -3.0, sun_elevation))
                        if sun_elevation < -3.0 else
                        lerp(SKY_TWILIGHT, SKY_DAY, smoothstep(-3.0, 6.0, sun_elevation)))
        sun_tint = lerp(SUN_LOW, SUN_HIGH, smoothstep(2.0, 20.0, sun_elevation))

        self.face_mult = {}
        for face, normal in FACES.items():
            facing = sum(n * s for n, s in zip(normal, sun))
            direct = dni * max(0.0, facing) if sun_elevation > 0 else 0.0
            up = normal[2]
            diffuse = dhi * (1.0 + up) / 2.0 + ghi * ALBEDO * (1.0 - up) / 2.0
            total = direct + diffuse

            level = tone(total)
            if level <= floor:
                level, tint = floor, ambient_tint
            else:
                tint = lerp(ambient_tint, sun_tint, direct / total)
            self.face_mult[face] = tuple(level * c for c in tint)
        self.face_mult["road"] = self.face_mult["roof"]

        # Shadows: the beam's share of the light sets how dark they are.
        # On a partly cloudy day only the sunny gaps have building shadows, so
        # fade them by the share of the sky that is clear.
        beam_share = clamp(dni * max(sun[2], 0.0) / ghi) if ghi > 0 else 0.0
        self.shadow_alpha = int(150 * beam_share * smoothstep(0.5, 8.0, sun_elevation) * (1.0 - self.cloud))
        if self.shadow_alpha > 0:
            length = 1.0 / (PIXELS_PER_TILE_HEIGHT * math.tan(math.radians(max(sun_elevation, 4.0))))
            # Away from the sun. East = +col, north = -row.
            self.shadow_per_px = (-sun[0] / math.hypot(sun[0], sun[1]) * length,
                                  sun[1] / math.hypot(sun[0], sun[1]) * length)
        else:
            self.shadow_per_px = (0.0, 0.0)

        # Sky behind the map, and stars.
        top, bottom = _sky_colours(sun_elevation)
        overcast = self.cloud * smoothstep(-8.0, 6.0, sun_elevation) * 0.85
        dim = 1.0 - 0.75 * smoothstep(-2.0, -14.0, sun_elevation)
        self.sky_top = lerp(top, tuple(c * dim for c in OVERCAST_TOP), overcast)
        self.sky_bottom = lerp(bottom, tuple(c * dim for c in OVERCAST_BOTTOM), overcast)
        # Rain clouds are thick and dark.
        storm_mix = 0.7 * self.storm * smoothstep(-8.0, 6.0, sun_elevation)
        self.sky_top = lerp(self.sky_top, tuple(c * dim for c in STORM_SKY_TOP), storm_mix)
        self.sky_bottom = lerp(self.sky_bottom, tuple(c * dim for c in STORM_SKY_BOTTOM), storm_mix)
        self.star_alpha = smoothstep(-8.0, -16.0, sun_elevation) * (1.0 - self.cloud)

        # Everything that changes the picture, rounded, so the city view only
        # redraws (~30 ms) when the light has changed visibly: the sun moving
        # 1.5 deg up/down or 3 deg sideways, sunlight changing by 40 W/m2...
        self.key = (
            round(sun_elevation / 1.5) if sun_elevation > -20 else -20,
            round(sun_azimuth / 3.0) if sun_elevation > -1 else 0,
            int(ghi // 40), int(dni // 80),
            round(self.darkness, 1),
            self.street_lights_on,
            int(local_hour * 2) if self.darkness > 0 else -1,
            round(self.moon_glow, 1),
            round(self.cloud, 1),
            round(self.snow_cover, 1), round(self.panel_snow, 1),
            round(self.wetness * 4), round(self.storm, 1),
        )

    def surface_colour(self, colour, face, snowy=True):
        """A base colour after weather: snow on anything facing up, wet roads.

        (Lighting is applied separately, by multiplying with face_mult.)
        """
        if snowy and self.snow_cover > 0 and (face in ("roof", "road") or face.startswith("slope")):
            amount = self.snow_cover * (0.55 if face == "road" else 0.92)   # roads get cleared
            colour = lerp(colour, SNOW, amount)
        if face == "road" and self.wetness > 0:
            colour = tuple(c * (1.0 - 0.3 * self.wetness) for c in colour)       # wet asphalt is darker
        return colour

    def lights_share(self, kind):
        """Fraction of windows lit right now for a kind of building."""
        if kind is None or self.darkness <= 0:
            return 0.0

        hour = self.local_hour % 24.0
        if kind == "home":
            i = int(hour)
            schedule = HOME_EVENINGS[i] + (HOME_EVENINGS[(i + 1) % 24] - HOME_EVENINGS[i]) * (hour - i)
        elif kind == "always":            # hospital, police, plant, control room
            schedule = 0.75
        elif kind == "school":
            schedule = 0.8 if 7 <= hour < 17 else 0.05
        elif kind == "office":
            schedule = 0.7 if 8 <= hour < 18 else 0.08
        elif kind == "shop":
            schedule = 0.95 if 9 <= hour < 21 else 0.12
        else:
            schedule = 0.0

        return self.darkness * schedule


def daylight():
    """A fixed clear midday light (handy for tests and previews)."""
    return Lighting(sun_elevation=60.0, sun_azimuth=200.0, ghi=850.0, dni=780.0, dhi=150.0)


def lighting_for(conditions, moon, local_hour):
    """The Lighting for the weather right now (core.conditions.Conditions), as the City
    tab and the CONTROLS window's city view both draw it.

    On a partly cloudy day the city is lit as a SUNNY spot and the moving cloud
    shadows are drawn on top (dream_city/city_drawing/weather_effects.py); otherwise it gets the town's
    average light.
    """
    partly_cloudy = 0.0 < conditions.cloud_fraction < 1.0 and conditions.dni_sun > 0
    if partly_cloudy:
        cos_z = max(math.cos(math.radians(conditions.sun.apparent_zenith)), 0.0)
        surface_dni = conditions.dni_sun
        surface_ghi = conditions.dhi + surface_dni * cos_z
    else:
        surface_dni, surface_ghi = conditions.dni, conditions.ghi
    return Lighting(
        sun_elevation=conditions.sun.elevation,
        sun_azimuth=conditions.sun.azimuth,
        ghi=surface_ghi,
        dni=surface_dni,
        dhi=conditions.dhi,
        mean_ghi=conditions.ghi,
        moon_elevation=moon.elevation,
        moon_illumination=moon.illumination,
        local_hour=local_hour,
        cloud_fraction=conditions.cloud_fraction,
        snow_cover=conditions.ground_snow_cover,
        panel_snow=conditions.panel_snow,
        wetness=conditions.wetness,
        storm=min(1.0, conditions.precip_mm_h / 15.0),
    )
