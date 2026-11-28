"""The city every second: the engine's hourly values as a smooth signal, plus a meter wiggle.

The Virtual City Engine works in hours. The equipment and the brain work in
seconds. Between hours, each area's demand and each house tile's rooftop solar
follows a straight line through the MIDDLES of the hours (an hour's average sits
at its middle), and every meter wiggles by about 1 %, smoothly (an AR(1) wander
over ~30 s; bridge/settings/grid.yaml meters:).

The same rule as bridge/run_stress_tests.py (which does it for a whole
window at once); here it is one second at a time, because the app's clock
and mode can change at any moment.

weather_at(t) gives the hour's weather the same way (straight lines through
the hours' middles, no wiggle), for the Graphs tab's weather row.
World side: the grid brain never imports this file.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

HOUR = pd.Timedelta(hours=1)
HALF_HOUR = pd.Timedelta(minutes=30)
WEATHER = ("temp_c", "cloud_pct", "solar_w_m2", "rain_mm_h", "snow_cm_h", "wind_m_s")   # the engine's names


def city_hour(state) -> tuple[dict, dict]:
    """One engine hour (a CityState) as (demand kW by area, rooftop solar kW by house tile).
    Demand is GROSS: a tile's own solar is separate (its breaker meter shows the net)."""
    demand = {tile: float(kw) for tile, kw in state.tiles["demand_kw"].items()}
    demand.update({name: float(kw) for name, kw in state.facilities_kw.items()})
    demand["data_center"] = float(state.data_center_kw)
    solar = {tile: float(kw) for tile, kw in state.tiles["solar_kw"].items()}
    return demand, solar


class CitySignal:
    """The city at any second.

    engine  a VirtualCityEngine (REPLAY or LIVE; its sliders are respected)
    sheet   bridge/settings/grid.yaml meters: (noise_fraction, noise_time_constant_s, seed)
    """

    def __init__(self, engine, sheet: dict):
        self.engine = engine
        self.sigma = float(sheet["noise_fraction"])
        self.rho = math.exp(-1.0 / float(sheet["noise_time_constant_s"]))
        self.rng = np.random.default_rng(int(sheet["seed"]))
        self._hours = {}                 # (hour, mode, overrides) -> (demand, solar, weather arrays)
        self.areas: list[str] = []
        self.tiles: list[str] = []
        self._noise = None               # the wiggle of every meter now (areas, then tiles)

    def _hour(self, hour: pd.Timestamp) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """One hour's values as arrays (cached; an engine override makes new ones)."""
        key = (hour, self.engine.mode, tuple(sorted(self.engine.overrides.items())))
        if key not in self._hours:
            if len(self._hours) > 48:
                self._hours.clear()
            state = self.engine.state_at(hour)
            demand, solar = city_hour(state)
            if not self.areas:
                self.areas, self.tiles = list(demand), list(solar)
            self._hours[key] = (np.array([demand[a] for a in self.areas]), np.array([solar[t] for t in self.tiles]),
                                np.array([float(state.weather[name]) for name in WEATHER]))
        return self._hours[key]

    def _between(self, t: pd.Timestamp):
        """The two hours whose middles are either side of t, and how far t is from the first."""
        first = (t - HALF_HOUR).floor("h")                      # the hour whose middle is just before t
        weight = (t - first - HALF_HOUR) / HOUR
        return self._hour(first), self._hour(first + HOUR), weight

    def weather_at(self, t_utc) -> dict:
        """The city's weather at second t (no wiggle): temperature (C), clouds (%),
        sunlight (W/m2, the hour's average), rain (mm/h), snow (cm/h), wind (m/s).
        Snow is not in the data: the engine works out what falls as snow at the
        hour's temperature (the project's one rule) or from a what-if's snow."""
        (_, _, w0), (_, _, w1), weight = self._between(pd.Timestamp(t_utc))
        w = dict(zip(WEATHER, (w0 + (w1 - w0) * weight).tolist()))
        return {"temp_c": w["temp_c"], "cloud_pct": w["cloud_pct"], "sunlight": max(w["solar_w_m2"], 0.0),
                "rain_mm_h": max(w["rain_mm_h"], 0.0), "snow_cm_h": max(w["snow_cm_h"], 0.0),
                "wind_m_s": max(w["wind_m_s"], 0.0)}

    def at(self, t_utc, step_s: float = 1.0) -> tuple[dict, dict]:
        """(demand kW by area, rooftop solar kW by house tile) at second t.
        step_s: seconds since the last call (1 for the real grid; the what-if's 30 s
        steps pass 30, so the wiggle wanders as far in one call as in 30 seconds)."""
        (d0, s0, _), (d1, s1, _), weight = self._between(pd.Timestamp(t_utc))
        demand = d0 + (d1 - d0) * weight
        solar = s0 + (s1 - s0) * weight
        # The meters' wiggle: z(k) = rho z(k-1) + sqrt(1 - rho^2) sigma e(k), rho = exp(-step / tau).
        # WHY the same rho object at 1 s: the real grid's numbers must stay exactly as they were.
        rho = self.rho if step_s == 1.0 else self.rho ** step_s
        n = len(demand) + len(solar)
        if self._noise is None or len(self._noise) != n:
            self._noise = self.rng.standard_normal(n) * self.sigma
        else:
            self._noise = rho * self._noise + math.sqrt(1 - rho ** 2) * self.sigma * self.rng.standard_normal(n)
        demand = demand * (1.0 + self._noise[:len(demand)])
        solar = np.maximum(solar * (1.0 + self._noise[len(demand):]), 0.0)
        return dict(zip(self.areas, demand.tolist())), dict(zip(self.tiles, solar.tolist()))
