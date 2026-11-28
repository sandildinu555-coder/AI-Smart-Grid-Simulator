"""The AI data center's power: a physics formula of the outdoor temperature.

The servers (IT) draw their capacity for the year. Everything else is
overhead on top of the IT power:

    cooling = IT / COP(T)      the chillers: worse (more kW) the hotter it is outside
    fans    = 3 % of IT
    losses  = 5 % of IT        UPS and transformers
    other   = 1 % of IT        lights, offices
    total   = IT + cooling + fans + losses + other
    PUE     = total / IT       Power Usage Effectiveness: 1.0 would be no overhead at all

COP (coefficient of performance) = kW of heat moved per kW of electricity.
A chiller pumps heat from the cold chilled water (18 C) to the hot outdoor air.
The ideal (Carnot) COP is T_cold / (T_hot - T_cold) in kelvin, so the bigger
the lift from cold to hot, the more electricity each kW of heat costs. When
the outdoor air (plus the condenser's approach) is no warmer than the chilled
water, the chiller can rest: "free cooling", COP = infinity, cooling = 0 kW.

Why a formula and not the demand model: this is physics we can write down,
with every number in dream_city/settings/city.yaml (data_center:). The demand MLP is only
for human behaviour that has no formula.

Every function works on one number or a NumPy array. Engine side: never imports Pygame.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from dream_city.folders import CITY_SETTINGS
from dream_city.town_map.city_layout import read_city_config

KELVIN = 273.15


@lru_cache(maxsize=4)
def settings(path=CITY_SETTINGS) -> dict:
    """The data_center: section of dream_city/settings/city.yaml (read once).

    Keys: it_capacity_kw_by_year, chiller_target_c, approach_c,
    carnot_fraction, fan_fraction, loss_fraction, other_fraction.
    """
    return dict(read_city_config(path)["data_center"])


def it_capacity_kw(year):
    """The servers' power in a (Houston calendar) year, kW. One year -> float;
    an array of years -> array.

    A year after the last one in the config keeps the last year's capacity
    (LIVE mode runs on the laptop's clock, so 2027 must work without a new
    config line). A year before the first one, or a gap, is still an error:
    the data center didn't exist yet, so there is nothing sensible to return.
    """
    capacity = {int(y): float(kw) for y, kw in settings()["it_capacity_kw_by_year"].items()}
    last = max(capacity)

    def lookup(y):
        y = int(y)
        if y > last:
            return capacity[last]                      # no plan past the last year: hold it
        if y not in capacity:
            raise KeyError(f"no data center capacity for year {y} in dream_city/settings/city.yaml "
                           f"(data_center.it_capacity_kw_by_year has {sorted(capacity)})")
        return capacity[y]

    years = np.asarray(year)
    if years.ndim == 0:
        return lookup(years)
    return np.array([lookup(y) for y in years.ravel()]).reshape(years.shape)


def cooling_cop(temp_c):
    """The chillers' COP at an outdoor temperature (one number or an array).

        T_hot = temp_c + approach_c                   (the air the condenser gets, C)
        if T_hot <= chiller_target_c:                 free cooling -> np.inf
        else:
            Tc_K = chiller_target_c + 273.15          (the cold side, in kelvin)
            COP  = carnot_fraction * Tc_K / (T_hot - chiller_target_c)

    The denominator is a temperature DIFFERENCE, the same in C and K.
    Checks: 21.86 C -> 16.43   44.65 C -> 4.60   13 C and 0 C -> inf
    """
    s = settings()                                               # the data_center: numbers from dream_city/settings/city.yaml
    temp = np.asarray(temp_c, dtype=float)                       # one number or a list -> a NumPy array of floats
    t_hot = temp + s["approach_c"]                               # the outdoor air as the condenser feels it (C)
    lift = t_hot - s["chiller_target_c"]                         # how far the chiller must pump the heat "uphill" (K)
    cold_k = s["chiller_target_c"] + KELVIN                      # the chilled-water side in kelvin
    with np.errstate(divide="ignore", invalid="ignore"):         # the free-cooling hours may divide by 0: no warning
        carnot = s["carnot_fraction"] * cold_k / lift            # a real chiller's COP: a share of the ideal (Carnot) one
    cop = np.where(lift <= 0, np.inf, carnot)                    # no lift needed -> free cooling, COP = infinity
    return float(cop) if cop.ndim == 0 else cop                  # one number in -> one number out


def power_kw(temp_c, it_kw) -> dict:
    """The data center's power at an outdoor temperature for an IT load, in kW.

    Returns it_kw, cooling_kw (0 in free cooling), fans_kw, losses_kw,
    other_kw, total_kw and pue (= total_kw / it_kw). Floats for one number,
    arrays for arrays.
    """
    s = settings()
    temp = np.asarray(temp_c, dtype=float)
    it = np.broadcast_to(np.asarray(it_kw, dtype=float), np.broadcast(temp, np.asarray(it_kw)).shape)
    if (it <= 0).any():
        raise ValueError("it_kw must be positive")
    cop = np.asarray(cooling_cop(temp), dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        cooling = np.where(np.isfinite(cop), it / cop, 0.0)          # free cooling: no chiller power
    fans = s["fan_fraction"] * it
    losses = s["loss_fraction"] * it
    other = s["other_fraction"] * it
    total = it + cooling + fans + losses + other
    parts = {"it_kw": it, "cooling_kw": cooling, "fans_kw": fans, "losses_kw": losses,
             "other_kw": other, "total_kw": total, "pue": total / it}
    if np.ndim(temp_c) == 0 and np.ndim(it_kw) == 0:
        return {name: float(value) for name, value in parts.items()}
    return {name: np.asarray(value, dtype=float) for name, value in parts.items()}
