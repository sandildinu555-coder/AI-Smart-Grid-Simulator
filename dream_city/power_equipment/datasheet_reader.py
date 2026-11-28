"""The equipment's datasheets: bridge/settings/grid.yaml as a plain dict (world side)."""

from __future__ import annotations

import math

import yaml

from dream_city.folders import GRID_DATASHEETS


def load_datasheets(path=GRID_DATASHEETS) -> dict:
    """bridge/settings/grid.yaml: grid, nuclear_plant, battery, flywheels, breakers."""
    with open(path, encoding="utf-8") as file:
        return yaml.safe_load(file)


def follow(value: float, target: float, dt: float, time_constant: float) -> float:
    """Move `value` toward `target` like a first-order lag (time constant tau).

        value + (target - value) * (1 - exp(-dt / tau))

    WHY the exponential form instead of value += (target - value) * dt / tau:
    it can never overshoot the target, however big dt is (stable for any step).
    """
    if time_constant <= 0:
        return target
    return value + (target - value) * (1.0 - math.exp(-dt / time_constant))


def clamp(value: float, low: float, high: float) -> float:
    return min(max(value, low), high)
