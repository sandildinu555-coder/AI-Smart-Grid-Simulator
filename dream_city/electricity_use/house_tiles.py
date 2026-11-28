"""House tiles: how the town's house demand is shared between its tiles.

The Dream City dataset gives `houses_kw`, the demand of its 2,000 houses. The
engine's town has its own number of homes: the app's tile layout in
dream_city/settings/city.yaml (20 tiles x 100 homes). So:

    per-house kW(t) = houses_kw(t) / 2,000                  (the dataset's count, fixed)
    town kW(t)      = per-house kW(t) x homes in the town   (the engine's count, config)

With 2,000 homes the town total is exactly houses_kw; "make it 1,000 houses"
halves the town, not the dataset.

Each tile i also gets a fixed, seeded size factor s_i (about 0.8-1.2): some
streets have bigger houses than others. Its share of the town is

    w_i = homes_i x s_i / sum over all tiles j of (homes_j x s_j)

so the shares add up to exactly 1, and tile i uses w_i x town kW(t). Every hour,
the tiles add up to the town total (up to floating-point rounding, ~1e-12 kW).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


def draw_size_factors(n_tiles: int, low: float, high: float, seed: int) -> np.ndarray:
    """One size factor per tile, drawn uniformly between `low` and `high`.

    The seed fixes the draw: same seed, same factors on every run and computer
    (numpy's default_rng always uses the same algorithm, PCG64).
    """
    if n_tiles < 1:
        raise ValueError(f"need at least one tile, got {n_tiles}")
    if not 0 < low <= high:
        raise ValueError(f"need 0 < low <= high, got low={low}, high={high}")
    return np.random.default_rng(seed).uniform(low, high, size=n_tiles)


def normalize_size_factors(raw: np.ndarray, homes: np.ndarray) -> np.ndarray:
    """Each tile's share of the town's house demand.

    raw:    one size factor per tile (about 0.8-1.2)
    homes:  how many homes each tile has (same order as raw)

    Returns one weight per tile. A tile's weight is proportional to
    homes x size factor, and the weights add up to exactly 1.
    Raises ValueError if any factor or home count is not positive, or if the
    two arrays have different lengths.

    Written by Claude on build night; rewriting it is a drill in docs/walkthrough.md.
    Its tests are in dream_city/tests/test_house_tiles.py.
    """
    raw = np.asarray(raw, dtype=float)
    homes = np.asarray(homes, dtype=float)
    if raw.shape != homes.shape:                 # check first: numpy would silently broadcast a length-1 array
        raise ValueError(f"{raw.size} size factors for {homes.size} tiles")
    if (raw <= 0).any() or (homes <= 0).any():
        raise ValueError("every size factor and home count must be positive")
    units = homes * raw                          # "house units": homes x how big they are
    return units / units.sum()                   # each tile's share; the shares add up to 1


def town_houses_kw(houses_kw: pd.Series, dataset_houses: int, town_homes: int) -> pd.Series:
    """The engine town's total house demand: the dataset's per-house kW x the town's homes."""
    if dataset_houses < 1 or town_homes < 0:
        raise ValueError(f"bad house counts: dataset {dataset_houses}, town {town_homes}")
    return houses_kw / dataset_houses * town_homes


def tile_demand_kw(town_kw: pd.Series, weights: np.ndarray, tile_ids: list[str]) -> pd.DataFrame:
    """One column per tile, one row per hour: that tile's share of the town's house demand.

    np.outer multiplies every hour's total by every tile's weight in one step:
    row t, column i = town_kw[t] x weights[i].
    """
    weights = np.asarray(weights, dtype=float)
    if len(weights) != len(tile_ids):
        raise ValueError(f"{len(weights)} weights for {len(tile_ids)} tiles")
    return pd.DataFrame(np.outer(town_kw.to_numpy(), weights), index=town_kw.index, columns=tile_ids)


# ---------------------------------------------------------------- the town's tiles, from config

@dataclass(frozen=True)
class HouseTiles:
    """The town's house tiles and their fixed, seeded numbers (dream_city/settings/city.yaml).

    ids, homes               the app's tiles (homes_01 ... homes_20) and homes on each
    size_factors, weights    raw size factor per tile, and its normalised share
    panel_kw_per_home        rooftop solar on each tile's roofs, kW DC per home
    """
    ids: list
    homes: np.ndarray
    size_factors: np.ndarray
    weights: np.ndarray
    panel_kw_per_home: np.ndarray

    @property
    def total_homes(self) -> int:
        return int(self.homes.sum())

    def demand_kw(self, town_kw):
        """Each tile's share of the town's house demand (a number, or a Series of hours)."""
        if isinstance(town_kw, pd.Series):
            return tile_demand_kw(town_kw, self.weights, self.ids)
        return dict(zip(self.ids, (float(town_kw) * self.weights).tolist()))


def load_house_tiles(city=None) -> HouseTiles:
    """Build the tiles from dream_city/settings/city.yaml (or an already-loaded City)."""
    from dream_city.town_map.city_layout import load_city, read_city_config   # engine side: no Pygame

    city = city or load_city()
    spec = read_city_config()["house_tiles"]
    tiles = city.house_tiles
    homes = np.array([tile.homes for tile in tiles], dtype=float)
    size = spec["size_factor"]
    panels = spec["panel_kw_per_home"]
    factors = draw_size_factors(len(tiles), size["low"], size["high"], size["seed"])
    return HouseTiles(
        ids=[tile.id for tile in tiles],
        homes=homes,
        size_factors=factors,
        weights=normalize_size_factors(factors, homes),
        panel_kw_per_home=draw_size_factors(len(tiles), panels["low"], panels["high"], panels["seed"]),
    )
