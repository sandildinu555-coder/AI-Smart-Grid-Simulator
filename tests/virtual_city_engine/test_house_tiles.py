"""Tests for smart_grid.virtual_city_engine.house_tiles.

The normalize_size_factors tests check Sandil's function:

    pytest tests/virtual_city_engine/test_house_tiles.py
"""

import numpy as np
import pandas as pd
import pytest

from smart_grid.virtual_city_engine.house_tiles import (
    draw_size_factors, normalize_size_factors, tile_demand_kw, town_houses_kw,
)


# ---------------------------------------------------------------- drawing the factors

def test_the_same_seed_gives_the_same_factors():
    assert np.array_equal(draw_size_factors(20, 0.8, 1.2, seed=7), draw_size_factors(20, 0.8, 1.2, seed=7))


def test_a_different_seed_gives_different_factors():
    assert not np.array_equal(draw_size_factors(20, 0.8, 1.2, seed=7), draw_size_factors(20, 0.8, 1.2, seed=8))


def test_factors_stay_inside_the_range():
    factors = draw_size_factors(1000, 0.8, 1.2, seed=1)
    assert factors.min() >= 0.8 and factors.max() < 1.2


def test_a_bad_range_is_rejected():
    with pytest.raises(ValueError):
        draw_size_factors(20, 1.2, 0.8, seed=1)


# ---------------------------------------------------------------- Sandil's normalize_size_factors

def test_the_weights_add_up_to_one():
    weights = normalize_size_factors(np.array([0.8, 1.2, 1.0]), np.array([100, 100, 100]))
    assert weights.sum() == pytest.approx(1.0, abs=1e-12)


def test_a_weight_is_proportional_to_homes_times_factor():
    # 100 homes each: 90 + 110 + 100 = 300 "house units", so 90/300, 110/300, 100/300.
    weights = normalize_size_factors(np.array([0.9, 1.1, 1.0]), np.array([100, 100, 100]))
    assert weights.tolist() == pytest.approx([0.3, 110 / 300, 100 / 300])


def test_a_tile_with_twice_the_homes_gets_twice_the_weight():
    weights = normalize_size_factors(np.array([1.0, 1.0]), np.array([100, 200]))
    assert weights.tolist() == pytest.approx([1 / 3, 2 / 3])


def test_equal_tiles_get_equal_shares():
    weights = normalize_size_factors(np.full(20, 1.0), np.full(20, 100))
    assert weights.tolist() == pytest.approx([1 / 20] * 20)


@pytest.mark.parametrize("raw, homes", [
    ([1.0, 0.0], [100, 100]),       # a factor of zero
    ([1.0, -0.5], [100, 100]),      # a negative factor
    ([1.0, 1.0], [100, 0]),         # a tile with no homes
    ([1.0, 1.0, 1.0], [100, 100]),  # lengths don't match
])
def test_bad_inputs_are_rejected(raw, homes):
    with pytest.raises(ValueError):
        normalize_size_factors(np.array(raw), np.array(homes))


# ---------------------------------------------------------------- the town and its tiles

def hours(n):
    return pd.date_range(pd.Timestamp("2024-07-01 06:00", tz="UTC"), periods=n, freq="h")


def test_the_town_total_follows_the_number_of_homes():
    houses_kw = pd.Series([2000.0, 4000.0], index=hours(2))     # dataset: 2,000 houses
    assert town_houses_kw(houses_kw, 2000, 2000).tolist() == [2000.0, 4000.0]
    assert town_houses_kw(houses_kw, 2000, 1000).tolist() == [1000.0, 2000.0]   # "make it 1,000 houses"


def test_each_tile_gets_its_weight_times_the_total():
    tiles = tile_demand_kw(pd.Series([100.0, 200.0], index=hours(2)), np.array([0.25, 0.75]), ["a", "b"])
    assert tiles["a"].tolist() == [25.0, 50.0]
    assert tiles["b"].tolist() == [75.0, 150.0]


def test_twenty_seeded_tiles_add_up_to_the_town_every_hour():
    # Uses Sandil's function: the tiles must rebuild the town total, hour by hour.
    town = pd.Series(np.random.default_rng(0).uniform(800, 10_000, size=48), index=hours(48))
    weights = normalize_size_factors(draw_size_factors(20, 0.8, 1.2, seed=2026), np.full(20, 100))
    tiles = tile_demand_kw(town, weights, [f"homes_{i:02d}" for i in range(1, 21)])
    assert np.allclose(tiles.sum(axis=1), town, rtol=0, atol=1e-9)


# ---------------------------------------------------------------- the town's tiles from config/city.yaml

def test_the_town_has_twenty_seeded_tiles_from_config():
    from smart_grid.virtual_city_engine.house_tiles import load_house_tiles

    tiles = load_house_tiles()
    assert len(tiles.ids) == 20 and tiles.total_homes == 2000
    assert tiles.ids[0] == "homes_01"                          # the app's tile ids
    assert 0.8 <= tiles.size_factors.min() and tiles.size_factors.max() <= 1.2
    assert 5.0 <= tiles.panel_kw_per_home.min() and tiles.panel_kw_per_home.max() <= 7.0
    assert tiles.weights.sum() == pytest.approx(1.0, abs=1e-12)
    again = load_house_tiles()                                 # same seed, same city
    assert np.array_equal(tiles.weights, again.weights)
    assert np.array_equal(tiles.panel_kw_per_home, again.panel_kw_per_home)


def test_one_thousand_houses_halves_the_town_but_not_the_shares():
    import copy

    from smart_grid.core.city import city_from_dict, read_city_config
    from smart_grid.virtual_city_engine.house_tiles import load_house_tiles

    config = copy.deepcopy(read_city_config())
    config["house_tiles"]["homes_per_tile"] = 50               # the one-line change
    small = load_house_tiles(city_from_dict(config))
    assert small.total_homes == 1000
    assert np.allclose(small.weights, load_house_tiles().weights)   # equal homes: shares unchanged
