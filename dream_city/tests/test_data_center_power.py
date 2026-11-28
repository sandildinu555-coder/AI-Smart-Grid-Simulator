"""The data center's power: the formula, the dataset column built from it, and the engine."""

import numpy as np
import pandas as pd
import pytest

from dream_city.electricity_use import data_center_power
from dream_city.electricity_use.data_center_power import cooling_cop, it_capacity_kw, power_kw
from dream_city.electricity_use.electricity_demand_mlp import TARGETS
from dream_city.city_engine import DATASET_CSV

needs_dataset = pytest.mark.skipif(not DATASET_CSV.exists(),
                                   reason="build the dataset first: python dream_city/data_to_train_the_city/build_dataset.py")


# ---------------------------------------------------------------- the formula

def test_free_cooling_leaves_only_the_fixed_overheads():
    for temp in (0.0, 13.0):                         # 13 + 5 = 18 C: exactly the chilled-water target
        result = power_kw(temp, 10_000)
        assert cooling_cop(temp) == np.inf
        assert result["cooling_kw"] == 0.0
        assert result["pue"] == pytest.approx(1.09, abs=1e-12)      # 1 + 3 % fans + 5 % losses + 1 % other


def test_the_hottest_hour_in_the_data():
    result = power_kw(44.65, 10_000)
    assert result["total_kw"] == pytest.approx(13_074, abs=10)
    assert result["pue"] == pytest.approx(1.31, abs=0.01)


def test_the_first_row_by_hand():
    # 21.86 C: COP = 0.5 x 291.15 / (26.86 - 18) = 16.43, cooling = 10,000 / 16.43 = 609 kW
    assert cooling_cop(21.86) == pytest.approx(16.4306, abs=1e-4)
    assert power_kw(21.86, 10_000)["total_kw"] == pytest.approx(11_508.62, abs=0.01)


def test_pue_never_falls_as_it_gets_hotter():
    temps = np.arange(-10.0, 50.01, 0.05)
    pue = power_kw(temps, 10_000)["pue"]
    assert (np.diff(pue) >= 0).all()
    assert pue[0] == pytest.approx(1.09) and pue[-1] > 1.3


def test_one_number_in_one_number_out_and_arrays_stay_arrays():
    assert isinstance(cooling_cop(30.0), float)
    cop = cooling_cop([10, 21.86, 44.65])
    assert cop.shape == (3,) and cop[0] == np.inf
    np.testing.assert_allclose(cop[1:], [16.43, 4.60], atol=0.01)
    result = power_kw(np.array([0.0, 30.0]), np.array([10_000.0, 20_000.0]))
    assert result["total_kw"].shape == (2,) and isinstance(power_kw(30.0, 10_000)["total_kw"], float)


def test_the_parts_add_up_to_the_total():
    r = power_kw(35.0, 15_000)
    assert r["total_kw"] == pytest.approx(r["it_kw"] + r["cooling_kw"] + r["fans_kw"] + r["losses_kw"] + r["other_kw"])
    assert r["pue"] == pytest.approx(r["total_kw"] / r["it_kw"])


def test_capacity_by_year_and_a_year_before_the_data_center_is_an_error():
    assert it_capacity_kw(2022) == 10_000 and it_capacity_kw(2024) == 20_000
    np.testing.assert_array_equal(it_capacity_kw(np.array([2023, 2026])), [15_000, 30_000])
    with pytest.raises(KeyError, match="2021"):
        it_capacity_kw(2021)


def test_years_after_the_config_keep_the_last_years_capacity():
    # LIVE mode runs on the laptop's clock: 2027 has no config line, so it holds 2026's.
    assert it_capacity_kw(2027) == it_capacity_kw(2026) == 30_000
    np.testing.assert_array_equal(it_capacity_kw(np.array([2026, 2027, 2031])), [30_000] * 3)


def test_every_number_comes_from_the_config():
    s = data_center_power.settings()
    assert {"chiller_target_c", "approach_c", "carnot_fraction", "fan_fraction",
            "loss_fraction", "other_fraction", "it_capacity_kw_by_year"} <= set(s)


def test_the_data_center_is_not_a_demand_model_target():
    assert "data_center_kw" not in TARGETS
    assert TARGETS == ("per_house_kw", "business_kw")


# ---------------------------------------------------------------- the dataset

@pytest.fixture(scope="module")
def dataset():
    return pd.read_csv(DATASET_CSV)


@needs_dataset
def test_the_dataset_columns_add_up(dataset):
    assert list(dataset.columns[-5:]) == ["houses_kw", "business_kw", "town_kw", "data_center_kw", "total_kw"]
    assert not dataset[["town_kw", "data_center_kw", "total_kw"]].isna().any().any()
    assert (dataset["total_kw"] - dataset["town_kw"] - dataset["data_center_kw"]).abs().max() < 0.011
    assert (dataset["town_kw"] - dataset["houses_kw"] - dataset["business_kw"]).abs().max() < 0.011


@needs_dataset
def test_the_first_row(dataset):
    first = dataset.iloc[0]
    assert first["local_time"].startswith("2022-01-01 00:00") and first["temp_c"] == 21.86
    assert first["data_center_kw"] == pytest.approx(11_508.62, abs=0.01)
    assert first["total_kw"] == pytest.approx(14_731.7, abs=0.5)


@needs_dataset
def test_the_dataset_column_is_the_formula(dataset):
    years = dataset["date"].str[:4].astype(int).to_numpy()
    expected = power_kw(dataset["temp_c"].to_numpy(), it_capacity_kw(years))["total_kw"]
    assert np.abs(dataset["data_center_kw"].to_numpy() - expected).max() < 0.006


# ---------------------------------------------------------------- the engine

@pytest.fixture(scope="module")
def engine():
    from dream_city.city_engine import VirtualCityEngine
    return VirtualCityEngine()


@needs_dataset
def test_replay_gives_the_datasets_data_center(engine):
    for hour in engine.table.index[[0, 4000, 13000, 26303]]:
        state = engine.state_at(hour)
        assert state.data_center_kw == pytest.approx(engine.table.at[hour, "data_center_kw"], abs=0.01)
        assert state.data_center["it_kw"] == it_capacity_kw(hour.tz_convert("America/Chicago").year)
        assert state.total_demand_kw == pytest.approx(state.houses_kw + state.business_kw + state.data_center_kw)


@needs_dataset
def test_the_temperature_slider_moves_the_data_center(engine):
    hour = pd.Timestamp("2024-01-16 13:00", tz="UTC")          # the January 2024 freeze: free cooling
    engine.clear_overrides()
    cold = engine.state_at(hour)
    engine.set_override("temperature", 40.0, since_utc=hour)
    hot = engine.state_at(hour)
    engine.clear_overrides()
    assert cold.data_center["cooling_kw"] == 0.0
    assert hot.data_center_kw > cold.data_center_kw and hot.data_center["pue"] > 1.25
