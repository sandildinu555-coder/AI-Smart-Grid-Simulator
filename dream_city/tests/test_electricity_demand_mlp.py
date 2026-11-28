"""The demand model: features without peeking, honest metrics, the hockey stick."""

import numpy as np
import pandas as pd
import pytest

from dream_city.electricity_use.electricity_demand_mlp import (
    BoostedDemand, ProfileBaseline, degrees, mae, make_features, mape, monotonic_constraints, rmse,
)


def weather(hours=400, start="2023-01-01 06:00", seed=0, temp=None):
    """A made-up but plausible hourly weather table."""
    index = pd.date_range(pd.Timestamp(start, tz="UTC"), periods=hours, freq="h")
    rng = np.random.default_rng(seed)
    t = np.arange(hours)
    return pd.DataFrame({
        "temp_c": temp if temp is not None else 18 + 10 * np.sin(2 * np.pi * t / 24) + rng.normal(0, 1, hours),
        "humidity_pct": rng.uniform(40, 90, hours), "precip_mm": np.zeros(hours),
        "cloud_pct": rng.uniform(0, 100, hours), "solar_w_m2": np.clip(800 * np.sin(2 * np.pi * t / 24), 0, None),
        "wind_m_s": rng.uniform(0, 8, hours)}, index=index)


def test_degrees_make_a_flat_comfort_band():
    heat, cool = degrees([10.0, 18.0, 20.0, 22.0, 30.0])
    assert heat.tolist() == [8.0, 0.0, 0.0, 0.0, 0.0]
    assert cool.tolist() == [0.0, 0.0, 0.0, 0.0, 8.0]


def test_history_features_never_look_into_the_future():
    # Change only the LAST hour's temperature: no earlier row's features may move.
    a = weather()
    b = a.copy()
    b.iloc[-1, b.columns.get_loc("temp_c")] += 25.0
    fa, fb = make_features(a), make_features(b)
    pd.testing.assert_frame_equal(fa.iloc[:-1], fb.iloc[:-1])
    assert not fa.iloc[-1].equals(fb.iloc[-1])


def test_time_features_use_houston_local_time():
    f = make_features(weather(hours=1, start="2024-07-04 17:00"))      # 12:00 CDT on Independence Day
    assert f["hour_sin"].iloc[0] == pytest.approx(np.sin(2 * np.pi * 12 / 24), abs=1e-9)
    assert f["is_holiday"].iloc[0] == 1.0


def test_only_degree_features_are_forced_monotonic():
    columns = list(make_features(weather(hours=2)).columns)
    constraints = dict(zip(columns, monotonic_constraints(columns)))
    assert constraints["heat_now"] == constraints["cool_168h"] == 1
    assert constraints["humidity_pct"] == constraints["hour_sin"] == 0


def test_metrics_by_hand():
    actual, predicted = np.array([2.0, 4.0]), np.array([1.0, 5.0])
    assert mae(actual, predicted) == 1.0
    assert rmse(actual, predicted) == 1.0
    assert mape(actual, predicted) == pytest.approx((0.5 + 0.25) / 2 * 100)
    assert rmse([0, 0], [0, 2]) > mae([0, 0], [0, 2])          # RMSE punishes the big miss more


def test_profile_baseline_is_the_training_average():
    w = weather(hours=24 * 14)
    y = pd.DataFrame({"per_house_kw": np.tile(np.arange(24, dtype=float), 14),
                      "business_kw": np.full(24 * 14, 700.0)}, index=w.index)
    predicted = ProfileBaseline().fit(w, y).predict(w)
    assert np.allclose(predicted["per_house_kw"], y["per_house_kw"])          # same hour, same average


def test_boosting_demand_never_falls_as_it_gets_hotter():
    # Demand that really follows cooling degrees: the fitted model must keep it monotonic.
    w = weather(hours=24 * 60, seed=3)
    _, cool = degrees(w["temp_c"])
    y = pd.DataFrame({"per_house_kw": 1.0 + 0.2 * cool + np.random.default_rng(1).normal(0, 0.05, len(w)),
                      "business_kw": 700.0 + 5.0 * cool}, index=w.index)
    model = BoostedDemand(max_iter=100).fit(w, y)
    hot = weather(hours=200, seed=9, temp=np.full(200, 0.0))
    predictions = [model.predict(hot.assign(temp_c=t)).iloc[-1]["per_house_kw"] for t in (24, 28, 32, 36)]
    assert all(b >= a for a, b in zip(predictions, predictions[1:]))
    assert min(predictions) >= 0


def test_the_structured_mlp_is_a_hockey_stick_by_construction(tmp_path):
    from dream_city.electricity_use.electricity_demand_mlp import StructuredMLPDemand, load, save

    w = weather(hours=24 * 30, seed=4)
    heat, cool = degrees(w["temp_c"])
    y = pd.DataFrame({"per_house_kw": 1.0 + 0.1 * heat + 0.2 * cool,
                      "business_kw": 700.0 + 8.0 * cool}, index=w.index)
    model = StructuredMLPDemand(epochs=3).fit(w, y)            # even barely trained...
    sweep = [model.predict(w.assign(temp_c=t)).iloc[-1]["per_house_kw"] for t in (-10, 0, 10, 18, 20, 22, 30, 45)]
    assert min(sweep) >= 0
    assert sweep[0] >= sweep[1] >= sweep[2] >= sweep[3]         # ...colder never means less
    assert sweep[3] == pytest.approx(sweep[4]) == pytest.approx(sweep[5])   # flat comfort band
    assert sweep[5] <= sweep[6] <= sweep[7]                      # ...hotter never means less

    save(model, {"winner": "structured_mlp"}, tmp_path / "model.joblib")   # weights survive a round trip
    again = load(tmp_path / "model.joblib")
    assert np.allclose(again.predict(w)["per_house_kw"], model.predict(w)["per_house_kw"])


def test_a_missing_model_says_how_to_train_it(tmp_path):
    from dream_city.electricity_use.electricity_demand_mlp import load

    with pytest.raises(FileNotFoundError, match="train_electricity_demand_mlp.py"):
        load(tmp_path / "nothing.joblib")
