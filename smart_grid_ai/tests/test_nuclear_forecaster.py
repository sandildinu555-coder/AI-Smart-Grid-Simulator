"""Algorithm 1: forecasting tomorrow's nuclear need from what is known at midnight."""

import numpy as np
import pandas as pd
import pytest

from smart_grid_ai.ai_data_loader import load_brain_config
from smart_grid_ai.nuclear_forecaster.nuclear_forecaster import (
    NEED, BoostedForecaster, LSTMForecaster, MLPForecaster, SeasonalNaive, build_samples, forecast_day,
    load_forecaster, make_contestants, save_winner, scorecard, sequences, split_samples, tabular_features,
    target_values, to_level,
)

ZONE = "America/Chicago"
TINY_BOOST = {"learning_rate": 0.1, "max_iter": 200, "max_leaf_nodes": 15, "min_samples_leaf": 10,
              "l2_regularization": 1.0, "n_iter_no_change": 20}
TINY_MLP = {"hidden": [16], "dropout": 0.0, "learning_rate": 0.01, "weight_decay": 0.0, "batch_size": 64,
            "max_epochs": 3, "patience": 2}
TINY_LSTM = {"hidden": 8, "dropout": 0.0, "learning_rate": 0.01, "weight_decay": 0.0, "batch_size": 8,
             "max_epochs": 2, "patience": 2}


@pytest.fixture(scope="module")
def data(fake_brain_data):
    return fake_brain_data(days=40)


@pytest.fixture(scope="module")
def samples(data):
    return build_samples(*data)


# ---------------------------------------------------------------- the samples

def test_one_sample_per_day_after_the_first_week(samples, data):
    log, _ = data
    assert len(samples) == 40 - 7                              # the first 7 days are only history
    first = samples.issue_utc[0]
    assert first == log.index[168]
    assert samples.history[NEED].shape == (33, 168) and samples.actual.shape == (33, 24)
    assert samples.history[NEED][0, -1] == log[NEED].iloc[167]   # the last hour BEFORE the issue
    assert samples.actual[0, 0] == log[NEED].iloc[168]           # the first target IS the issue hour
    assert (pd.DatetimeIndex(samples.target_utc[0]).tz_localize("UTC") == log.index[168:192]).all()


def test_lags_read_the_right_hours(samples, data):
    log, _ = data
    need = log[NEED]
    targets = pd.DatetimeIndex(samples.target_utc[3]).tz_localize("UTC")
    np.testing.assert_array_equal(samples.lag(NEED, 168)[3], need.reindex(targets - pd.Timedelta(hours=168)))
    np.testing.assert_array_equal(samples.lag(NEED, 24)[3], need.reindex(targets - pd.Timedelta(hours=24)))
    with pytest.raises(ValueError):
        samples.lag(NEED, 23)                                   # would reach past midnight into the target day


def test_no_peeking_nothing_after_midnight_changes_the_inputs(data):
    """Overwrite every meter value from the issue on: the features must not move."""
    log, forecast = data
    issue = log.index[24 * 20]
    future = log.copy()
    future.loc[future.index >= issue] = 1e9
    a = build_samples(log, forecast, issues=[issue])
    b = build_samples(future, forecast, issues=[issue])
    pd.testing.assert_frame_equal(tabular_features(a, ZONE), tabular_features(b, ZONE))
    for x, y in zip(sequences(a, ZONE), sequences(b, ZONE)):
        np.testing.assert_array_equal(x, y)
    assert np.isnan(a.actual).sum() == 0 and (b.actual == 1e9).all()   # only the ANSWER changed


def test_split_by_local_issue_date(samples):
    split = {"train": ["2023-11-13", "2023-11-30"], "validation": ["2023-12-01", "2023-12-05"],
             "test": ["2023-12-06", "2023-12-31"]}
    parts = split_samples(samples, split, ZONE)
    assert len(parts["train"]) == 18 and len(parts["validation"]) == 5
    assert parts["train"].issue_utc.max() < parts["validation"].issue_utc.min() < parts["test"].issue_utc.min()


def test_the_change_target_round_trips_to_the_level(samples):
    change = target_values(samples, "change")
    np.testing.assert_allclose(to_level(samples, "change", change), samples.actual)
    np.testing.assert_allclose(change, samples.actual - samples.lag(NEED, 168))


def test_features_are_known_at_midnight_and_have_no_blanks(samples):
    x = tabular_features(samples, ZONE)
    assert len(x) == len(samples) * 24 and not x.isna().any().any()
    assert {"lead_h", "fc_temp_c", "need_lag168", "need_lag24", "is_holiday", "d_temp_168"} <= set(x.columns)
    assert not any("area" in c for c in x.columns)


# ---------------------------------------------------------------- the scorecard

def test_scorecard_by_hand():
    actual = np.array([[10.0, 20.0]])
    forecast = np.array([[12.0, 15.0]])                        # errors +2 (over) and -5 (under)
    times = pd.DatetimeIndex(["2024-01-02 06:00", "2024-07-02 05:00"], tz="UTC").to_numpy().reshape(1, 2)
    card = scorecard(actual, forecast, times, ZONE, january=("2024-01-01", "2024-01-14"))
    assert card["mae"] == 3.5 and card["bias"] == -1.5
    assert card["rmse"] == pytest.approx(np.sqrt((4 + 25) / 2))
    assert card["mape_pct"] == pytest.approx((2 / 10 + 5 / 20) / 2 * 100)
    assert card["under_mae"] == 2.5 and card["over_mae"] == 1.0
    assert card["under_mae"] + card["over_mae"] == card["mae"]
    assert card["worst_under"] == 5.0 and card["worst_under_at"].startswith("2024-07-02 00:00")
    assert card["january_mae"] == 2.0
    assert card["season_mae"] == {"winter": 2.0, "summer": 5.0}


# ---------------------------------------------------------------- the contestants

def test_seasonal_naive_is_last_week(samples):
    np.testing.assert_array_equal(SeasonalNaive().predict(samples), samples.lag(NEED, 168))


def test_the_seven_contestants_come_from_the_config():
    names = [m.name for m in make_contestants(load_brain_config())]
    assert names == ["seasonal_naive", "boosting_level", "boosting_change", "mlp_level", "mlp_change",
                     "lstm_level", "lstm_change"]


def test_after_a_step_up_the_change_model_beats_the_level_model(fake_brain_data):
    """The trap in miniature: demand jumps 5 MW on day 45. Trees that learned
    the level can't go above what they saw; trees that learned the change
    vs last week ride along once last week has the new level."""
    log, forecast = fake_brain_data(days=60, step_day=45)
    s = build_samples(log, forecast)
    split = {"train": ["2023-11-13", "2023-12-10"], "validation": ["2023-12-11", "2023-12-17"],
             "test": ["2023-12-28", "2024-01-04"]}                 # days 52-59: a week after the step
    parts = split_samples(s, split, ZONE)
    errors = {}
    for target in ("level", "change"):
        model = BoostedForecaster(target, TINY_BOOST, ZONE, seed=0).fit(parts["train"], parts["validation"])
        errors[target] = np.abs(model.predict(parts["test"]) - parts["test"].actual).mean()
    assert errors["change"] < 0.5 * errors["level"]


# ---------------------------------------------------------------- save and load the winner

@pytest.mark.parametrize("kind, settings", [(BoostedForecaster, TINY_BOOST), (MLPForecaster, TINY_MLP),
                                            (LSTMForecaster, TINY_LSTM)], ids=["boosting", "mlp", "lstm"])
def test_a_saved_winner_loads_and_predicts_the_same(tmp_path, samples, kind, settings):
    parts = split_samples(samples, {"train": ["2023-11-13", "2023-12-05"], "validation": ["2023-12-06", "2023-12-10"],
                                    "test": ["2023-12-11", "2023-12-31"]}, ZONE)
    model = kind("change", settings, ZONE, seed=1).fit(parts["train"], parts["validation"])
    before = model.predict(parts["test"])
    assert before.shape == (len(parts["test"]), 24) and np.isfinite(before).all()
    save_winner(model, {"note": "test"}, folder=tmp_path)
    after = load_forecaster(tmp_path).predict(parts["test"])
    np.testing.assert_allclose(after, before, rtol=1e-6)
    assert len(list(tmp_path.glob("nuclear_forecast.*"))) == 2          # the model file + the .json


@pytest.mark.parametrize("kind, settings", [(MLPForecaster, TINY_MLP), (LSTMForecaster, TINY_LSTM)],
                         ids=["mlp", "lstm"])
def test_same_seed_same_network(samples, kind, settings):
    """smart_grid_ai/settings/brain.yaml promises 'same seed, same trained models': the random
    starting weights and the batch order both come from the seed."""
    parts = split_samples(samples, {"train": ["2023-11-13", "2023-12-05"], "validation": ["2023-12-06", "2023-12-10"],
                                    "test": ["2023-12-11", "2023-12-31"]}, ZONE)
    runs = [kind("level", settings, ZONE, seed=3).fit(parts["train"], parts["validation"]).predict(parts["test"])
            for _ in range(2)]
    np.testing.assert_array_equal(runs[0], runs[1])


def test_forecast_day_needs_only_the_past(data):
    """The planner at midnight: the log stops at the hour before the issue."""
    log, forecast = data
    issue = log.index[24 * 30]
    full = forecast_day(SeasonalNaive(), log, forecast, issue)
    live = forecast_day(SeasonalNaive(), log[log.index < issue], forecast, issue)
    assert len(full) == 24 and full.index[0] == issue
    pd.testing.assert_series_equal(full, live)
