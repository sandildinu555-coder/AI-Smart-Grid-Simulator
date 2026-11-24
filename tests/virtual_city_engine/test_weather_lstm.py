"""The LSTM weather generator (step 5): its distributions, its NumPy sampler and
its physics. A tiny network on made-up weather: no dataset needed."""

import math

import numpy as np
import pandas as pd
import pytest
import torch

from smart_grid.core.site import load_site
from smart_grid.virtual_city_engine.weather_generator import physics_violations
from smart_grid.virtual_city_engine.weather_lstm import (
    LSTMWeatherGenerator,
    N_CALENDAR,
    STATE,
    WeatherNet,
    decode,
    encode,
    fit_scalers,
    harmonics,
    head_forward,
    logit_shift,
    lstm_step,
    mixture_nll,
    numpy_weights,
    sample_mixture,
    shift_means,
    standardise,
)



SITE = load_site()


def test_the_numpy_sampler_runs_exactly_the_trained_torch_network():
    torch.manual_seed(0)
    net = WeatherNet(hidden=16, components=3)
    inputs = torch.randn(2, 30, len(STATE) + N_CALENDAR)
    with torch.no_grad():
        torch_memory, _ = net.lstm(inputs)
        torch_params = net.heads["cloud"](torch.cat([torch_memory, inputs[..., :2]], dim=-1))
    (w_ih, w_hh, bias), heads = numpy_weights(net)
    h = np.zeros((2, 16))
    c = np.zeros((2, 16))
    for t in range(30):
        h, c = lstm_step(inputs[:, t].numpy().astype(float), h, c, w_ih, w_hh, bias)
    np.testing.assert_allclose(h, torch_memory[:, -1].numpy(), atol=1e-6)
    params = head_forward(np.hstack([h, inputs[:, -1, :2].numpy()]), *heads["cloud"])
    np.testing.assert_allclose(params, torch_params[:, -1].numpy(), atol=1e-5)


def test_a_one_component_mixture_is_a_plain_gaussian():
    params = torch.tensor([[0.0, 1.5, math.log(0.5)]])                  # weight logit, mean 1.5, sigma 0.5
    z = torch.tensor([2.0])
    expected = 0.5 * ((2.0 - 1.5) / 0.5) ** 2 + math.log(0.5) + 0.5 * math.log(2 * math.pi)
    assert mixture_nll(params, z).item() == pytest.approx(expected, rel=1e-6)


def test_sampling_picks_a_component_by_its_weight_then_stays_in_the_rails():
    # Two components: weight 0.25 at mean -3, weight 0.75 at mean +3, both very narrow.
    params = np.array([[math.log(0.25), math.log(0.75), -3.0, 3.0, -4.0, -4.0]] * 4)
    uniform = np.array([0.1, 0.24, 0.26, 0.9])
    draws = sample_mixture(params, uniform, np.zeros(4))
    np.testing.assert_allclose(draws, [-3.0, -3.0, 3.0, 3.0])
    assert sample_mixture(params, uniform, np.full(4, 1e6), low=-1.0, high=1.0).max() == 1.0


def test_encode_then_decode_gives_the_weather_back(made_up_weather):
    table = made_up_weather("2022-03-01", days=5)
    scalers = fit_scalers(table)
    state, target, calendar = encode(table, scalers)
    assert state.shape == (len(table), len(STATE)) and calendar.shape == (len(table), N_CALENDAR)
    assert np.isnan(target[:, STATE.index("rain")]).sum() == (table["precip_mm"] < 0.01).sum()   # dry hours not scored
    back = decode(state.astype(float), table["precip_mm"].to_numpy(), table.index,
                  table["clear_w_m2"].to_numpy(), scalers)
    np.testing.assert_allclose(back["temp_c"], table["temp_c"], atol=1e-4)
    np.testing.assert_allclose(back["humidity_pct"], table["humidity_pct"].clip(0.5, 99.5), atol=1e-3)
    np.testing.assert_allclose(back["cloud_pct"], table["cloud_pct"].clip(0.5, 99.5), atol=1e-3)
    np.testing.assert_allclose(back["wind_m_s"], table["wind_m_s"].clip(lower=0.05), rtol=1e-4)


@pytest.fixture(scope="module")
def tiny(made_up_weather):
    torch.manual_seed(0)
    return LSTMWeatherGenerator.fit(made_up_weather("2022-01-01", days=30), SITE, epochs=2, hidden=8,
                                    components=2, spinup_hours=48)


def test_a_generated_stretch_obeys_physics_and_repeats_with_its_seed(tiny):
    first = pd.Timestamp("2023-01-05 06:00", tz="UTC")
    a = tiny.generate(first, 72, seed=1)
    assert len(a) == 72 and a.index[0] == first
    assert physics_violations(a) == dict.fromkeys(physics_violations(a), 0)
    assert ((a["precip_mm"] == 0) | (a["precip_mm"] >= 0.01)).all()      # dry, or at least the rain resolution
    pd.testing.assert_frame_equal(a, tiny.generate(first, 72, seed=1))
    assert not a.equals(tiny.generate(first, 72, seed=2))


def test_a_saved_generator_loads_and_writes_the_same_weather(tiny, tmp_path):
    path = tmp_path / "weather_lstm.pt"
    tiny.save(path)
    assert path.with_suffix(".json").exists()
    again = LSTMWeatherGenerator.load(SITE, path)
    first = pd.Timestamp("2023-02-01 06:00", tz="UTC")
    pd.testing.assert_frame_equal(tiny.generate(first, 48, seed=7), again.generate(first, 48, seed=7))


def test_a_missing_model_says_how_to_train_it(tmp_path):
    with pytest.raises(FileNotFoundError, match="train_weather.py"):
        LSTMWeatherGenerator.load(SITE, tmp_path / "nothing.pt")


def test_the_lstm_refuses_to_fit_anything_from_2024(made_up_weather):
    with pytest.raises(ValueError, match="test year"):
        LSTMWeatherGenerator.fit(made_up_weather("2023-12-15", days=20), SITE, epochs=1, hidden=4)
    with pytest.raises(ValueError, match="test year"):
        LSTMWeatherGenerator.fit(made_up_weather("2023-01-01", days=20), SITE, epochs=1, hidden=4,
                                 validation=made_up_weather("2023-12-25", days=10))


def test_the_logit_shift_moves_the_average_probability_to_the_real_share():
    p = np.array([0.1, 0.2, 0.3, 0.4])                                  # average 0.25
    d = logit_shift(p, 0.4)
    moved = 1 / (1 + np.exp(-(np.log(p / (1 - p)) + d)))
    assert moved.mean() == pytest.approx(0.4, abs=1e-6) and d > 0


def test_shift_means_moves_every_component_and_nothing_else():
    params = np.array([[0.2, 0.8, 1.0, -1.0, -2.0, -3.0]])               # 2 components
    moved = shift_means(params, 0.5)
    np.testing.assert_allclose(moved, [[0.2, 0.8, 0.5, -1.5, -2.0, -3.0]])
    assert shift_means(params, 0.0) is params


def test_the_drift_calibration_is_fitted_and_saved(tiny, tmp_path):
    assert set(tiny.shifts) == {"temp", "humidity", "cloud", "wet", "rain", "k", "wind"}
    path = tmp_path / "weather_lstm.pt"
    tiny.save(path)
    assert LSTMWeatherGenerator.load(SITE, path).shifts == tiny.shifts


def test_the_normal_follows_the_seasons_of_the_training_hours(made_up_weather):
    table = made_up_weather("2022-01-01", days=20)
    scalers = fit_scalers(table)
    assert scalers["temp"]["normal"] is not None and scalers["rain"]["normal"] is None
    basis = harmonics(table.index)
    departures = standardise("temp", table["temp_c"].to_numpy(), scalers["temp"], basis)
    assert abs(departures.mean()) < 1e-6 and departures.std() == pytest.approx(1.0, rel=1e-6)
