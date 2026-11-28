"""The app starts and runs: a headless start-up check (no window appears).

SDL's "dummy" video driver lets Pygame draw into memory. The app quits by
itself after --frames frames; any exception fails the test.
"""

import os
import subprocess
import sys

import pytest

from bridge.folders import ROOT
from dream_city.city_engine import DATASET_CSV, DEMAND_MODEL
from dream_city.weather.weather_generator import WEATHER_LSTM


def run_app(*arguments):
    env = dict(os.environ, SDL_VIDEODRIVER="dummy", SDL_AUDIODRIVER="dummy")
    return subprocess.run([sys.executable, "app.py", "--frames", "60", *arguments], cwd=ROOT, env=env,
                          capture_output=True, text=True, timeout=300)


@pytest.mark.skipif(not DATASET_CSV.exists(), reason="build the dataset first: python dream_city/data_to_train_the_city/build_dataset.py")
def test_the_app_starts_and_runs_for_a_second():
    result = run_app()
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.skipif(not DATASET_CSV.exists() or not DEMAND_MODEL.exists(),
                    reason="needs the dataset and the demand model (dream_city/data_to_train_the_city/build_dataset.py, train_electricity_demand_mlp.py)")
def test_live_mode_runs_on_analog_days_for_comparison():
    result = run_app("--mode", "live", "--generator", "analog", "--view", "control")
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.skipif(not DATASET_CSV.exists() or not DEMAND_MODEL.exists() or not WEATHER_LSTM.exists(),
                    reason="needs the dataset, the demand model and the LSTM (dream_city/weather/train_weather_lstm.py)")
def test_live_mode_runs_on_the_weather_lstm():
    result = run_app("--mode", "live", "--view", "control")
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.skipif(not DATASET_CSV.exists(), reason="build the dataset first: python dream_city/data_to_train_the_city/build_dataset.py")
def test_the_control_panel_and_the_whole_graphs_page_draw(tmp_path):
    for view in ("control", "graphs"):
        page = tmp_path / f"{view}.png"
        result = run_app("--view", view, "--start", "2024-04-10 08:00", "--warmup", "0.2", "--graphs-page", str(page))
        assert result.returncode == 0, result.stdout + result.stderr
        assert page.exists()


@pytest.mark.skipif(not DATASET_CSV.exists(), reason="build the dataset first: python dream_city/data_to_train_the_city/build_dataset.py")
def test_the_inspector_draws_a_house_tile_and_the_data_center():
    for building in ("homes_09", "data_center"):
        result = run_app("--select", building, "--start", "2024-06-08 13:00")
        assert result.returncode == 0, result.stdout + result.stderr
