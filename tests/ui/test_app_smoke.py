"""The app starts and runs: a headless start-up check (no window appears).

SDL's "dummy" video driver lets Pygame draw into memory. The app quits by
itself after --frames frames; any exception fails the test.
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from smart_grid.virtual_city_engine.engine import DATASET_CSV, DEMAND_MODEL
from smart_grid.virtual_city_engine.weather_generator import WEATHER_LSTM

ROOT = Path(__file__).resolve().parents[2]


def run_app(*arguments):
    env = dict(os.environ, SDL_VIDEODRIVER="dummy", SDL_AUDIODRIVER="dummy")
    return subprocess.run([sys.executable, "app.py", "--frames", "60", *arguments], cwd=ROOT, env=env,
                          capture_output=True, text=True, timeout=300)


@pytest.mark.skipif(not DATASET_CSV.exists(), reason="build the dataset first: python scripts/build_dataset.py")
def test_the_app_starts_and_runs_for_a_second():
    result = run_app()
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.skipif(not DATASET_CSV.exists() or not DEMAND_MODEL.exists(),
                    reason="needs the dataset and the demand model (scripts/build_dataset.py, train_demand.py)")
def test_the_app_runs_on_a_year_of_analog_days():
    result = run_app("--weather", "analog", "--view", "control")
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.skipif(not DATASET_CSV.exists() or not DEMAND_MODEL.exists() or not WEATHER_LSTM.exists(),
                    reason="needs the dataset, the demand model and the LSTM (scripts/train_weather.py)")
def test_the_app_runs_on_a_year_from_the_lstm():
    result = run_app("--weather", "lstm", "--view", "control")
    assert result.returncode == 0, result.stdout + result.stderr
