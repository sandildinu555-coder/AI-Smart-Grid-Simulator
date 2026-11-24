"""The app starts and runs: a headless start-up check (no window appears).

SDL's "dummy" video driver lets Pygame draw into memory. The app quits by
itself after --frames frames; any exception fails the test.
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from smart_grid.virtual_city_engine.engine import DATASET_CSV

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.skipif(not DATASET_CSV.exists(), reason="build the dataset first: python scripts/build_dataset.py")
def test_the_app_starts_and_runs_for_a_second():
    env = dict(os.environ, SDL_VIDEODRIVER="dummy", SDL_AUDIODRIVER="dummy")
    result = subprocess.run([sys.executable, "app.py", "--frames", "60"], cwd=ROOT, env=env,
                            capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, result.stdout + result.stderr
