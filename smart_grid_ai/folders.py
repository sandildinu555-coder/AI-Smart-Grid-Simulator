"""Every folder and file the AI uses, in ONE place.

Every module and script in smart_grid_ai/ takes its paths from here, so if a
folder ever moves again, only its line below changes.

The AI never IMPORTS another part's folders.py. It reads only its own folder and
the datasheets of its own equipment (bridge/settings/grid.yaml), which it
POINTS at by path. smart_grid_ai/tests/test_black_box_rule.py checks this.
"""

from pathlib import Path

SMART_GRID_AI = Path(__file__).resolve().parent     # this folder: smart_grid_ai/
ROOT = SMART_GRID_AI.parent                         # the project folder (Smart Grid Simulator/)

# The AI's rules: settings/
SETTINGS = SMART_GRID_AI / "settings"
BRAIN_SETTINGS = SETTINGS / "brain.yaml"

# The AI's only data (git-ignored), written by bridge/export_meter_log.py.
# brain.yaml's data.folder names the same folder (relative to ROOT): the AI reads it through brain.yaml.
DATA_FOR_THE_AI = SMART_GRID_AI / "data_for_the_ai"

# Algorithm 1, the nuclear forecaster: nuclear_forecaster/
TRAINED_MODEL = SMART_GRID_AI / "nuclear_forecaster" / "trained_model"     # the saved winner (git-ignored)
FORECAST_REPORT = SMART_GRID_AI / "nuclear_forecaster" / "report" / "forecast_report.md"
FORECAST_FIGURES = SMART_GRID_AI / "nuclear_forecaster" / "report" / "figures"

# Another part's file, pointed at by path (never imported):
GRID_DATASHEETS = ROOT / "bridge" / "settings" / "grid.yaml"     # the datasheets of the AI's own equipment
