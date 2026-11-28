"""Every folder and file the bridge uses, in ONE place.

Every module and script in bridge/ takes its paths from here, so if a folder
ever moves again, only its line below changes.

The bridge is the only part that may IMPORT the other parts' folders.py
(it joins Dream City and the AI).
"""

from pathlib import Path

from smart_grid_ai.folders import DATA_FOR_THE_AI     # the AI's data: export_meter_log.py writes it

BRIDGE = Path(__file__).resolve().parent     # this folder: bridge/
ROOT = BRIDGE.parent                         # the project folder (Smart Grid Simulator/)

# The equipment's datasheets: settings/ (Dream City's machines and the AI both read them)
SETTINGS = BRIDGE / "settings"
GRID_DATASHEETS = SETTINGS / "grid.yaml"

# The 9 stress tests' results: stress_test_results/ (written by run_stress_tests.py)
STRESS_TEST_RESULTS = BRIDGE / "stress_test_results"
STRESS_TEST_REPORT = STRESS_TEST_RESULTS / "stress_test_report.md"
STRESS_TEST_LOGS = STRESS_TEST_RESULTS / "logs"
STRESS_TEST_FIGURES = STRESS_TEST_RESULTS / "figures"
