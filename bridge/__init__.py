"""The bridge: everything that connects Dream City and the AI.

Dream City and the AI never import each other. Like a utility's SCADA system
joining its meters to its control room, the bridge joins them, and even here
they only talk through plain messages.

  city_ai_messages.py   the AI <-> city messages: MeterReading, GridStatus, Command (plain data)
  export_meter_log.py   writes the AI's only data (smart_grid_ai/data_for_the_ai/) from the city
  run_stress_tests.py   the 9 stress tests: the AI in control of the city, second by second
  size_equipment.py     sizes the grid's equipment from the data (checks settings/grid.yaml)
  folders.py            every folder and file the bridge uses, in one place

  settings/             grid.yaml: the equipment's datasheets (both sides read them)
  control_room/         the app's wiring: the city, the equipment and the AI, second by second
  screens/              the app's GRAPHS and CONTROL PANEL tabs and the CONTROLS window
  stress_test_results/  the stress tests' report, logs and figures
  tests/                the bridge's tests (including the app's start-up check)
"""
