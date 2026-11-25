"""The grid brain: Sandil's own algorithm, a power company running a city it can't see inside.

THE BIG RULE: the brain sees only what a real utility sees: its meter readings,
the weather it observed, a weather FORECAST, the calendar and its own
equipment's datasheets. It never imports the city (virtual_city_engine, solar,
the city's core modules) or the simulated equipment (grid_assets), and never
reads config/city.yaml. tests/grid_brain/test_boundary.py fails if it does.

  brain_data.py        what it knows: data_for_brain/, config/brain.yaml, the calendar
  nuclear_forecast.py  Algorithm 1: forecast tomorrow's nuclear need (24 hourly values)

The city never imports the brain either: they talk only through plain messages.
"""
