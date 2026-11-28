"""The AI: Sandil's own algorithm, a power company running a city it can't see inside.

THE BIG RULE: the AI sees only what a real utility sees: its meter readings,
the weather it observed, a weather FORECAST, the calendar and its own
equipment's datasheets. It never imports Dream City (dream_city) or any bridge
module except bridge.city_ai_messages, and never reads the city's settings.
smart_grid_ai/tests/test_black_box_rule.py fails if it does.

  ai_data_loader.py    what it knows: data_for_the_ai/, settings/brain.yaml, the calendar
  folders.py           every folder and file the AI uses, in one place

  settings/            brain.yaml: every rule and tunable number of the AI
  data_for_the_ai/     its only data: meter log, area meters, weather forecasts (git-ignored)
  nuclear_forecaster/  Algorithm 1: forecast tomorrow's nuclear need (24 hourly values)
  control_algorithm/   Algorithm 2: plan the day, then dispatch every second
  tests/               the examiners (they may put the AI in a simulated world on purpose)

The city never imports the AI either: they talk only through plain messages.
"""
