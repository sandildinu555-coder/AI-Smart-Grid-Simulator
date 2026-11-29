"""Dream City: the virtual town, the test world the AI runs (a black box to the AI).

It turns weather and time into what every part of the town uses and makes
(house tiles, rooftop solar, businesses, the AI data center), and it holds the
power equipment the AI controls (the reactor, the battery, the flywheels, the
breakers). The AI (smart_grid_ai) is tested inside it but never looks inside:
the two talk only through bridge/city_ai_messages.py.

  city_engine.py           the Virtual City Engine: the town's weather and electricity, hour by hour
  run_modes.py             the app's run modes: REPLAY, LIVE and (later) SCENARIO
  folders.py               every folder and file Dream City uses, in one place

  settings/                the numbers: city.yaml, dataset.yaml, solar.yaml
  data_to_train_the_city/  the Dream City dataset: how it is built and checked
  time_and_sky/            where the town is, the clock, the sun and moon, sunlight, clouds
  town_map/                the buildings, roads and power lines
  weather/                 live weather, the weather generators, the weather service
  electricity_use/         house tiles, the demand MLP, the data center's power
  solar_panels/            rooftop solar
  power_equipment/         the equipment, simulated: reactor, battery, flywheels, breakers, frequency
  city_drawing/            Pygame: draws the town
  tests/                   Dream City's tests

Rules:
- Never imports smart_grid_ai, and from bridge only bridge.city_ai_messages
  (smart_grid_ai/tests/test_black_box_rule.py fails if it does).
- Only city_drawing/ imports Pygame (architecture rule 1 in docs/PROJECT_BRIEF.md).
- Anything fitted from data is fitted on the training years (2022-2023) only.
"""
