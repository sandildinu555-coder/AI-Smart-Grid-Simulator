"""The control room: where the app wires the world to the AI.

The world (Dream City and its simulated equipment) and the AI (smart_grid_ai)
never import each other: THE BIG RULE. Something has to join them, like the
utility's SCADA system joins its meters to its control room. In the stress
tests that is bridge/run_stress_tests.py; in the app it is this folder. Even
here they only talk through MeterReading / GridStatus / Command
(bridge/city_ai_messages.py).

  city_meters.py   the city every second: the engine's hourly values as a smooth signal, plus a meter wiggle
  ai_data_feed.py  the AI's data: data_for_the_ai/ in REPLAY; built from the generated year in LIVE
                   (the same tables, the same forecast errors)
  live_grid.py     the city, the equipment and the AI, one second at a time, and the last 24 hours
                   for the Graphs tab
  grid_report.py   what the Control Panel reports about the grid today
  what_if.py       the WHAT-IF: the last 24 hours again, on a copy, with other weather

Engine side: never imports Pygame.
"""
