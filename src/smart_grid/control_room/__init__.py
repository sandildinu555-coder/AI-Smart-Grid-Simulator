"""The control room: where the app wires the world to the grid brain.

The world (the Virtual City Engine and the simulated equipment in grid_assets)
and the brain (grid_brain) never import each other: THE BIG RULE. Something has
to join them, like the utility's SCADA system joins its meters to its control
room. In the stress tests that is scripts/run_brain_scenarios.py; in the app it
is this package. Even here they only talk through MeterReading / GridStatus /
Command (smart_grid.core.grid_interface).

    city_signal   the engine's hours as a signal every second (+ meter wiggle)
    brain_feed    the brain's data: data_for_brain/ in REPLAY; built from the
                  generated year in LIVE (the same tables, the same forecast errors)
    live_grid     the city, the equipment and the brain, one second at a time,
                  and the last 24 hours for the Graphs tab
Engine side: never imports Pygame.
"""
