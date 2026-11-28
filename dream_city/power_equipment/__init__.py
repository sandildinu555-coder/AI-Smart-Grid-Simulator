"""The grid's equipment, simulated (world side): the machines the AI controls.

  nuclear_plant.py     the two small modular reactors: ramp, quick step, steam bypass, trip
  battery.py           minutes of storage, state of charge kept inside 10-90 %
  flywheels.py         three banks of spinning storage: seconds, E = 1/2 I w^2
  grid_frequency.py    the swing equation: how the whole grid's frequency moves
  breakers.py          one breaker per area, backup generators, the data center's options
  grid_physics.py      all of it wired together, one physics sub-step at a time
  datasheet_reader.py  reads the datasheets (bridge/settings/grid.yaml) as a plain dict
  world_simulation.py  the world second by second: the city's loads, the equipment and a controller

Every number comes from bridge/settings/grid.yaml (the datasheets). The equipment
follows the AI's requests only within its physical limits. The AI never imports
this folder: it sees the equipment only through GridStatus messages
(bridge/city_ai_messages.py). Never imports Pygame.
"""
