"""The grid's equipment, simulated (world side).

  nuclear_plant.py   the small modular reactor: ramp, quick step, steam bypass, trip
  battery.py         minutes of storage, state of charge kept inside 10-90 %
  flywheels.py       three banks of spinning storage: seconds, E = 1/2 I w^2
  grid_frequency.py  the swing equation: how the whole grid's frequency moves
  breakers.py        one breaker per area, backup generators, the data center's options
  grid.py            all of it wired together, one physics sub-step at a time

Every number comes from config/grid.yaml (the datasheets). The equipment
follows the brain's requests only within its physical limits. The grid brain
never imports this package: it sees the equipment only through GridStatus
messages (smart_grid.core.grid_interface). Never imports Pygame.
"""
