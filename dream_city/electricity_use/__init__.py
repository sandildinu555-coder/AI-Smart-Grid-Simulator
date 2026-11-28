"""How much electricity the town uses. No Pygame.

  house_tiles.py                   how the town's house demand is shared between its 20 tiles
  electricity_demand_mlp.py        the demand model: weather + time -> per-house kW and business kW
  data_center_power.py             the AI data center's power: a physics formula of the outdoor temperature
  train_electricity_demand_mlp.py  trains, compares and saves the demand model
  show_house_tiles.py              draws two house tiles through a summer day and a winter day

  trained_model/                   the saved demand model, demand_model.joblib + .json (git-ignored)
  figures/                         the demand model's pictures and scores
"""
