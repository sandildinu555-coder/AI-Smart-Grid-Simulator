"""Every folder and file Dream City uses, in ONE place.

Every module and script in dream_city/ takes its paths from here, so if a
folder ever moves again, only its line below changes.

Dream City never IMPORTS another part's folders.py. When it needs another
part's file (the equipment's datasheets, bridge/settings/grid.yaml), it only
POINTS at it by path.
"""

from pathlib import Path

DREAM_CITY = Path(__file__).resolve().parent     # this folder: dream_city/
ROOT = DREAM_CITY.parent                         # the project folder (Smart Grid Simulator/)

# The numbers: settings/
SETTINGS = DREAM_CITY / "settings"
CITY_SETTINGS = SETTINGS / "city.yaml"           # the town: site, buildings, weather rules, data center
DATASET_SETTINGS = SETTINGS / "dataset.yaml"     # how the Dream City dataset is built
SOLAR_SETTINGS = SETTINGS / "solar.yaml"         # the rooftop panels and inverters

# The Dream City dataset: data_to_train_the_city/
DATA_TO_TRAIN_THE_CITY = DREAM_CITY / "data_to_train_the_city"
RAW_DOWNLOADS = DATA_TO_TRAIN_THE_CITY / "raw_downloads"       # NASA POWER, ERCOT, benchmarks (git-ignored)
CLEAN_DATASET = DATA_TO_TRAIN_THE_CITY / "clean_dataset"       # the built hourly tables (git-ignored)
DATASET_CSV = CLEAN_DATASET / "dream_city_hourly_2022_2024.csv"
FACILITIES_CSV = CLEAN_DATASET / "dream_city_facilities_hourly_2022_2024.csv"
DATASET_FIGURES = DATA_TO_TRAIN_THE_CITY / "figures"

# The weather LSTM: weather/
WEATHER_LSTM = DREAM_CITY / "weather" / "trained_model" / "weather_lstm.pt"     # (git-ignored)
WEATHER_FIGURES = DREAM_CITY / "weather" / "figures"

# The demand MLP: electricity_use/
DEMAND_MODEL = DREAM_CITY / "electricity_use" / "trained_model" / "demand_model.joblib"     # (git-ignored)
ELECTRICITY_FIGURES = DREAM_CITY / "electricity_use" / "figures"

# Another part's file, pointed at by path (never imported):
GRID_DATASHEETS = ROOT / "bridge" / "settings" / "grid.yaml"     # the simulated equipment's datasheets
