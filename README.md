# Dream City: an AI smart grid for a Houston suburb

A SimCity-style Pygame app of **Dream City**, a made-up suburb of Houston, Texas
(29.76° N, 95.37° W, US Central time), with 2,000 homes on 20 house tiles,
rooftop solar, a hospital, police station, school, town hall, mall, a data
center, a small nuclear reactor, a flywheel and a battery.

The **Virtual City Engine** makes the town behave like a real one. It replays real Houston weather and
electricity use for 2022-2024 (the Dream City dataset), or generates new realistic
weather. It turns weather into what each house tile uses and makes.
The **grid brain** that keeps supply and demand balanced at 60 Hz is the next
project; it will be tested inside this city.

## Run it

From the project folder, in PowerShell:

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
python scripts/build_dataset.py      # once: downloads ~125 MB of NASA and ERCOT data, ~5 min
python scripts/train_demand.py       # once: the demand model the sliders and generate mode need
python scripts/train_weather.py      # once: the LSTM weather generator and its judge (~13 min)
python app.py
```

`pip install -e .` installs the engine package in `src/smart_grid/`, so
`import smart_grid` works from the app, the scripts, the tests and notebooks.

| Command | What it does |
| --- | --- |
| `python app.py` | the app (replays summer 2024 from the start) |
| `python app.py --weather analog` | the app on a generated year (`analog` or `lstm`; Control Panel: REAL / ANALOG / LSTM) |
| `python scripts/build_dataset.py` | rebuilds the Dream City dataset in `data_for_city/processed/` |
| `python scripts/validate_dataset.py` | checks the dataset against real-world benchmarks |
| `python scripts/train_demand.py` | retrains the demand model into `models/` |
| `python scripts/train_weather.py` | retrains the LSTM weather generator into `models/` and judges both generators against 2024 |
| `pytest` | runs every test |

## Folder map

```
app.py                          entry point: python app.py (Pygame: draws only)
config/
  city.yaml                     the Houston site, the town layout, live-weather settings
  solar.yaml                    rooftop panels, inverters and the roof mix, with sources
  dataset.yaml                  what the Dream City dataset is built from
scripts/                        build_dataset, validate_dataset, train_demand, train_weather
src/smart_grid/                 the engine side: never imports Pygame
  core/                         site, clock, astronomy, sky, conditions, clouds, city, network
  solar/                        rooftop_solar.py: the PVWatts/SAM chain for every home
  virtual_city_engine/          house_tiles, demand_model, engine, and the weather generators:
                                weather_generator (analog days), weather_lstm, weather_statistics
  grid_brain/                   empty placeholder for the grid brain (built later)
ui/                             camera and every drawing file (Pygame)
tests/                          mirrors src/, ui/ and scripts/
data_for_city/                  the data card (README.md) and figures; raw/ and processed/ are git-ignored
models/                         trained models (git-ignored)
docs/                           decisions.md, learning_log.md, walkthrough.md
```

Design decisions and the reasons behind them are in `docs/decisions.md`.
The dataset is described in `data_for_city/README.md`. A guided tour of the
whole build is in `docs/walkthrough.md`.

## Technologies

Python, Pygame, NumPy, pandas, pvlib, scikit-learn, PyTorch, Matplotlib, pytest.
