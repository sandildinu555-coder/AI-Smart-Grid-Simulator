
# AI-Powered Smart Grid Simulator

An interactive isometric smart grid simulator developed using Python.

## Run it

From the project folder, in PowerShell:

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
python city_app.py
```

`pip install -e .` installs the engine package in `src/smart_grid/`, so
`import smart_grid` works from the app, the tests and notebooks.

Run the tests with `pytest`.

The city layout (buildings, roads, power lines, house tiles) lives in
`config/city.yaml`. Design decisions and the reasons behind them are in
`docs/decisions.md`.

## Project Objectives
- Design an interactive isometric city
- Simulate nuclear, solar and wind power generation
- Model electricity demand and grid frequency
- Implement battery energy storage
- Forecast electricity demand using machine learning
- Develop intelligent grid management algorithms

## Technologies
- Python
- Pygame
- NumPy
- Pandas
- Scikit-learn
- Matplotlib

## Project Status
Under development
