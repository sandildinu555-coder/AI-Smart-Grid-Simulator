# Smart Grid Project – Project Plan

> The project brief: what Dream City is, how its grid brain works, the maths behind it and how the code is organised. It is the source of truth for what is being built and how the work is done. Read all of it before touching any code.

## Vision

A SimCity-style app of **Dream City**, a simulated suburb of Houston, Texas. An AI brain keeps supply and demand balanced, holds grid frequency at 60 Hz, detects anomalies and keeps the grid running without a blackout. The **Virtual City Engine** makes the town behave like a real one; the brain will be tested inside it.

## The city

- 2,000 houses with rooftop solar, shown as 20 tiles (each tile = 100 homes)
- Nuclear plant for 24/7 baseload: two small modular reactors (SMR) of 28.2 MW each (56.4 MW, sized by `bridge/size_equipment.py` to cover LIVE 2026 with zero solar). The daily planner runs one module on low-demand days
- AI data center that grows in steps (10 → 15 → 20 MW in 2022–2024, then 25 and 30 MW); its power is a physics formula of the temperature
- Hospital, police, school, town hall, shopping mall
- Flywheels (seconds: 26 MW in 3 banks, 16,000 rpm rotors), a battery (minutes to hours: 10 MW / 20 MWh), plus nuclear ramp-up (slow)

## The brain: two jobs

1. Balance. Keep supply equal to demand and frequency at 60 Hz. Use weather forecasts to plan ahead: more nuclear on cloudy days, flywheels ready on sunny days.
2. Anomalies. Physical events (fire, building collapse, data center trip) are caught instantly by physics rules. Sneaky events (cyber attacks, fake meter readings) are caught by ML anomaly detection.

## Emergency response

These rules are built into `smart_grid_ai/control_algorithm/control_algorithm.py` (stage 4).

1. Isolate the faulty part, even a protected building; it then runs on its own generators.
2. Cover the gap: flywheels (seconds), then the battery (minutes), then the reactor ramping up.
3. If that isn't enough, cut in this order:
   - the data center first: pause its training jobs, then send it to its own generators;
   - then the mall;
   - then house tiles one at a time, rotating every 15 minutes.
4. Never cut the hospital, police or town hall. The school is cut only if it is itself the fault.
5. Last resort: only those four buildings stay on.
6. While the reactor runs, a scheme stays armed: if the whole plant trips, the data center moves to its own generators in the same instant. If one module's output is more than storage and the other module can cover at once, the same scheme is armed for a single module trip.

## Data

The Dream City dataset: three real years (2022-2024) of hourly Houston weather (NASA POWER) and electricity use (ERCOT Coast load profiles scaled to the town), described in dream_city/data_to_train_the_city/README.md. Train on 2022-2023, test on 2024: split by time so every split covers all seasons, and nothing from 2024 is used in any training or fitting. A weather generator makes new realistic years on top.

## ML models

- Forecasting ladder: seasonal-naive baseline, then gradient boosting, then LSTM (PyTorch)
- Anomaly detection: thresholds, Isolation Forest, LSTM autoencoder
- No LLM in the control loop; an optional LLM copilot that explains decisions comes at the end
- PhysicsNeMo: optional stretch goal only

## The app

Three tabs at the top:

- City: animated, with day and night. 1 real minute = 1 sim hour. Click a house tile to see its live power use. Scroll to zoom; no time controls here.
- Graphs: one scrollable page of the last 24 h (supply, demand, nuclear, solar, flywheels, battery charge and current, frequency, weather), with the CONTROLS what-if window.
- Control Panel: three modes, REPLAY | LIVE | SCENARIO. REPLAY (default) plays the recorded 2022-2024 data from 1 Jan 2022. LIVE starts at the laptop's clock on LSTM weather. Neither has weather sliders (you can't change the weather of a running grid); the panel reads out the weather, the brain's forecast vs actual, today's energy and the plan. SCENARIO is coming soon.
- The what-if (Graphs tab, CONTROLS): sliders for temperature, clouds, wind, rain and snow (0–100) re-run the last 24 h on a COPY of the world and the brain; the real city never changes.

Tech: Python and Pygame, all in one language. The simulation engine and the Pygame drawing code stay in separate files, so a web front end (FastAPI) could replace Pygame later without touching the engine. SQLite logs history later.

## Build approach: walking skeleton

Day 1: rough city screen plus a tiny engine sending fake numbers, connected end to end. Then add the real parts one by one (sun, houses, power balance, flywheel, battery, forecasting, anomalies) and see each appear in the city as it lands.

## Teaching rules

Concept and math first, then build together with every block explained, then an interview drill where Sandil changes the code alone, then write the decision into docs/decisions.md.

## Next steps

1. Learn the Virtual City Engine build from docs/walkthrough.md, step by step, answering its questions and redoing its drills (season_for, normalize_size_factors, the training windows, MAE/RMSE, the baseline).
2. Hand calculations: RoCoF, sun elevation, flywheel energy fraction, city sizing.
3. The grid brain is built: stages 1–5 on branch `feature/grid-brain`. Learn it from:
   - `smart_grid_ai/nuclear_forecaster/report/forecast_report.md`, `bridge/stress_test_results/stress_test_report.md` and `docs/decisions.md` (the five stage entries);
   - `docs/learning_log.md`.
4. Next for the brain:
   - ML anomaly detection for the sneaky events (cyber attacks, fake meters);
   - the headline experiment: shift data center training into the sunny hours that are curtailed today.

## Full brief

This section explains the project from zero, for anyone new to it. Read it fully before touching code.

### The problem

AI data centers are driving electricity demand up fast. Grids also add more solar, which is clean but has no spinning mass. A grid must keep supply equal to demand at every moment. If demand exceeds supply, the turbines slow and frequency falls below 60 Hz (US standard). Large deviations trip generators and can cascade into a blackout, as in Sri Lanka in February 2025, when a fault at the Panadura substation took down the whole island.

### The idea

A simulated town whose AI brain keeps the grid balanced automatically, supports (not replaces) human operators, wastes less energy, and survives faults without a blackout. The project exists so Sandil learns applied ML and software engineering by building it himself.

### How the brain works

1. Plan ahead. Forecast solar and demand from weather. Cloudy forecast: schedule more nuclear output in advance. Sunny forecast: keep flywheels spun up as a safety net.
2. React to sudden events. When panels suddenly drop (a cloud, wildfire smoke), the flywheel holds frequency for the first seconds, the small battery covers the next minutes, and the nuclear plant ramps up over tens of minutes.
3. Detect anomalies. Physical events (house fire disconnecting, building collapse, data center trip) are caught instantly by physics rules on power and frequency. Hidden events (cyber attacks, fake meter readings) are caught by ML anomaly detection.
4. Respond without blackout: isolate the faulty part, cover the gap with storage, shed low-priority load only if needed.

Why flywheel plus small battery instead of a big battery: big batteries are expensive and need maintenance. Flywheels handle fast, frequent swings cheaply; the small battery handles minutes and backs critical loads.

### City specification

| Item | Value |
| --- | --- |
| Location | Houston, Texas (29.76° N, 95.37° W), US Central time |
| Grid frequency | 60 Hz nominal |
| Houses | 2,000, each with 6 kW rooftop solar; drawn as 20 tiles of 100 homes |
| Nuclear | Two small modular reactors (SMR) of **28.2 MW** each: LIVE 2026's peak with zero solar (48.9 MW) × 1.15, shared (`bridge/size_equipment.py`). Each: never below 50 % of its rating, ramps 5 %/min, quick 10 % steps, steam bypass for fast cuts, its own turbine inertia. Starting a module takes ~6 h, so only the daily planner decides how many run (one when the forecast peak × 1.1 fits in one) |
| Data center | Servers (IT): 10 MW in 2022, 15 MW in 2023, 20 MW in 2024, 25 MW in 2025, 30 MW in 2026 (`dream_city/settings/city.yaml` data_center:). Power = IT + cooling + overheads, a formula of the temperature |
| Critical loads | Hospital, police, town hall: backup generators, never shed |
| Other loads | School (never shed unless it is the fault), shopping mall |
| Storage | Flywheels: **26 MW** in 3 banks (lead 4 MW, two reserves of 11 MW), all spinning; speed 50–100 % of 16,000 rpm, normal 70 % (11,200 rpm). Battery: **10 MW / 20 MWh**; the brain keeps it at 50–60 % at rest, never below 30 % except in an emergency (10 %), and above 80 % only just before a planned need. After an event the battery refills the flywheels and the grid refills the battery; the grid also covers the flywheels' standby losses, keeps the lead bank within 65–75 %, and the reactor never runs above the need to park energy in a battery that is already at its target. Every datasheet number is in `bridge/settings/grid.yaml`, the battery rules in `smart_grid_ai/settings/brain.yaml` |
| Data | Three real years, 2022-2024 (Dream City dataset), plus generated years |

Load priority when shedding:
1. The data center (flexible): pause its training jobs (deferred, never cancelled; inference never pauses), then send it to its own generators.
2. The mall.
3. House tiles, one at a time, rotating.

The hospital, police, town hall and school are never shed (the school only if it is the fault).

## The math

### Two time resolutions

- Planning layer: 15-minute steps over five years (about 175,000 rows). Forecasting and scheduling use this.
- Event layer: 0.1-second steps for about 60 seconds after a disturbance. Frequency, flywheel and battery response use this.
- Data split by time: years 1–3 train, year 4 validation, year 5 test.

### Power balance (every timestep)

Storage is positive when discharging.

```latex
P_{nuclear} + P_{solar} - P_{curtailed} + P_{battery} + P_{flywheel} = P_{homes} + P_{critical} + P_{DC} - P_{shed}
```

Any mismatch ΔP drives frequency through the swing equation. Transmission losses are ignored at first.

### Swing equation (frequency)

```latex
2H \frac{d(\Delta f)}{dt} = \Delta P - D\,\Delta f
```

H is inertia in seconds, D is damping, all in per-unit. Solved numerically in NumPy (Euler or RK4). Right after a sudden loss, the rate of change of frequency is ΔP / 2H, so low-inertia (solar-heavy) grids fall faster. The flywheel's controller imitates inertia (synthetic inertia) by injecting power proportional to the rate of change of frequency.

### Sun and solar

```latex
\delta = 23.45^\circ \sin\left(\frac{360^\circ (284 + n)}{365}\right)
```

```latex
\sin\alpha = \sin\varphi \sin\delta + \cos\varphi \cos\delta \cos h
```

n = day of year, h = 15° × (solar hour − 12), φ = 37.6°. Clear-sky irradiance ≈ 1000 W/m² × sin α (zero when α ≤ 0). Actual irradiance = clear sky × cloud factor c(t), between 0 and 1, a random process whose mean depends on season. Power per house = 6 kW × (G / 1000) × 0.8.

### Weather and household load

```latex
T = 13 + 12\cos\left(\frac{2\pi (n - 200)}{365}\right) + \text{daily swing} + \text{noise}
```

```latex
P_{house} = \text{base} + \text{profile}(hour) + k_h \max(0, 18 - T) + k_c \max(0, T - 24) + \text{noise}
```

Below 18 °C homes heat, above 24 °C they cool. So raising the temperature slider must raise demand. Critical loads stay nearly flat.

### Data center

```latex
P_{DC} = (P_{inference} + P_{training}) \cdot PUE(T)
```

PUE (cooling overhead) is about 1.1–1.5 and rises on hot days. Training jobs are shiftable with deadlines.

### Storage

```latex
E_{flywheel} = \tfrac{1}{2} I \omega^2
```

Battery state of charge, kept between 10% and 90%:

```latex
SoC_{t+1} = SoC_t + \frac{\eta_c P_{charge} \Delta t}{E_{cap}} - \frac{P_{discharge} \Delta t}{\eta_d E_{cap}}
```

### Hand calculations Sandil does before coding

1. RoCoF for a 10% supply loss with H = 5 s versus H = 2 s, in Hz/s.
2. Sun elevation at solar noon over Houston (29.76° N) on day 172 and day 355, and one house's clear-sky output.
3. Usable flywheel energy fraction when slowing from ω\_max to ω\_max/2.
4. City sizing: SMR size, daily rooftop energy, solar farm and battery needed for data center growth.

## The code

### Current state of the repo

The app runs Dream City end to end: `python app.py`. The full folder map and the
commands are in README.md; how every part was built, in what order to read the
files, and questions to test understanding are in docs/walkthrough.md.

The grid brain (Sandil's project) was built in five stages, then put inside the app (stage 6):

| Stage | Command | Output |
| --- | --- | --- |
| 1 | `python bridge/export_meter_log.py` | `smart_grid_ai/data_for_the_ai/`: the brain's only data |
| 2 | `python smart_grid_ai/nuclear_forecaster/train_nuclear_forecaster.py` | Algorithm 1, the nuclear-need forecast, and `smart_grid_ai/nuclear_forecaster/report/forecast_report.md` |
| 3 | `python bridge/size_equipment.py` | the equipment sizes |
| 4 | — | Algorithm 2, `smart_grid_ai/control_algorithm/control_algorithm.py` |
| 5 | `python bridge/run_stress_tests.py` | nine stress tests (with h2, one module tripping) and `bridge/stress_test_results/stress_test_report.md` |
| 6 | `python app.py` | the brain runs Dream City every simulated second, in REPLAY and LIVE (`bridge/control_room/`) |
| 7 | `python app.py` | a read-only Control Panel, a scrollable Graphs page, and the what-if: a copy of the world + brain re-run with other weather (`bridge/control_room/what_if.py`) |

THE BIG RULE: the city is a black box to the brain. Rule 6 below says how the code enforces it.

### Architecture rules

1. The simulation engine never imports Pygame. Pygame only draws whatever state the engine returns. This keeps the brain testable and lets a web front end replace Pygame later.
2. The city is data, not code: building types and counts live in a config file (city.yaml). Changing to 1,000 houses must be a one-line config change; a new building type (like a haunted house) is one new class.
3. Real code lives in a package; notebooks are only for exploring.
4. Every physics and ML module has tests.
5. Generated data and trained model files are not committed to git.
6. The grid brain sees only what a real power company sees.
   - `smart_grid_ai/` (all of it except its `tests/`) imports nothing from the project except `bridge.city_ai_messages`.
   - It reads only `smart_grid_ai/data_for_the_ai/`, `smart_grid_ai/settings/brain.yaml` and `bridge/settings/grid.yaml` (its own equipment's datasheets).
   - It talks to the world only through `MeterReading`, `GridStatus` and `Command`.
   - The world (`dream_city/`, including the simulated equipment in `dream_city/power_equipment/`) never imports the brain either, nor any `bridge` module except `bridge.city_ai_messages`; `bridge/run_stress_tests.py` and the app's `bridge/control_room/` wire them.
   - `smart_grid_ai/tests/test_black_box_rule.py` fails if any of this is broken.

### Folder layout

```
Smart Grid Simulator/
├── app.py                      # entry point: python app.py
├── dream_city/                 # THE CITY, the test world (a black box to the brain), with its power machines:
│   │                           # city_engine.py (the Virtual City Engine), run_modes.py (REPLAY / LIVE),
│   │                           # folders.py (every path Dream City uses)
│   ├── settings/               # city.yaml (Houston site + layout), dataset.yaml, solar.yaml
│   ├── data_to_train_the_city/ # build_dataset, validate_dataset, data card + figures
│   │                           # (raw_downloads/, clean_dataset/ are git-ignored)
│   ├── time_and_sky/           # town_location, simulation_clock, sun_and_moon, sunlight, moving_clouds
│   ├── town_map/               # city_layout, power_lines
│   ├── weather/                # live_weather, weather_generator, weather_lstm, weather_quality_checks,
│   │                           # weather_forecast_service, train_weather_lstm, trained_model/ (git-ignored)
│   ├── electricity_use/        # house_tiles, electricity_demand_mlp, data_center_power,
│   │                           # train_electricity_demand_mlp, show_house_tiles, trained_model/ (git-ignored)
│   ├── solar_panels/           # rooftop_solar.py
│   ├── power_equipment/        # the equipment (world side): nuclear_plant, battery, flywheels,
│   │                           # grid_frequency, breakers, grid_physics, datasheet_reader, world_simulation
│   ├── city_drawing/           # Pygame: camera and every drawing file of the town
│   └── tests/
├── smart_grid_ai/              # THE BRAIN (Sandil's AI): ai_data_loader.py, folders.py
│   ├── settings/               # brain.yaml (the brain's rules)
│   ├── data_for_the_ai/        # the brain's data, exported from the city (git-ignored)
│   ├── nuclear_forecaster/     # Algorithm 1: nuclear_forecaster, train_nuclear_forecaster,
│   │                           # trained_model/ (git-ignored), report/ (forecast_report.md + figures)
│   ├── control_algorithm/      # Algorithm 2: control_algorithm
│   └── tests/                  # includes test_black_box_rule.py (rule 6)
├── bridge/                     # THE BRIDGE, everything that joins the two: city_ai_messages.py (the
│   │                           # brain <-> world messages), export_meter_log, size_equipment,
│   │                           # run_stress_tests, folders.py
│   ├── settings/               # grid.yaml (equipment datasheets)
│   ├── control_room/           # the app's wiring (world <-> brain): city_meters, ai_data_feed, live_grid,
│   │                           # grid_report, what_if
│   ├── screens/                # Pygame: control_panel, graphs, grid_panels, controls_window
│   ├── stress_test_results/    # stress_test_report.md, logs/, figures/
│   └── tests/
└── docs/                       # PROJECT_BRIEF.md (this file), decisions.md, learning_log.md, walkthrough.md,
                                # file_moves_2026-11-28.md, screenshots/
```

### The app (Pygame)

Three tabs at the top: City, Graphs, Control Panel.

- City: animated day and night; click a house tile (100 homes) to see its homes, electricity demand, solar generation, panel size, sky above and size factor. Click the nuclear plant, the flywheel storage or the battery for their live numbers (modules running, setpoint, rpm and rad/s, charge against the 30 % reserve line). The GRID panel (bottom right) shows the frequency, every source, the demand, the balance and the brain's mode and last decision; the top bar shows the frequency. Scroll-wheel zoom; time is controlled only from the Control Panel.
- Graphs: one scrollable page of the last 24 simulated hours, one point a minute, every chart on the same time axis: supply (stacked) and demand (houses, data center, utilities, total); nuclear vs setpoint with floor and rated lines, rooftop solar produced and curtailed, the three flywheel speeds; battery charge and battery current (kA, # ASSUMPTION 1,000 V DC bus); the grid frequency; the weather (temperature, clouds + sunlight, rain + snow, wind). CONTROLS (top right) opens the what-if window.
- The what-if (`bridge/control_room/what_if.py`, `bridge/screens/controls_window.py`): the window shows the city in the chosen weather (cloud layer and shadows, rain, snow with white ground and roofs, haze/fog) and has TEMPERATURE, CLOUDS, WIND, RAIN and SNOW sliders (sunlight is a read-out). APPLY starts a COPY of the world and the brain from the live grid's snapshot ~24 h back (it saves one every 15 min) and re-runs to now in 30 s steps (the brain every 30 s, the fast loop at its settled value: `GridEquipment.coarse_step`), ~5 s, then follows the real clock. Temperature shifts every hour by the same difference (keeps day and night); clouds, rain, snow and wind are held. The graphs show only the what-if under a banner until RESET TO REAL VALUES. The real city, Control Panel and brain log never change (tested byte for byte).
- The brain runs every simulated second with 0.1 s physics, like the stress tests (`bridge/control_room/live_grid.py`). If a frame can't keep up (a high speed), the clock slows itself and the screen says "brain-limited speed". The Control Panel shows the brain's last 5 decisions.
- Control Panel has three modes, in this order: REPLAY | LIVE | SCENARIO. PAUSE, −, speed, + and RESET work in REPLAY and LIVE. The logic is in `dream_city/run_modes.py`. Below them, read-only: current weather, the brain's forecast vs actual, today's energy (MWh), the plan, and the brain's last 5 decisions (`bridge/control_room/grid_report.py`).
- REPLAY (default): recorded weather and electricity plus the data center formula. Starts at `simulation.replay_start` (2022-01-01 00:00 Houston), and pressing REPLAY always restarts there. Pauses at the end of the data ("End of recorded data.").
- LIVE: starts at the laptop's clock (shown in its own zone, with Houston's time beside it). Weather from the weather LSTM, electricity from the demand model plus the data center formula. `python app.py --mode live --generator analog` uses analog days instead, for comparisons.
- Neither mode has weather sliders: the real city always runs on its own weather. Changing the weather is the what-if's job (on a copy).
- SCENARIO (coming soon, shown disabled): pick a date and time, set the sliders, and trigger events (house fire, building collapse, data center trip, cyber attack with fake meter data).

### Tech stack

Python, NumPy, pandas, Pygame, scikit-learn, PyTorch, pytest. Later: SQLite to log every timestep (written in raw SQL), and FastAPI if a web front end is added. An LLM is never in the control loop; at the end it may explain the brain's decisions from the log.

## Build phases

| Phase | Build | Sandil learns |
| --- | --- | --- |
| 0 | Walkthrough of existing code, this brief, ROADMAP.md, city.yaml | Reading code, git |
| 1 | Walking skeleton: engine.step() with fake numbers wired into the Pygame city | Separating engine and UI |
| 2 | Real weather, solar and loads; five years of synthetic data | Solar geometry, randomness, pandas |
| 3 | Grid physics: balance, swing equation, flywheel, battery, SMR ramp | Numerical ODEs, power systems |
| 4 | Graphs and Control Panel tabs | UI events, plotting |
| 5 | Forecasting ladder; LSTM must beat baselines on year 5 | Time-series ML, PyTorch |
| 6 | Brain v1: rules, load priority, shifting training jobs | Control logic, testing |
| 7 | Anomaly detection with injected faults | Unsupervised ML, evaluation |
| 8 | SQLite log, brain v2 optimizer, LLM explainer | SQL, optimization |

Headline result to aim for: how much smaller the battery can be when the brain shifts data center training into sunny hours.

## Working rules

How the project is built and learned:


- Teach, don't just build. Sandil must be able to change any part alone in a technical interview.
- Before each module, explain the concept and math, and ask Sandil to do the hand calculation first.
- Explain every code block: what it does and why. For key functions, let Sandil write the first attempt and then review it.
- Small steps, each ending with something visible and a commit Sandil makes himself.
- After each module, give a change request with no help (for example, "make it 1,000 houses" or "add a new building type").
- Record every design choice and the reason in docs/decisions.md.
- Sandil already knows Python, OOP, PyTorch, scikit-learn and LSTM theory; focus on applied practice, not basics.
- Push back when an idea is physically wrong, and explain why.
