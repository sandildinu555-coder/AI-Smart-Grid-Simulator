# Smart Grid Project – Project Plan

> This file is the project brief for Claude Code. Read all of it before touching any code. It comes from Sandil's planning sessions with Claude, so it is the source of truth for what we are building and how to work with Sandil.

## Vision

A SimCity-style app showing a simulated Kentucky town. An AI brain keeps supply and demand balanced, holds grid frequency at 60 Hz, detects anomalies and keeps the grid running without a blackout.

## The city

- 2,000 houses with rooftop solar, shown as 20 tiles (each tile = 100 homes)
- Small modular nuclear reactor (SMR) for 24/7 baseload
- AI data center that grows in steps (10 → 15 → 20 MW)
- Hospital, police, school, town hall, shopping mall
- Flywheel (seconds), small battery (minutes), plus nuclear ramp-up (slow)

## The brain: two jobs

1. Balance. Keep supply equal to demand and frequency at 60 Hz. Use weather forecasts to plan ahead: more nuclear on cloudy days, flywheels ready on sunny days.
2. Anomalies. Physical events (fire, building collapse, data center trip) are caught instantly by physics rules. Sneaky events (cyber attacks, fake meter readings) are caught by ML anomaly detection.

## Emergency response

1. Isolate the faulty part.
2. Cover the gap with flywheel, then battery.
3. Shed low-priority load if needed. Tier 1 is never cut (hospital, police). Tier 2: homes, school, town hall. Tier 3: mall. Data center training jobs can be delayed.

## Data

Five years of realistic synthetic data: weather, four seasons, solar, household and data center demand. Split by time so every split covers all seasons.

## ML models

- Forecasting ladder: seasonal-naive baseline, then gradient boosting, then LSTM (PyTorch)
- Anomaly detection: thresholds, Isolation Forest, LSTM autoencoder
- No LLM in the control loop; an optional LLM copilot that explains decisions comes at the end
- PhysicsNeMo: optional stretch goal only

## The app

Three tabs at the top:

- City: animated, with day and night. 1 real minute = 1 sim hour. Click a house tile to see its live power use.
- Graphs: supply vs demand, frequency, reactor output, flywheel speed, battery charge.
- Control Panel: live mode to change current conditions, and scenario mode to pick a date and time and set sliders for cloud, rain, wind and temperature (0–100).

Tech: Python and Pygame, all in one language. The simulation engine and the Pygame drawing code stay in separate files, so a web front end (FastAPI) could replace Pygame later without touching the engine. SQLite logs history later.

## Build approach: walking skeleton

Day 1: rough city screen plus a tiny engine sending fake numbers, connected end to end. Then add the real parts one by one (sun, houses, power balance, flywheel, battery, forecasting, anomalies) and see each appear in the city as it lands.

## Teaching rules

Concept and math first, then build together with every block explained, then an interview drill where Sandil changes the code alone, then write the decision into docs/decisions.md.

## Next steps

1. Guided walkthrough of the existing code, one file at a time, starting with city\_app.py. Sandil explains each file back before moving on.
2. Commit this CLAUDE.md, then add ROADMAP.md and config/city.yaml.
3. Build the walking skeleton.
4. Hand calculations: RoCoF, sun elevation, flywheel energy fraction, city sizing.

## Full brief for Claude Code

This section explains the project from zero, so a new Claude Code session can work on it without seeing the planning chat. Read it fully before touching code.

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
| Location | Kentucky, near Berea (latitude 37.6° N) |
| Grid frequency | 60 Hz nominal |
| Houses | 2,000, each with 6 kW rooftop solar; drawn as 20 tiles of 100 homes |
| Nuclear | One small modular reactor (SMR), runs near full output 24/7, ramps slowly |
| Data center | 10 MW in year 1, 15 MW in year 2, 20 MW from year 3 |
| Critical loads | Hospital, police |
| Other loads | School, town hall, shopping mall |
| Storage | Flywheel (seconds) and small battery (minutes) |
| Data | Five simulated years, four seasons |

Load priority when shedding: Tier 1 never cut (hospital, police). Tier 2: homes, school, town hall. Tier 3: mall. Data center training jobs can be delayed but not cancelled; inference (live requests) cannot be delayed.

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
2. Sun elevation at solar noon over Berea on day 172 and day 355, and one house's clear-sky output.
3. Usable flywheel energy fraction when slowing from ω\_max to ω\_max/2.
4. City sizing: SMR size, daily rooftop energy, solar farm and battery needed for data center growth.

## The code

### Current state of the repo

The folder "Smart Grid Simulator" already exists, with git, a .venv and a .gitignore. It was started with AI help and Sandil does not yet fully understand it, so the first job is a guided walkthrough. Existing files:

| File | Likely role |
| --- | --- |
| main.py | PyCharm's default sample script (print\_hi). Not part of the app; safe to delete |
| city\_app.py | The real entry point (PyCharm run configuration "city\_app"). Pygame app: window, loop, drawing the city |
| world\_map.py | Layout of tiles and buildings |
| camera.py | Panning and zooming the view |
| simulation\_clock.py | Sim time, where 1 real minute = 1 sim hour |
| solar\_model.py | Sun position and solar irradiance |
| roof\_solar\_model.py | Rooftop panel output per house |
| test\_solar\_model.py, test\_roof\_solar\_model.py | Tests for the solar code |
| requirements.txt, README.md | Dependencies and description |

The roles above are guesses from file names; confirm them by reading the code. Keep what is solid, rewrite what is messy, and explain every change.

### Architecture rules

1. The simulation engine never imports Pygame. Pygame only draws whatever state the engine returns. This keeps the brain testable and lets a web front end replace Pygame later.
2. The city is data, not code: building types and counts live in a config file (city.yaml). Changing to 1,000 houses must be a one-line config change; a new building type (like a haunted house) is one new class.
3. Real code lives in a package; notebooks are only for exploring.
4. Every physics and ML module has tests.
5. Generated data and trained model files are not committed to git.

### Target folder layout

```
Smart Grid Simulator/
├── config/city.yaml
├── src/smart_grid/
│   ├── clock.py
│   ├── weather.py        # sun, clouds, temperature, rain, wind
│   ├── loads.py          # houses, critical loads, data center
│   ├── assets.py         # SMR, solar, battery, flywheel
│   ├── grid.py           # balance + swing equation
│   ├── engine.py         # one step() call advances the whole city
│   ├── forecasting/      # baseline, gradient boosting, LSTM
│   ├── anomaly/          # rules, Isolation Forest, LSTM autoencoder
│   └── brain/            # rules first, optimizer later
├── ui/                   # Pygame app: city, graphs, control panel
├── tests/
├── notebooks/
├── docs/decisions.md
├── ROADMAP.md
└── CLAUDE.md
```

### The app (Pygame)

Three tabs at the top: City, Graphs, Control Panel.

- City: animated day and night; click a house tile (100 homes) to see live power use, solar output and whether heating or cooling is on.
- Graphs: supply vs demand over time, frequency, reactor output, flywheel speed, battery charge, data center load.
- Control Panel, live mode: sliders for cloud, rain, wind, temperature (0–100) change conditions now; the city must react realistically.
- Control Panel, scenario mode: pick a date and time, set the sliders, and trigger events (house fire, building collapse, data center trip, cyber attack with fake meter data).

### Tech stack

Python, NumPy, pandas, Pygame, scikit-learn, PyTorch, pytest. Later: SQLite to log every timestep (written in raw SQL), and FastAPI if a web front end is added. An LLM is never in the control loop; at the end it may explain the brain's decisions from the log.

## Build phases

| Phase | Build | Sandil learns |
| --- | --- | --- |
| 0 | Walkthrough of existing code, CLAUDE.md, ROADMAP.md, city.yaml | Reading code, git |
| 1 | Walking skeleton: engine.step() with fake numbers wired into the Pygame city | Separating engine and UI |
| 2 | Real weather, solar and loads; five years of synthetic data | Solar geometry, randomness, pandas |
| 3 | Grid physics: balance, swing equation, flywheel, battery, SMR ramp | Numerical ODEs, power systems |
| 4 | Graphs and Control Panel tabs | UI events, plotting |
| 5 | Forecasting ladder; LSTM must beat baselines on year 5 | Time-series ML, PyTorch |
| 6 | Brain v1: rules, load priority, shifting training jobs | Control logic, testing |
| 7 | Anomaly detection with injected faults | Unsupervised ML, evaluation |
| 8 | SQLite log, brain v2 optimizer, LLM explainer | SQL, optimization |

Headline result to aim for: how much smaller the battery can be when the brain shifts data center training into sunny hours.

## Rules for Claude Code

- Teach, don't just build. Sandil must be able to change any part alone in a technical interview.
- Before each module, explain the concept and math, and ask Sandil to do the hand calculation first.
- Explain every code block: what it does and why. For key functions, let Sandil write the first attempt and then review it.
- Small steps, each ending with something visible and a commit Sandil makes himself.
- After each module, give a change request with no help (for example, "make it 1,000 houses" or "add a new building type").
- Record every design choice and the reason in docs/decisions.md.
- Sandil already knows Python, OOP, PyTorch, scikit-learn and LSTM theory; focus on applied practice, not basics.
- Push back when an idea is physically wrong, and explain why.
