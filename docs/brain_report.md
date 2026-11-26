# The grid brain under stress: nine scenarios, second by second

`python scripts/run_brain_scenarios.py` runs the grid brain (`grid_brain/control_algorithm.py`) in control of Dream City.

**The setup:**
- **The city:** the recorded 2024 hours from the REPLAY engine, drawn second by second, plus ±1 % of smooth, seeded noise on every meter.
- **The equipment** (`grid_assets/`, sized by `scripts/size_grid.py`):
  - a nuclear plant of 2 modules × 28.2 MW (each: floor 14.1 MW). The daily planner runs one module when the day's forecast peak fits in one, otherwise both;
  - a 10 MW / 20 MWh battery (the brain's rules: rest 50–60 %, normal floor 30 %, 10 % only in an emergency, avoid more than 80 %);
  - 26 MW of flywheels in 3 banks (4 + 11 + 11 MW), all spinning at 70 % (11,200 rpm).
- **The talk between them:** the brain sees only meter readings and the equipment's status, and answers with a command once a second. The machines move in 0.1 s steps.

## Scorecard

Safety-limit breaks are seconds spent outside a limit, and they must be 0. The limits:
- frequency inside the 59.5–60.5 Hz safe band;
- flywheel speed inside 50–100 %;
- battery inside 10–90 % and within its rating;
- no blackout.

| Scenario | Lowest Hz | Highest Hz | Worst RoCoF over 0.5 s (Hz/s) | Not delivered (kWh) | Who was cut, how long | Solar curtailed (kWh) | Reactor: ramped (MW), steam dumped (MWh) | Safety breaks |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| a) Normal summer day (2 modules) | 59.96 | 60.04 | -0.06 | 0 | nobody | 12,170 | 406, 0.0 | **0** |
| b) Normal winter day (2 modules) | 59.96 | 60.10 | +0.15 | 0 | nobody | 56,896 | 118, 16.8 | **0** |
| c) Fault in house tile 7 (2 modules) | 59.77 | 60.20 | +0.47 | 243 | house tile 7 (isolated) 30 min | 0 | 29, 0.0 | **0** |
| d) Data center drops to 10 % (2 modules) | 59.80 | 60.41 | +0.82 | 0 | nobody | 7,127 | 7, 11.2 | **0** |
| e) A cloud passes (2 modules) | 59.89 | 60.27 | +0.54 | 0 | nobody | 20,900 | 0, 4.5 | **0** |
| f) Fault inside the hospital (2 modules) | 59.83 | 60.13 | +0.32 | 1 | hospital (isolated) 30 min | 0 | 29, 0.0 | **0** |
| g) Fault inside the school (2 modules) | 59.88 | 60.11 | +0.21 | 76 | school (isolated) 30 min | 1,506 | 0, 0.0 | **0** |
| h) Nuclear plant trip (2 modules) | 59.71 | 60.08 | -0.57 | 8,898 | data center on its generators 120 min; mall (shed) 98 min; house tile 1 (shed) 66 min; house tile 2 (shed) 64 min; house tile 3 (shed) 64 min; and 17 more | 0 | 9, 0.0 | **0** |
| h2) One reactor module trips (2 modules) | 59.62 | 60.05 | -0.77 | 0 | data center training paused 72 min | 0 | 26, 0.0 | **0** |

## OLD vs NEW

OLD is stage 5's equipment: one 40.6 MW reactor (floor 20.3 MW), a 3 MW / 3 MWh battery and 24 MW of flywheels (4 + 10 + 10). NEW is today's. Same days, same events, same seeds.

| Scenario | Lowest Hz | Highest Hz | Worst RoCoF over 0.5 s (Hz/s) | Not delivered (kWh) | Who was cut, how long | Solar curtailed (kWh) | Reactor: ramped (MW), steam dumped (MWh) | Safety breaks |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| a) OLD | 59.96 | 60.03 | -0.04 | 0 | nobody | 0 | 180, 0.0 | **0** |
| a) NEW | 59.96 | 60.04 | -0.06 | 0 | nobody | 12,170 | 406, 0.0 | **0** |
| b) OLD | 59.97 | 60.03 | -0.05 | 0 | nobody | 5,593 | 129, 0.0 | **0** |
| b) NEW | 59.96 | 60.10 | +0.15 | 0 | nobody | 56,896 | 118, 16.8 | **0** |
| c) OLD | 59.77 | 60.22 | +0.66 | 243 | house tile 7 (isolated) 30 min | 0 | 25, 0.0 | **0** |
| c) NEW | 59.77 | 60.20 | +0.47 | 243 | house tile 7 (isolated) 30 min | 0 | 29, 0.0 | **0** |
| d) OLD | 59.92 | 60.44 | +0.89 | 0 | nobody | 6,815 | 35, 3.0 | **0** |
| d) NEW | 59.80 | 60.41 | +0.82 | 0 | nobody | 7,127 | 7, 11.2 | **0** |
| e) OLD | 59.96 | 60.15 | +0.27 | 0 | nobody | 7,395 | 10, 0.0 | **0** |
| e) NEW | 59.89 | 60.27 | +0.54 | 0 | nobody | 20,900 | 0, 4.5 | **0** |
| f) OLD | 59.81 | 60.17 | +0.43 | 1 | hospital (isolated) 30 min | 0 | 25, 0.0 | **0** |
| f) NEW | 59.83 | 60.13 | +0.32 | 1 | hospital (isolated) 30 min | 0 | 29, 0.0 | **0** |
| g) OLD | 59.86 | 60.10 | +0.26 | 76 | school (isolated) 30 min | 0 | 22, 0.0 | **0** |
| g) NEW | 59.88 | 60.11 | +0.21 | 76 | school (isolated) 30 min | 1,506 | 0, 0.0 | **0** |
| h) OLD | 59.73 | 60.23 | +0.98 | 16,345 | data center on its generators 120 min; mall (shed) 120 min; house tile 6 (shed) 117 min; house tile 7 (shed) 117 min; house tile 8 (shed) 117 min; and 21 more | 0 | 8, 0.0 | **0** |
| h) NEW | 59.71 | 60.08 | -0.57 | 8,898 | data center on its generators 120 min; mall (shed) 98 min; house tile 1 (shed) 66 min; house tile 2 (shed) 64 min; house tile 3 (shed) 64 min; and 17 more | 0 | 9, 0.0 | **0** |
| h2) NEW | 59.62 | 60.05 | -0.77 | 0 | data center training paused 72 min | 0 | 26, 0.0 | **0** |

**Energy not delivered** counts customers with no power at all: neither the grid nor their own generators. A protected building on its generators, or the data center on its own, is served.

**RoCoF** is measured like a protection relay does, as the frequency change over the last 0.5 s.

## a) Normal summer day

*the 2024 peak day: 35.3 MW of demand at 17:00, 39.7 C*

![Normal summer day](figures/brain/a.png)

- 2 reactor modules planned for the day.
- Frequency stayed between **59.96** and **60.04 Hz**; the plant ran between 28.2 and 35.6 MW.
- Energy not delivered: **0 kWh**; carried by backup generators: 0 kWh; data center computing deferred: 0 kWh.
- Rooftop solar curtailed: 12,170 kWh. Steam dumped: 0.0 MWh.
- 9 decisions logged (full log: `docs/brain_logs/a.txt`). The first ones after the daily plan:

```
10:22:52 curtailing rooftop solar: 2.4 MW (battery charging, reactor at its 28.2 MW floor)
15:20:52 curtailing rooftop solar ended after 297 min (peak 4.0 MW, 12.14 MWh)
15:21:03 curtailing rooftop solar: 0.9 MW (battery charging, reactor at its 28.2 MW floor)
15:27:29 curtailing rooftop solar ended after 5 min (peak 0.9 MW, 0.03 MWh)
15:28:34 curtailing rooftop solar: 0.2 MW (battery charging, reactor at its 28.2 MW floor)
15:30:56 curtailing rooftop solar ended after 1 min (peak 0.7 MW, 0.01 MWh)
```

## b) Normal winter day

*the January 2024 freeze: -7.1 C at 06:00; 6 sunny hours below the reactor's floor*

![Normal winter day](figures/brain/b.png)

- 2 reactor modules planned for the day.
- Frequency stayed between **59.96** and **60.10 Hz**; the plant ran between 25.5 and 29.6 MW.
- Energy not delivered: **0 kWh**; carried by backup generators: 0 kWh; data center computing deferred: 0 kWh.
- Rooftop solar curtailed: 56,896 kWh. Steam dumped: 16.8 MWh.
- 28 decisions logged (full log: `docs/brain_logs/b.txt`). The first ones after the daily plan:

```
03:29:25 steam bypass below the reactor's floor: 2.1 MW (no rooftop solar left to curtail)
06:43:53 steam bypass below the reactor's floor ended after 193 min (peak 2.4 MW, 2.95 MWh)
06:47:38 curtailing rooftop solar: 0.1 MW (battery charging, reactor at its 28.2 MW floor)
06:47:38 steam bypass below the reactor's floor: 0.5 MW (no rooftop solar left to curtail)
07:05:36 steam bypass below the reactor's floor ended after 17 min (peak 0.8 MW, 0.06 MWh)
07:05:39 curtailing rooftop solar ended after 17 min (peak 0.1 MW, 0.02 MWh)
07:05:47 curtailing rooftop solar: 0.1 MW (battery charging, reactor at its 28.2 MW floor)
07:06:23 steam bypass below the reactor's floor: 0.6 MW (no rooftop solar left to curtail)
07:09:33 curtailing rooftop solar ended after 3 min (peak 0.1 MW, 0.01 MWh)
07:09:33 steam bypass below the reactor's floor ended after 2 min (peak 0.8 MW, 0.01 MWh)
07:09:54 curtailing rooftop solar: 0.1 MW (battery charging, reactor at its 28.2 MW floor)
... 14 more in the full log
```

## c) Fault in house tile 7

*+5 MW sudden jump at the evening peak; the crew fixes it 30 min later*

![Fault in house tile 7](figures/brain/c.png)

- 2 reactor modules planned for the day.
- Frequency stayed between **59.77** and **60.20 Hz**; the plant ran between 30.4 and 36.7 MW.
- Energy not delivered: **243 kWh**; carried by backup generators: 0 kWh; data center computing deferred: 0 kWh.
- Rooftop solar curtailed: 0 kWh. Steam dumped: 0.0 MWh.
- 4 decisions logged (full log: `docs/brain_logs/c.txt`). The first ones after the daily plan:

```
18:00:01 isolated house tile 7: +5.0 MW jump, 17.7x normal
18:30:01 restored house tile 7 after 30 min (0.30 MW, room 18.5 MW)
```

## d) Data center drops to 10 %

*the hottest hour of 2024 (40.4 C), like the July 2024 Virginia load loss; it comes back at 16:00 over 10 min*

![Data center drops to 10 %](figures/brain/d.png)

- 2 reactor modules planned for the day.
- Frequency stayed between **59.80** and **60.41 Hz**; the plant ran between 11.9 and 32.1 MW.
- Energy not delivered: **0 kWh**; carried by backup generators: 0 kWh; data center computing deferred: 0 kWh.
- Rooftop solar curtailed: 7,127 kWh. Steam dumped: 11.2 MWh.
- 6 decisions logged (full log: `docs/brain_logs/d.txt`). The first ones after the daily plan:

```
15:00:01 curtailing rooftop solar: 7.0 MW (battery charging, reactor at its 28.2 MW floor)
15:00:01 steam bypass below the reactor's floor: 10.3 MW (no rooftop solar left to curtail)
16:07:43 steam bypass below the reactor's floor ended after 67 min (peak 16.3 MW, 11.24 MWh)
16:10:11 curtailing rooftop solar ended after 69 min (peak 7.0 MW, 7.13 MWh)
```

## e) A cloud passes

*the sunniest noon of 2024 (9.3 MW of rooftop solar): -80 % in 60 s, back after 15 min*

![A cloud passes](figures/brain/e.png)

- 2 reactor modules planned for the day.
- Frequency stayed between **59.89** and **60.27 Hz**; the plant ran between 24.3 and 28.2 MW.
- Energy not delivered: **0 kWh**; carried by backup generators: 0 kWh; data center computing deferred: 0 kWh.
- Rooftop solar curtailed: 20,900 kWh. Steam dumped: 4.5 MWh.
- 4 decisions logged (full log: `docs/brain_logs/e.txt`). The first ones after the daily plan:

```
11:30:01 curtailing rooftop solar: 3.9 MW (battery charging, reactor at its 28.2 MW floor)
12:08:17 steam bypass below the reactor's floor: 2.2 MW (no rooftop solar left to curtail)
```

## f) Fault inside the hospital

*+3 MW at the evening peak; the crew fixes it 30 min later*

![Fault inside the hospital](figures/brain/f.png)

- 2 reactor modules planned for the day.
- Frequency stayed between **59.83** and **60.13 Hz**; the plant ran between 30.3 and 36.6 MW.
- Energy not delivered: **1 kWh**; carried by backup generators: 209 kWh; data center computing deferred: 0 kWh.
- Rooftop solar curtailed: 0 kWh. Steam dumped: 0.0 MWh.
- 4 decisions logged (full log: `docs/brain_logs/f.txt`). The first ones after the daily plan:

```
18:00:01 isolated hospital: +3.0 MW jump, 8.5x normal (it runs on its backup generators in 10 s)
18:30:01 restored hospital after 30 min (0.40 MW, room 18.5 MW)
```

## g) Fault inside the school

*+2 MW on a school morning; the crew fixes it 30 min later*

![Fault inside the school](figures/brain/g.png)

- 2 reactor modules planned for the day.
- Frequency stayed between **59.88** and **60.11 Hz**; the plant ran between 27.1 and 28.2 MW.
- Energy not delivered: **76 kWh**; carried by backup generators: 0 kWh; data center computing deferred: 0 kWh.
- Rooftop solar curtailed: 1,506 kWh. Steam dumped: 0.0 MWh.
- 5 decisions logged (full log: `docs/brain_logs/g.txt`). The first ones after the daily plan:

```
10:00:01 isolated school: +2.0 MW jump, 15.4x normal
10:30:01 restored school after 30 min (0.14 MW, room 18.5 MW)
11:30:44 curtailing rooftop solar: 3.0 MW (battery charging, reactor at its 28.2 MW floor)
```

## h) Nuclear plant trip

*BOTH reactor modules trip at the evening peak and stay off*

![Nuclear plant trip](figures/brain/h.png)

- 2 reactor modules planned for the day.
- Frequency stayed between **59.71** and **60.08 Hz**; the plant ran between 0.0 and 35.3 MW.
- Energy not delivered: **8,898 kWh**; carried by backup generators: 50,115 kWh; data center computing deferred: 0 kWh.
- Rooftop solar curtailed: 0 kWh. Steam dumped: 0.0 MWh.
- 91 decisions logged (full log: `docs/brain_logs/h.txt`). The first ones after the daily plan:

```
18:00:01 REACTOR TRIPPED: the armed scheme sent the data center to its own generators; storage holds the grid
18:21:48 shed mall (0.49 MW), the reactor is tripped
18:21:48 shed house tile 1 (0.28 MW), the reactor is tripped
18:27:03 shed house tile 2 (0.30 MW), the reactor is tripped
18:27:03 shed house tile 3 (0.36 MW), the reactor is tripped
18:31:37 shed house tile 4 (0.34 MW), the reactor is tripped
18:31:37 shed house tile 5 (0.33 MW), the reactor is tripped
18:36:48 rotation: house tile 1 back on after 15 min, house tile 6 off (0.39 MW)
18:38:01 shed house tile 7 (0.38 MW), the reactor is tripped
18:38:01 shed house tile 8 (0.32 MW), the reactor is tripped
18:42:03 rotation: house tile 2 back on after 15 min, house tile 9 off (0.41 MW)
... 78 more in the full log
```

## h2) One reactor module trips

*ONE of the two running modules trips at the evening peak and stays off; the other carries on*

![One reactor module trips](figures/brain/h2.png)

- 2 reactor modules planned for the day.
- Frequency stayed between **59.62** and **60.05 Hz**; the plant ran between 18.1 and 35.2 MW.
- Energy not delivered: **0 kWh**; carried by backup generators: 0 kWh; data center computing deferred: 14,840 kWh.
- Rooftop solar curtailed: 0 kWh. Steam dumped: 0.0 MWh.
- 4 decisions logged (full log: `docs/brain_logs/h2.txt`). The first ones after the daily plan:

```
18:00:01 REACTOR MODULE 1 TRIPPED: the data center stays on the grid; the other module (28.2 MW now) and storage hold the grid
18:48:18 data center: pause training jobs (-12.9 MW within 30 s), 0.6 MW short (the battery can't carry the whole gap for long)
```
