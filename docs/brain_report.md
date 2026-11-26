# The grid brain under stress: eight scenarios, second by second

`python scripts/run_brain_scenarios.py` runs the grid brain (`grid_brain/control_algorithm.py`) in control of Dream City.

**The setup:**
- **The city:** the recorded 2024 hours from the REPLAY engine, drawn second by second, plus ±1 % of smooth, seeded noise on every meter.
- **The equipment** (`grid_assets/`, sized by `scripts/size_grid.py`):
  - a 40.6 MW reactor (floor 20.3 MW);
  - a 3 MW / 3 MWh battery;
  - 24 MW of flywheels in 3 banks.
- **The talk between them:** the brain sees only meter readings and the equipment's status, and answers with a command once a second. The machines move in 0.1 s steps.

## Scorecard

Safety-limit breaks are seconds spent outside a limit, and they must be 0. The limits:
- frequency inside the 59.5–60.5 Hz safe band;
- flywheel speed inside 50–100 %;
- battery inside 10–90 % and within its rating;
- no blackout.

| Scenario | Lowest Hz | Highest Hz | Worst RoCoF over 0.5 s (Hz/s) | Not delivered (kWh) | Who was cut, how long | Solar curtailed (kWh) | Reactor: ramped (MW), steam dumped (MWh) | Safety breaks |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| a) Normal summer day | 59.96 | 60.03 | -0.04 | 0 | nobody | 0 | 180, 0.0 | **0** |
| b) Normal winter day | 59.97 | 60.03 | -0.05 | 0 | nobody | 5,593 | 129, 0.0 | **0** |
| c) Fault in house tile 7 | 59.77 | 60.22 | +0.66 | 243 | house tile 7 (isolated) 30 min | 0 | 25, 0.0 | **0** |
| d) Data center drops to 10 % | 59.92 | 60.44 | +0.89 | 0 | nobody | 6,815 | 35, 3.0 | **0** |
| e) A cloud passes | 59.96 | 60.15 | +0.27 | 0 | nobody | 7,395 | 10, 0.0 | **0** |
| f) Fault inside the hospital | 59.81 | 60.17 | +0.43 | 1 | hospital (isolated) 30 min | 0 | 25, 0.0 | **0** |
| g) Fault inside the school | 59.86 | 60.10 | +0.26 | 76 | school (isolated) 30 min | 0 | 22, 0.0 | **0** |
| h) Nuclear plant trip | 59.73 | 60.23 | +0.98 | 16,345 | data center on its generators 120 min; mall (shed) 120 min; house tile 6 (shed) 117 min; house tile 7 (shed) 117 min; house tile 8 (shed) 117 min; and 21 more | 0 | 8, 0.0 | **0** |

**Energy not delivered** counts customers with no power at all: neither the grid nor their own generators. A protected building on its generators, or the data center on its own, is served.

**RoCoF** is measured like a protection relay does, as the frequency change over the last 0.5 s.

## a) Normal summer day

*the 2024 peak day: 35.3 MW of demand at 17:00, 39.7 C*

![Normal summer day](figures/brain/a.png)

- Frequency stayed between **59.96** and **60.03 Hz**; the reactor ran between 24.8 and 34.7 MW.
- Energy not delivered: **0 kWh**; carried by backup generators: 0 kWh; data center computing deferred: 0 kWh.
- Rooftop solar curtailed: 0 kWh. Steam dumped: 0.0 MWh.
- Nothing to decide beyond the daily plan: the reactor, the battery and the flywheels followed the town all day without a single switching action.

## b) Normal winter day

*the January 2024 freeze: -7.1 C at 06:00; 6 sunny hours below the reactor's floor*

![Normal winter day](figures/brain/b.png)

- Frequency stayed between **59.97** and **60.03 Hz**; the reactor ran between 20.3 and 28.9 MW.
- Energy not delivered: **0 kWh**; carried by backup generators: 0 kWh; data center computing deferred: 0 kWh.
- Rooftop solar curtailed: 5,593 kWh. Steam dumped: 0.0 MWh.
- 9 decisions logged (full log: `docs/brain_logs/b.txt`). The first ones after the daily plan:

```
11:50:35 curtailing rooftop solar: 1.7 MW (battery full, reactor at its 20.3 MW floor)
15:09:35 curtailing rooftop solar ended after 198 min (peak 3.0 MW, 5.58 MWh)
15:09:47 curtailing rooftop solar: 0.5 MW (battery full, reactor at its 20.3 MW floor)
15:16:49 curtailing rooftop solar ended after 6 min (peak 0.7 MW, 0.01 MWh)
15:18:36 curtailing rooftop solar: 0.5 MW (battery full, reactor at its 20.3 MW floor)
15:20:20 curtailing rooftop solar ended after 1 min (peak 0.6 MW, 0.00 MWh)
```

## c) Fault in house tile 7

*+5 MW sudden jump at the evening peak; the crew fixes it 30 min later*

![Fault in house tile 7](figures/brain/c.png)

- Frequency stayed between **59.77** and **60.22 Hz**; the reactor ran between 30.2 and 34.8 MW.
- Energy not delivered: **243 kWh**; carried by backup generators: 0 kWh; data center computing deferred: 0 kWh.
- Rooftop solar curtailed: 0 kWh. Steam dumped: 0.0 MWh.
- 4 decisions logged (full log: `docs/brain_logs/c.txt`). The first ones after the daily plan:

```
18:00:01 isolated house tile 7: +5.0 MW jump, 17.7x normal
18:30:01 restored house tile 7 after 30 min (0.30 MW, room 9.1 MW)
```

## d) Data center drops to 10 %

*the hottest hour of 2024 (40.4 C), like the July 2024 Virginia load loss; it comes back at 16:00 over 10 min*

![Data center drops to 10 %](figures/brain/d.png)

- Frequency stayed between **59.92** and **60.44 Hz**; the reactor ran between 12.0 and 31.6 MW.
- Energy not delivered: **0 kWh**; carried by backup generators: 0 kWh; data center computing deferred: 0 kWh.
- Rooftop solar curtailed: 6,815 kWh. Steam dumped: 3.0 MWh.
- 6 decisions logged (full log: `docs/brain_logs/d.txt`). The first ones after the daily plan:

```
15:00:01 curtailing rooftop solar: 7.0 MW (battery charging, reactor at its 20.3 MW floor)
15:00:01 steam bypass below the reactor's floor: 9.8 MW (no rooftop solar left to curtail)
16:04:18 steam bypass below the reactor's floor ended after 63 min (peak 9.8 MW, 6.93 MWh)
16:06:42 curtailing rooftop solar ended after 66 min (peak 7.0 MW, 6.82 MWh)
```

## e) A cloud passes

*the sunniest noon of 2024 (9.3 MW of rooftop solar): -80 % in 60 s, back after 15 min*

![A cloud passes](figures/brain/e.png)

- Frequency stayed between **59.96** and **60.15 Hz**; the reactor ran between 18.4 and 22.9 MW.
- Energy not delivered: **0 kWh**; carried by backup generators: 0 kWh; data center computing deferred: 0 kWh.
- Rooftop solar curtailed: 7,395 kWh. Steam dumped: 0.0 MWh.
- 5 decisions logged (full log: `docs/brain_logs/e.txt`). The first ones after the daily plan:

```
11:30:01 curtailing rooftop solar: 1.9 MW (battery charging, reactor at its 20.3 MW floor)
12:31:26 curtailing rooftop solar ended after 60 min (peak 4.6 MW, 2.15 MWh)
12:46:57 curtailing rooftop solar: 0.2 MW (battery charging, reactor at its 20.3 MW floor)
```

## f) Fault inside the hospital

*+3 MW at the evening peak; the crew fixes it 30 min later*

![Fault inside the hospital](figures/brain/f.png)

- Frequency stayed between **59.81** and **60.17 Hz**; the reactor ran between 30.2 and 34.8 MW.
- Energy not delivered: **1 kWh**; carried by backup generators: 209 kWh; data center computing deferred: 0 kWh.
- Rooftop solar curtailed: 0 kWh. Steam dumped: 0.0 MWh.
- 4 decisions logged (full log: `docs/brain_logs/f.txt`). The first ones after the daily plan:

```
18:00:01 isolated hospital: +3.0 MW jump, 8.5x normal (it runs on its backup generators in 10 s)
18:30:01 restored hospital after 30 min (0.40 MW, room 9.1 MW)
```

## g) Fault inside the school

*+2 MW on a school morning; the crew fixes it 30 min later*

![Fault inside the school](figures/brain/g.png)

- Frequency stayed between **59.86** and **60.10 Hz**; the reactor ran between 24.7 and 26.2 MW.
- Energy not delivered: **76 kWh**; carried by backup generators: 0 kWh; data center computing deferred: 0 kWh.
- Rooftop solar curtailed: 0 kWh. Steam dumped: 0.0 MWh.
- 4 decisions logged (full log: `docs/brain_logs/g.txt`). The first ones after the daily plan:

```
10:00:01 isolated school: +2.0 MW jump, 15.4x normal
10:30:01 restored school after 30 min (0.14 MW, room 9.1 MW)
```

## h) Nuclear plant trip

*the reactor trips at the evening peak and stays off*

![Nuclear plant trip](figures/brain/h.png)

- Frequency stayed between **59.73** and **60.23 Hz**; the reactor ran between 0.0 and 33.4 MW.
- Energy not delivered: **16,345 kWh**; carried by backup generators: 50,195 kWh; data center computing deferred: 0 kWh.
- Rooftop solar curtailed: 0 kWh. Steam dumped: 0.0 MWh.
- 51 decisions logged (full log: `docs/brain_logs/h.txt`). The first ones after the daily plan:

```
18:00:01 REACTOR TRIPPED: the armed scheme sent the data center to its own generators; storage holds the grid
18:00:01 shed mall (0.50 MW), the reactor is tripped
18:00:01 shed house tile 1 (0.25 MW), the reactor is tripped
18:00:01 shed house tile 2 (0.26 MW), the reactor is tripped
18:00:01 shed house tile 3 (0.31 MW), the reactor is tripped
18:00:01 shed house tile 4 (0.28 MW), the reactor is tripped
18:00:01 shed house tile 5 (0.27 MW), the reactor is tripped
18:00:01 shed house tile 6 (0.34 MW), the reactor is tripped
18:00:01 shed house tile 7 (0.32 MW), the reactor is tripped
18:00:01 shed house tile 8 (0.27 MW), the reactor is tripped
18:00:01 shed house tile 9 (0.37 MW), the reactor is tripped
... 38 more in the full log
```
