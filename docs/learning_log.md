# Learning log

What Sandil learned in each phase of the Virtual City Engine, in plain words.
Newest at the bottom. Design choices and their reasons are in `docs/decisions.md`.

---

## Phase 0 · Clean years and no peeking at the test year

**The idea in one line:** a test only means something if nothing from the test year was used to build or tune what you're testing.

**What I learned:**
- **Where a year starts depends on whose clock you use.**
  - Houston's 2024 runs from 06:00 UTC on 1 January 2024 to 06:00 UTC on 1 January 2025.
  - If you cut years at UTC midnight, "2024" starts with six hours of Houston's 31 December 2023.
- **Daylight saving doesn't change a year's length.**
  - The March day loses an hour (23 h) and the November day gains one (25 h).
  - Over a whole year they cancel, so three years are still 1,096 × 24 = 26,304 hours.
- **"Fitting" is wider than training a model.**
  - Any number computed from the data and then baked into the data is fitted: a scale constant, an average, a mix of shares, a correction factor.
  - If it is computed with test-year data inside, the test year has leaked into training, even if no ML model has seen 2024 yet.
- **Fit on train, apply everywhere.** The constant k = target ÷ (average of the shape over the train hours) is computed on 2022–23 and then multiplied into every hour, 2024 included.
  - That is how 2024 keeps its own real difference: it used 2.2 % less.
  - If k had been fitted on all three years, part of that difference would have been averaged away.
- **A loose test can hide a leak.**
  - The weather factor was 1.0166 with 2024 inside and 1.0069 without it.
  - The old 1 % check still passed, so a check's tolerance should fit what it checks: here the config is the same calculation, rounded.
- **A leap year has 8,784 hours.** "kWh per year" can mean average power × 8,760 (13,541 for 2024) or the year's real total (13,578). State which one you mean.

**Still to do:** answer the three Phase 0 questions, write `season_for`, and make the small change.

---

## Data center · PUE and COP

- **COP (coefficient of performance)** = heat moved ÷ electricity used. A chiller with COP 5 moves 5 kW of heat out of the servers for every 1 kW it draws.
- **The ideal (Carnot) COP is T_cold ÷ (T_hot − T_cold), in kelvin.** The bigger the "lift" from the cold water to the hot outdoor air, the worse the COP. That's why the data center costs more to cool on hot afternoons. Real chillers reach about half the ideal.
- **Free cooling:** when the outdoor air is no warmer than the chilled water, no lift is needed. The chillers rest, and COP is effectively infinite.
- **PUE (power usage effectiveness)** = everything the data center draws ÷ what the servers (IT) draw. 1.0 would mean zero overhead. Ours is 1.09 in free cooling and up to 1.31 in the hottest hour.
- **The chain:** cooling = IT ÷ COP, so total = IT × (1 + 1/COP + 0.09), and PUE = 1.09 + 1/COP.

---

## How to change the data center later

Every number lives in `config/city.yaml` under `data_center:`. The code (`src/smart_grid/virtual_city_engine/data_center.py`) reads them; change the YAML, never the code.

Keep in mind three rules:
- data_center_kw = IT × PUE;
- PUE = 1 + fan_fraction + loss_fraction + other_fraction + 1/COP;
- COP = carnot_fraction × (chiller_target_c + 273.15) ÷ (temp + approach_c − chiller_target_c).

### The settings

| Setting | In plain words | Raise it → | Lower it → |
| --- | --- | --- | --- |
| `it_capacity_kw_by_year` | How many kW the servers draw in each Houston calendar year (full load, every hour) | `data_center_kw` grows in the same proportion. **PUE doesn't change**: every overhead is a share of IT | `data_center_kw` shrinks in proportion; PUE is the same |
| `chiller_target_c` | The temperature of the cold water the chillers make (18 °C) | Warmer water is easier to make: the "lift" shrinks, COP rises, and free cooling starts on warmer days. **PUE and `data_center_kw` fall** | Colder water is harder: **PUE and `data_center_kw` rise**, and fewer hours get free cooling |
| `approach_c` | How much hotter than the outdoor air the condenser's air is (5 °C) | The chiller sees hotter air: lift up, COP down. **PUE and `data_center_kw` rise**; free cooling needs colder days | **PUE and `data_center_kw` fall**; more hours of free cooling |
| `carnot_fraction` | How good the chiller is, as a share of the perfect (Carnot) machine. 0.5 = half as good as physics allows | Better chiller: COP up, cooling down. **PUE and `data_center_kw` fall** in the hours that need the chiller; free-cooling hours don't change | **PUE and `data_center_kw` rise** in those hours |
| `fan_fraction` | Fans and pumps, as a share of IT (0.03 = 3 %) | **PUE rises by exactly the change, every hour** (+0.01 → PUE +0.01); `data_center_kw` rises by IT × the change | PUE and `data_center_kw` fall the same way |
| `loss_fraction` | UPS and transformer losses, as a share of IT (0.05) | Same as fans: PUE rises by the change, every hour | Same, downwards |
| `other_fraction` | Lights and offices, as a share of IT (0.01) | Same as fans: PUE rises by the change, every hour | Same, downwards |

- The free-cooling PUE (the cheapest an hour can be) is 1 + fan + loss + other = 1.09 today.
- Free cooling happens when temp + `approach_c` ≤ `chiller_target_c`: today that means 13 °C or colder.

### Worked example 1: 2026 capacity 30,000 → 50,000 kW

- **Change:** `it_capacity_kw_by_year: {..., 2026: 50000}`.
- **PUE at 44.65 °C** stays **1.3074**, because PUE doesn't depend on how big IT is.
- **`data_center_kw` at 44.65 °C** = 50,000 × 1.3074 = **65,370.7 kW**, up from 39,222.4 kW at 30 MW.
- **Nothing in the CSV changes:** it only holds 2022–2024, and the app's clock stays inside those years, so 2026 isn't used yet.
- **Tests:** `test_capacity_by_year_and_a_missing_year_is_an_error` expects 30,000 for 2026; change it to 50,000.

### Worked example 2: carnot_fraction 0.5 → 0.6

- **COP at 44.65 °C** = 0.6 × 291.15 ÷ (44.65 + 5 − 18) = 0.6 × 291.15 ÷ 31.65 = **5.52**, up from 4.60.
- **PUE at 44.65 °C** = 1.09 + 1 ÷ 5.52 = **1.2712**, down from 1.3074.
- **At 10 MW:** 12,711.8 kW instead of 13,074.1 kW.
- **The first row** (21.86 °C, 10 MW) becomes 11,407.18 kW instead of 11,508.62 kW.
- Every hour above 13 °C gets cheaper; free-cooling hours stay at 1.09.

### After a change: re-run, in this order

```powershell
python scripts/build_dataset.py
```
```powershell
python scripts/validate_dataset.py
```
```powershell
.\.venv\Scripts\python.exe -m pytest
```

1. **`build_dataset.py`** recomputes `data_center_kw` and `total_kw` and runs its checks. The free-cooling check reads its minimum PUE from the config, so it adapts on its own.
2. **`validate_dataset.py`** should give exactly the same results: it compares `town_kw`, which doesn't include the data center, with ERCOT.
3. **`pytest`.** These tests check exact numbers and need their expected values updated after a change:

| Test (in `tests/virtual_city_engine/test_data_center.py`) | Checks | Breaks if you change |
| --- | --- | --- |
| `test_free_cooling_leaves_only_the_fixed_overheads` | PUE 1.09 at 0 °C and 13 °C | any `*_fraction`; `chiller_target_c` or `approach_c` (13 °C may stop being free cooling) |
| `test_the_hottest_hour_in_the_data` | 13,074 kW and PUE 1.31 at 44.65 °C | any setting except capacity |
| `test_the_first_row_by_hand` | COP 16.4306 and 11,508.62 kW | any setting except capacity |
| `test_one_number_in_one_number_out_and_arrays_stay_arrays` | COP [inf, 16.43, 4.60] | `chiller_target_c`, `approach_c`, `carnot_fraction` |
| `test_capacity_by_year_and_a_missing_year_is_an_error` | 10,000 for 2022, 20,000 for 2024, 15,000 / 30,000 for 2023 / 2026 | `it_capacity_kw_by_year` |
| `test_the_first_row` | the CSV's 11,508.62 and 14,731.7 kW | any setting (after the rebuild) |
| `test_pue_never_falls_as_it_gets_hotter` | PUE never falls; PUE at 50 °C is above 1.3 | only if PUE at 50 °C drops to 1.3 or below |
| `test_the_temperature_slider_moves_the_data_center` | PUE above 1.25 at 40 °C | only if that PUE drops to 1.25 or below |

`test_the_dataset_column_is_the_formula` and `test_replay_gives_the_datasets_data_center` compare the CSV with the formula, so they pass after any change once the CSV is rebuilt.

**The demand MLP does NOT need retraining.** Its targets are only `per_house_kw` and `business_kw`. It never sees the data center, `town_kw` or `total_kw`, so its 2024 MAE stays 0.1285 / 22.69.

### `cooling_cop`, line by line

**What COP is.** The coefficient of performance is the kW of heat a chiller moves per kW of electricity it uses. COP 5 means 1 kW of electricity carries 5 kW of server heat outside. Cooling power = IT ÷ COP, so a high COP means cheap cooling.

```python
s = settings()                                       # 1
temp = np.asarray(temp_c, dtype=float)               # 2
t_hot = temp + s["approach_c"]                       # 3
lift = t_hot - s["chiller_target_c"]                 # 4
cold_k = s["chiller_target_c"] + KELVIN              # 5
with np.errstate(divide="ignore", invalid="ignore"): # 6
    carnot = s["carnot_fraction"] * cold_k / lift    # 7
cop = np.where(lift <= 0, np.inf, carnot)            # 8
return float(cop) if cop.ndim == 0 else cop          # 9
```

1. **Read the numbers** from `config/city.yaml`, so nothing is hard-coded.
2. **Turn the input into a NumPy array**, so the same code works for one temperature or a whole year of them.
3. **The air the condenser actually feels:** the outdoor temperature plus the approach (5 °C).
4. **The lift:** how far "uphill" the chiller must pump heat, from the 18 °C water to that hot air. A *difference* of temperatures is the same in °C and in kelvin.
5. **The cold side in kelvin** (18 + 273.15 = 291.15 K).
   - The Carnot formula comes from thermodynamics, where temperature must count from absolute zero.
   - In °C a chiller making 0 °C water would get a COP of 0 × … = 0, which is nonsense.
   - In kelvin that water is 273.15 K, a real measure of the heat in it.
6. **Silence the divide-by-zero warning.** Where the lift is 0 or negative, line 7 divides by 0 or gives a meaningless number; line 8 throws those values away anyway.
7. **The real chiller's COP:** a fraction (0.5) of the ideal Carnot COP, T_cold ÷ lift.
8. **Free cooling.**
   - Where there is no lift, the outdoor air is already no warmer than the chilled water, so there's nothing to pump uphill: the outside air does the cooling for free.
   - Moving heat with zero electricity means an infinite COP, so we return `np.inf`, and `power_kw` turns IT ÷ ∞ into 0 kW of cooling.
   - `np.where` decides element by element, so a whole year mixes free and paid hours with no Python `if`.
9. **One number in, one number out;** an array in, an array out.

---

## Grid brain · the brain that runs the town (stages 1-5)

**The idea in one line:** the brain is a power company. It sees meters, forecasts and its own datasheets, never the city's insides. It must plan the day, hold 60 Hz every second, and survive faults without anyone being hurt.

**What I learned:**
- **A wall you can test is a wall that holds.**
  - `test_boundary.py` reads every brain file with Python's own parser: its imports, and the strings in its code.
  - It also imports the whole brain in a fresh Python and lists every module that got loaded.
  - It caught a real slip during the build: a report sentence named the city's config file.
- **The validation set must look like what the model will face.**
  - The data center grows every New Year. A model that predicts the *level* can only give back levels it has seen, so every level model ran 1.2–3.5 MW low all through 2024.
  - Predicting the *change vs the same hour last week* fixes it from the 8th of January on.
  - The validation months (Nov–Dec 2023) held no New Year, so they picked the wrong model. A backtest one year earlier, holding the 2023 New Year step, picked a change model without ever peeking at 2024.
- **Under + over = MAE.** Averaging the shortfall and the surplus over *all* hours splits the error into its dangerous side (asking the reactor for too little) and its wasteful side.
- **Who acts when depends on speed:**
  - spinning mass (inertia) acts instantly;
  - the flywheels' own droop acts within the second;
  - the brain's setpoints, once a second;
  - the battery within ~0.2 s of a setpoint;
  - the reactor's quick step in seconds, its ramp over minutes.
  - The brain's balance hands the gap from fast to slow units by itself.
- **RoCoF = P / (2 H S_base) × f0.** Losing 5 MW with 6.3 s of inertia on a 40.6 MW base falls about 0.6 Hz/s. After a reactor trip only 2.3 s are left: three times faster.
- **Storage can't hold every event: some need a pre-armed action.**
  - A reactor trip at the peak loses ~34 MW, more than the 24 MW of flywheels.
  - The brain *arms* a remedial action scheme: protection sends the data center to its own generators in the same instant.
  - Without it, the frequency collapses before any brain can act.
- **Opening a breaker at noon can make a shortage worse.** A house tile's inverters stop when its breaker opens (anti-islanding), so cutting a tile that is exporting also removes its solar. The brain never sheds an exporting tile.
- **Explicit Euler has a speed limit:** dt < 4H / (D + K). After a trip H is tiny, so the physics takes smaller steps, like slow motion for the fast moments.
- **Two bugs worth telling in an interview:**
  - *"Never happened" is not "not happening now".* ∞ is right for "seconds since the last switch" but wrong for "seconds in alarm". That one helper made a calm grid shed the data center.
  - *Feedback on a fast output oscillates.* A setpoint that chased the reactor's own output (moved in 2 s by the steam bypass) swung 6 → 22 → 8 MW. A target that depends only on the state fixed it.
- **Forecast errors size the battery.** The 99th-percentile hourly miss was 2.86 MW, so a 3 MW battery covers it, and the reactor's 4 MW quick step backs it up. The midday surplus is a different job: that energy is curtailed today, which is what the headline experiment (shifting data center training into sunny hours) will go after.

**Still to do:** redo the stage drills (the hand calculations at each STOP), then change one rule alone, e.g. "shed the school before the mall", and see which test fails first.

## Stage 6A: two reactor modules, a bigger battery, its rules, re-sized flywheels

**What changed:** the plant is now two 28.2 MW modules (sized to cover LIVE 2026 with zero solar), the battery is 10 MW / 20 MWh with the brain's own rules (rest 50–60 %, floor 30 %, 10 % only in an emergency, avoid > 80 %), and the flywheels are 26 MW (4 + 11 + 11) with a physical speed (16,000 rpm max).

**What I learned:**
- **Units that belong to someone else must not ride on a base.** The town's motor inertia was "0.3 s on the reactor's rating". The moment the plant grew, that number would have grown too: more motors because of a bigger reactor. In MW s (12.2) it belongs to the motors.
- **Two modules halve the floor only on days one module can carry.** In 2024 the data center is already 20 MW, so only 82 days fit one module; on the other 284 the floor is 28.2 MW, above the town's need in two hours out of three. Sizing for 2026 makes 2024 waste solar (and steam at night).
- **Starting a reactor takes hours, so it is a planning decision.** The planner, not the dispatcher, sets the module count. A module that synchronises loads up from 0 at its ramp instead of jumping to its 14.1 MW floor: a sudden 14 MW would be as big as a fault.
- **A big battery needs an energy rule, not just a power rule.** With 10 MW, "can the battery cover the gap right now?" is almost always yes, so the brain would drain it to 10 % and then shed everyone at once. Now the battery carries only what it could keep up for 60 minutes; the rest is cut at once, the data center first.
- **The energy chain has a direction.** Battery → flywheels (only above 30 %), grid → battery, never flywheel → battery. A flywheel that refills a battery just turns stored energy into losses at both ends.
- **E = ½ I ω²:** one Gen4 rotor at 16,000 rpm (1,676 rad/s) holds 33.3 kWh, so I = 2E / ω² = 85 kg m². At 70 % it spins 11,200 rpm and holds 49 % of that.
- **Count every kind of waste.** A reactor at its floor with its valves held part-closed for hours wastes steam exactly like the bypass; the scorecard now counts it.

## Stage 6B: the brain inside the app

**What changed:** `python app.py` now runs the grid brain every simulated second, in REPLAY and LIVE: the city's meters go to the brain, its commands go to the simulated equipment, and the frequency and flows come back to the screen.

**What I learned:**
- **A wall needs a door, and the door belongs to neither side.** The world and the brain still never import each other; `control_room/` is the one place that imports both, like a utility's SCADA system. The boundary test now checks both sides of the wall.
- **Hours vs seconds.** The engine thinks in hours, the physics in tenths of a second. An hour's average sits at its middle, so a straight line through the middles keeps every hour's energy right; a small smooth wiggle gives the flywheels something real to answer.
- **Never skip physics to keep up.** At high speeds the app can't simulate every second in real time. Skipping seconds would hide the very dips the brain is there to catch, so the clock waits for the grid instead ("brain-limited speed").
- **Sources = demand, up to the spinning mass.** Every second, what the sources give minus what the town draws is exactly the swing equation's imbalance: the energy the spinning mass gives or takes. It averages a few tens of kW on a 30 MW town.
- **A system must start cold.** On 1 Jan 2022 the forecaster has no week of history. A planner that can only forecast would crash; one that plans flat at what it measures, and lets feedback do the rest, keeps the lights on until the forecaster can take over.

## Stage 6C: no surplus parking, the lead's band, standby losses from the grid

**What I learned:**
- **Look at a whole day, not just the events.** The stress tests passed, but one ordinary day in the Graphs tab showed the reactor making 2 MW extra at the peak to charge a nearly full battery, and the lead flywheel drifting to 85 %.
- **A hidden leak: who pays for "standing still".** A flywheel holding its speed still draws ~2 % of its rating. Paying that from the battery meant grid → battery → flywheel, losing 12 % all day. The grid pays it directly now.
- **A cap on a noisy signal makes a noisy actuator.** Capping the reactor at this second's need made it chase every 1 % meter wiggle (4x more movement). Cap the smooth target instead, and let the fast storage take the wiggles.
- **Count everything once.** Adding the holding loss to the reactor's target AND letting the forecast-miss correction learn it too drifted the setpoint 0.5 MW high. Each correction must leave out what another already adds.
- **Size for the year you build for.** The 2026-sized plant wastes ~17,700 MWh in 2024 (hourly estimate) and nothing in LIVE 2026.

## Stage 7A: a read-only Control Panel, a Graphs page

**What I learned:**
- **A control room reads, it doesn't steer the weather.** Sliders that changed the real city's weather made the brain's tests meaningless: anything could happen at any moment. Now the panel shows what an operator sees: the weather, the forecast's error, today's energy and the plan.
- **Know what each number means.** The forecast check compares like with like: the brain forecasts "need" = net draw + curtailed solar, so that is what the meters are averaged into.
- **One rule, one place.** Rain or snow is decided by `split_precipitation` everywhere: the drawn weather, the engine, the graphs.
- **A floor isn't always a floor.** The nuclear output can sit below the reactor's 50 % floor while the steam bypass dumps the difference; the graph has to say whose floor it draws.

## Stage 7B: the what-if

**What I learned:**
- **Never touch the real thing: copy it.** A what-if starts from a deep copy saved ~24 h ago, with its own engine overrides. A byte-for-byte test of the real meter log proves the copy can't leak back.
- **Share what is only read.** Deep-copying the brain's years of meter data every 15 minutes would be slow; deepcopy's memo shares it, and a copy costs ~10 ms.
- **Quasi-steady state.** When the step (30 s) is far longer than a loop's time constant (0.09 s), use the loop's settled value instead of simulating it. This is how long-term power-system studies run hours in seconds.
- **Every fast loop goes in the settle.** I left the turbines' over-speed governor outside it, reacting to the last step's frequency, and the grid swung ±0.2 Hz every 30 s. A test with NO weather change caught it: the copy must follow the real run first, then change one thing.
- **A forecast can't know a surprise.** The brain keeps its real day plan in the what-if; its second-by-second dispatcher is what reacts.
- **Physics pushes back.** Snow at 30 °C falls as rain; the window says so instead of drawing it.
