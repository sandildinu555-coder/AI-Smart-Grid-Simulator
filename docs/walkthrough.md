# Dream City: a walkthrough of the build

This is the guide to everything built on the night of 23–24 November 2026, in the order it was built. Sandil chose *build first, learn the next day*. So each step below is written to be learned from cold:

- **what was built**;
- **the key math in plain words**;
- **which files to read, in what order**;
- **the results** (tables and figures);
- **three questions** to test your understanding.

Drills (functions to rewrite yourself) are collected at the end, together with every honest flag in one place.

How to use it:

1. Read one step.
2. Open the files in the order given.
3. Answer the three questions without looking.
4. Do that step's drill, if it has one.
5. Write anything that surprised you into `docs/learning_log.md`.

```powershell
.venv\Scripts\activate
```

```powershell
python app.py
```

```powershell
pytest
```

---

## The whole picture first

```
NASA POWER (weather) ─┐
ERCOT COAST profiles ─┴─► dream_city/data_to_train_the_city/build_dataset.py
                                   │
                                   ▼
                          dream_city/data_to_train_the_city/clean_dataset/*.csv         (step 0)
                                   │
                         ┌─────────┘
                         ▼
 dream_city/time_and_sky/, dream_city/weather/live_weather.py
   (town_location, simulation_clock, sunlight, live_weather)    the physics both sides need          (step 1)
 dream_city/electricity_use/house_tiles.py                      20 tiles share the town's demand     (step 2)
 dream_city/solar_panels/rooftop_solar.py                       every roof's PV output               (step 2)
 dream_city/electricity_use/electricity_demand_mlp.py           weather + time ─► kW                 (step 3)
 dream_city/city_engine.py                                      the whole town, hour by hour         (step 4)
 dream_city/weather/weather_generator.py (+ weather_lstm.py)    new years of weather                 (step 5)
                         │
                         ▼   CityState (numbers only)
 app.py + dream_city/city_drawing/ + bridge/screens/            Pygame draws it; never computes it
```

The rule behind the shape: **the engine never imports Pygame**. Everything outside `dream_city/city_drawing/` and `bridge/screens/` can be tested, scripted and later put behind a web API. Those two folders and `app.py` only draw.

---

## Step 0 · The Dream City dataset

**What was built.** A Kaggle-style hourly table for a 2,000-house Houston suburb, 2022–2024:

- **Source:** real Houston weather (NASA POWER) and real Texas load shapes (ERCOT COAST backcasted profiles), scaled to the town.
- **Output:** 26,304 rows in `dream_city/data_to_train_the_city/clean_dataset/dream_city_hourly_2022_2024.csv`, plus a facilities file.
- **Checks:** 20 run during the build. Six more in `validate_dataset.py` compare the result with outside sources.

**The key math, in plain words.**

- **Time.** Every row is one hour, stored by its start in UTC, so there are no daylight-saving gaps or duplicates. The years are Houston years: 2022-01-01 00:00 Central = 06:00 UTC.
  - The split is by Houston calendar date: **train 2022–2023 (17,520 h), test 2024 (8,784 h)**.
- **ERCOT's 15-minute values are kWh.** The kWh used in one hour equals the average kW over that hour, so an hour's kW = the sum of its four 15-minute kWh.
  - On daylight-saving days a local day has 92 or 100 intervals, not 96. The build counts forward from local midnight instead of trusting the clock labels.
- **Scaling = shape × level.**
  - ERCOT gives the shape (how use rises and falls).
  - Outside surveys give the level. EIA's average Texas home uses 13,752 kWh/yr; × 1.0069 for Houston's weather = **13,847 kWh/yr**. For the facilities, the level is CBECS kWh/ft² × floor area.
  - The houses are 72.2 % RESLOWR + 27.8 % RESHIWR (the share of each profile among ERCOT Coast customers).
- **Leakage.** Every fitted constant (house scale, facility scales, the mix, the weather factor) comes from **training dates only**.
  - With 2024 included, the weather factor was 1.0166. Houston's hottest year pushed it up, so the test year would have shaped the training data.

**Read, in order:**
1. `dream_city/settings/dataset.yaml`: sources, the split, the house count and target.
2. `dream_city/data_to_train_the_city/build_dataset.py`, in this order:
   - `load_config`;
   - `ercot_rows_to_utc` and `to_hourly_kw` (time);
   - `residential_weights` and `scale_houses`;
   - `scale_facilities`;
   - `fill_weather_gaps`;
   - `season_for`;
   - `run_checks`;
   - `main`.
3. `dream_city/data_to_train_the_city/README.md`: the data card (columns, sources, split, validation).
4. `dream_city/data_to_train_the_city/validate_dataset.py`: the six outside checks.

**Results.**
- All 20 build checks and all 6 validation checks pass.
- Sunlight is 1,729 kWh/m²/yr against NREL NSRDB's 1,756.
- Weather is within 0.9 °C and 22 % of rain of the IAH airport station.
- Hourly correlation with the real ERCOT Coast load is r = 0.938. That is *flagged as partly circular*, because our load is built from ERCOT's own profiles.

The full table is in the data card.

**Questions.**
1. The rows are stored in UTC but split on Houston dates. What would go wrong if the split were at 00:00 UTC on 1 January 2024?
2. Why does summing four 15-minute kWh values give the hour's *average kW*, not its kWh? And why does a daylight-saving day have 92 or 100 intervals?
3. The weather factor is "just one constant". Explain why fitting it with 2024 included still makes the 2024 test less blind.

**Drill:** `season_for` (see *Drills*).

---

## Step 1 · Houston, the sky, and replaying real weather

**What was built.**

- **The site.** The town became Dream City, Houston (29.76° N, 95.37° W, America/Chicago); `dream_city/settings/city.yaml` holds the site.
- **The sky** (`dream_city/time_and_sky/sunlight.py`): the sun, the clear sky, clouds, and a beam/diffuse split.
- **Live weather** (`dream_city/weather/live_weather.py`): the Control Panel sliders on top of a base weather that AUTO follows.
- **`ReplayWeather`** (`city_engine.py`): the real Houston hours at any moment, smoothly.

**The key math, in plain words.**

- **Where the sun is.** sin α = sin φ sin δ + cos φ cos δ cos h:
  - α is the sun's height;
  - φ is the latitude;
  - δ is the declination, about 23.45° × sin(360° (284 + n) / 365) on day n;
  - h is the hour angle, 15° per hour from solar noon.

  pvlib does the precise version (NREL's SPA).
- **Clear sky.** pvlib's Ineichen model gives the sunlight on a cloudless day (GHI, W/m²). It depends on the sun's height and the air's haze (Linke turbidity).
- **Clear-sky index k = measured GHI ÷ clear-sky GHI**, between 0 and 1. It says how much of the possible sunlight got through.
  - Replay keeps the *measured* sunlight as k × clear sky, so real cloudy hours stay exactly as cloudy as they were.
  - At dawn and dusk (clear sky under 20 W/m²) the ratio is noise, so it is carried over from the nearest daylight hour.
- **Kasten–Czeplak.** When a slider sets the cloud cover, sunlight is recomputed: GHI = clear × (1 − 0.75 C^3.4), with C the cloud fraction. Thin cloud barely dims the sun; overcast cuts it to about a quarter.
- **DISC** splits GHI into the direct beam (DNI) and diffuse sky light (DHI). Panels and shadows need both.
- **Smooth replay.** Each hourly value describes the whole hour, so it is placed at the hour's *middle* (t + 30 min), with straight lines in between.

**Read, in order:**
1. `dream_city/settings/city.yaml`: `site`, `simulation`, `weather`.
2. `dream_city/time_and_sky/town_location.py`, then `dream_city/time_and_sky/simulation_clock.py` (`SimulationClock`: Houston time, stays inside the data).
3. `dream_city/time_and_sky/sun_and_moon.py`: sun position, sunrise and sunset.
4. `dream_city/time_and_sky/sunlight.py`: `SkyModel.now`, `cloudy_sky`, `split_ghi`.
5. `dream_city/weather/live_weather.py`: `BaseWeather`, then `LiveWeather.step` (AUTO vs slider).
6. `dream_city/city_engine.py`: `clear_sky_hourly`, `clear_sky_index`, `ReplayWeather`.

**Results.**
- The astronomy tests were re-validated against USNO for Houston: sunrise and sunset within 1.5 minutes, solar noon within 1 minute.
- The flag: the tolerance was widened from 1.0 to 1.5 minutes. Around 21–22 September our sunsets (NREL SPA via pvlib) are 0.8–1.3 minutes later than USNO's, because the two algorithms treat refraction near the horizon differently.

**Questions.**
1. Work out the sun's height at solar noon over Houston on 21 June (δ ≈ 23.44°). The code says 83.7°. Then do 21 December.
2. Why does replay keep the measured sunlight as k × clear sky instead of recomputing it from the cloud percentage with Kasten–Czeplak?
3. Why put each hourly value at the hour's middle rather than its start?

---

## Step 2 · House tiles and rooftop solar per tile

**What was built.**

- **Tiles.** The 2,000 homes are drawn as 20 tiles. Each tile gets two seeded numbers from `dream_city/settings/city.yaml`:
  - a **size factor** (uniform 0.8–1.2): bigger or smaller homes;
  - a **panel size** (uniform 5–7 kW DC per home; mean 6 kW, the spec).
- **Rooftop PV.** The PVWatts/SAM chain computes every tile's output from a measured hour (`weather_for_hour`). `tile_hour` gives each tile's demand, solar and net load.

**The key math, in plain words.**

- **Sharing demand.** Tile i's share is w_i = homes_i × s_i ÷ Σ_j (homes_j × s_j). The shares sum to exactly 1, so the tiles always rebuild the town's total; tile demand = town kW × w_i.
- **Two house counts, never mixed.**
  - per-house kW = the dataset's `houses_kw` ÷ 2,000. That's the dataset's own count, fixed by how it was built.
  - town kW = per-house kW × the homes in the layout.

  So "make it 1,000 houses" halves the town, not the dataset.
- **PV chain.** Sunlight on the tilted panel (Perez transposition), then minus reflection losses at a slant (IAM). The cell then heats up (NOCT model), and every °C above 25 costs 0.24–0.30 % of power (`gamma_pmax` in `dream_city/settings/solar.yaml`). Finally the DC power goes through the inverter to AC.
- **Dawn hours.** The sun's position is averaged over the *sunlit part* of the hour, because at dawn the mid-hour sun can still be below the horizon while the hour's average sunlight is positive.
- **Net load = demand − solar.** Negative means the tile pushes power back into the grid.

**Read, in order:**
1. `dream_city/settings/city.yaml` (`house_tiles`) and `dream_city/settings/solar.yaml`.
2. `dream_city/electricity_use/house_tiles.py`, in this order:
   - `draw_size_factors`;
   - `normalize_size_factors`;
   - `town_houses_kw`;
   - `tile_demand_kw`;
   - `HouseTiles`;
   - `load_house_tiles`.
3. `dream_city/solar_panels/rooftop_solar.py`: `weather_for_hour`, then `RooftopSolarFleet.update` (skim `roof_power` for the PV chain).
4. `dream_city/city_engine.py`: `tile_hour`.
5. `dream_city/electricity_use/show_house_tiles.py`: the figure below.

**Results.** On 8 June and 16 January 2024 the 20 tiles rebuild the town's demand and solar to within 10⁻¹² kW every hour.

![Biggest and smallest tile, a summer and a winter day](../dream_city/electricity_use/figures/step2_tiles_summer_winter.png)

**Questions.**
1. Why must the shares w_i sum to 1, and what breaks in the app if they don't?
2. "Make it 1,000 houses" (one line in `dream_city/settings/city.yaml`): which numbers change, and which stay the same?
3. Why do the panel sizes come from a seeded draw rather than `random()` with no seed?

**Drill:** `normalize_size_factors`.

---

## Step 3 · The demand model: weather + time → kW

**What was built.**

- **The model.** `electricity_demand_mlp.py` predicts **one house's kW and the five facilities' kW** from the clock and the weather only, never from past demand. The engine must answer "what if it were 40 °C?" for weather that never happened, so it can't know that weather's past demand.
- **The training script.** `dream_city/electricity_use/train_electricity_demand_mlp.py` compares a ladder of models with an honest protocol and saves the winner to `dream_city/electricity_use/trained_model/demand_model.joblib`.

**The key math, in plain words.**

- **Degrees.** Homes heat below 18 °C and cool above 22 °C:
  - heating degrees H = max(0, 18 − T);
  - cooling degrees C = max(0, T − 22).

  The model sees them now and for the *mean temperature of the past 3, 24, 72 and 168 hours*, because buildings store heat and demand lags the weather.
- **Time as circles.** The hour, weekday and day of the year enter as (sin, cos) pairs, so 23:00 sits next to 00:00. Weekend and US-holiday flags are added.
- **Metrics** (y real, ŷ predicted):
  - MAE = mean |y − ŷ|;
  - RMSE = √mean (y − ŷ)², which punishes big misses more;
  - MAPE = mean |y − ŷ| ÷ y.
- **The ladder:**
  - profile baseline: the training average for that (hour of the day, weekend or not, season);
  - seasonal naive: the same hour one week earlier, ŷ_t = y_{t−168}. It uses real past demand, so it is a reference only;
  - HistGradientBoosting with monotonic constraints;
  - an MLP;
  - a **structured MLP**: demand = base + h1·H + h2·H² + c1·C + c2·C². A small network makes the five coefficients from everything else, each through softplus so none can be negative. The shape is then guaranteed: a hockey stick that never dips and never goes negative.
- **The slider test.** Sweep temperature from −10 to 45 °C with everything else fixed. Demand must never be negative, must only rise away from the comfort band, and must have no jumps.

**Read, in order:**
1. `dream_city/electricity_use/electricity_demand_mlp.py`, in this order:
   - `degrees`;
   - `make_features`;
   - `mae`, `rmse`, `mape`;
   - `ProfileBaseline`;
   - `BoostedDemand`;
   - `MLPDemand`;
   - `StructuredMLPDemand`;
   - `save` / `load`.
2. `dream_city/electricity_use/train_electricity_demand_mlp.py`: the docstring (the protocol), then `years`, `score`, `seasonal_naive`, `slider_test`, `main`.

**Results** (2024, never used for any choice; one house / five facilities):

| Model | MAE kW | MAPE % | Slider test |
| --- | --- | --- | --- |
| profile baseline | 0.298 / 49.1 | 20.9 / 6.8 | fail |
| seasonal naive (reference) | 0.288 / 46.5 | 19.3 / 6.4 | — |
| HistGradientBoosting | 0.123 / 21.1 | 8.1 / 2.9 | fail: jumps |
| MLP | 0.110 / 18.5 | 7.4 / 2.5 | fail: dips at 14.5 °C |
| **structured MLP (winner)** | 0.129 / 22.7 | 8.5 / 3.1 | pass |

![Slider test](../dream_city/electricity_use/figures/step3_slider_test.png)
![Two 2024 test weeks](../dream_city/electricity_use/figures/step3_test_weeks.png)

**Questions.**
1. The seasonal-naive forecast beats the profile baseline. Why can't the engine use it?
2. The plain MLP is the most accurate. Why did it lose, and when would you pick it anyway?
3. In the January 2024 freeze week the errors are large for a few hours. Which metric shows that more, MAE or RMSE, and why?

**Drills:** MAE/RMSE, the seasonal-naive baseline, the training windows.

---

## Step 4 · The Virtual City Engine drives the app

**What was built.** `VirtualCityEngine.state_at(t)` returns a `CityState` for the hour holding t:

- every tile's demand, solar and net;
- the five facilities;
- the data center and the reactor;
- **supply, demand and dP = supply − demand**.

The app draws it: the header, the tile inspector, the grid summary and the Control Panel readout. The sliders become engine overrides.

**The key math, in plain words.**

- **A slider scales the real hour; it doesn't replace it:** demand = recorded × model(weather with the slider) ÷ model(real weather). The real hour keeps its quirks, and the slider moves demand as far as the model says.
- **Thermal lag.** An override enters the weather *history* from the hour it is set. So 40 °C set at 09:00 raised house demand 2.6 → 3.9 → 4.8 → 5.4 → 5.9 MW over the following hours, as the 3- to 168-hour means caught up.
- **Supply = reactor + rooftop solar; demand = houses + facilities + data center.** The reactor (15 MW) and data center (10 MW) are placeholders until the grid physics arrives. dP > 0 means a surplus (frequency would rise).
- **Each hour is computed once and cached.** The app asks every frame (60 times a second). The cache key includes the mode and the overrides.

**Read, in order:**
1. `dream_city/city_engine.py`, in this order:
   - `CityState`;
   - `VirtualCityEngine.__init__`;
   - `set_override`;
   - `_with_overrides`;
   - `_compute`;
   - `state_at`.
2. `app.py`: `main` → `sync_overrides`, then the frame loop (search for `state_at`).
3. `bridge/screens/control_panel.py`: `handle_event`, `_draw_readout`.

**Results.** The app runs end to end. Replay costs about 14 ms per new hour, and start-up about 3 s.

![The app on the engine](screenshots/step4_app_city.png)

**Questions.**
1. Why a *ratio* (recorded × model ÷ model) instead of simply the model's prediction when a slider moves?
2. What would go wrong if the cache key left out the overrides? And if it left out the mode?
3. dP is about +7 MW on a sunny June afternoon. What would the grid brain have to do with that surplus, given the components in docs/PROJECT_BRIEF.md?

---

## Step 5 · The weather generator and generate mode

**What was built.** Replay can only show 2022–2024 as they happened. To test the grid brain on weather that never happened, the engine can now **generate** new years with Houston's climate. Two generators were built, both fitted on **2022–2023 only**:

1. **Analog days** (the baseline, `weather_generator.py`): a new year stitched from real training days.
2. **An LSTM** (`weather_lstm.py`): predicts a probability distribution for the next hour, samples it, and feeds the sample back in.

`weather_quality_checks.py` judges them, and `dream_city/weather/train_weather_lstm.py` trains and judges them. In the app, LIVE mode runs on the LSTM's weather (`--generator analog` for the baseline). *(Update, 25 Nov 2026: the REAL / ANALOG / LSTM buttons were replaced by the REPLAY / LIVE / SCENARIO modes; see docs/decisions.md.)*

**The key math, in plain words.**

**Analog days.**
- For each new day, the candidates are the training days within ±15 days of the same date ("the same season", either year).
- **Continuity** is the k-nearest-neighbour bootstrap (Lall & Sharma, 1996). Compare how the day we just generated *ended* (its last 3 hours of temperature, humidity and cloud) with how the day *before* each candidate ended.
  - Keep the k = √n closest and pick one with probability ∝ 1/rank.
  - The new day then follows a day that looked like ours.
- **Days are Houston standard-time days** (UTC−6 all year): weather follows the sun, not daylight saving, and every such day has exactly 24 hours.
- **Sunlight is copied as k, not W/m²**: new sunlight = the source day's k × the new date's clear sky. The sun rises on the new date's schedule and can never beat the clear sky.

**The LSTM, an autoregressive sampler.**
- An LSTM reads hour t's weather plus hour t+1's calendar: the time of day and year as circles, and the clear-sky sun.
- It outputs a probability distribution for every value of hour t+1. We draw one sample and feed it back in as the next "current hour". Like a language model writing word by word, it writes a year hour by hour.
- **Each value's distribution keeps physics true by construction:**

  | Value | Modelled as | So it can't |
  | --- | --- | --- |
  | temperature | mixture of 3 Gaussians | — |
  | humidity, cloud | mixture on logit(x / 100) | leave 0–100 % |
  | rain | P(wet) (Bernoulli), then a mixture on log(mm) | go negative; it is mostly dry |
  | sunlight | mixture on logit(k), sun = k × clear sky | shine at night or beat the clear sky |
  | wind | mixture on log(m/s) | go negative |

  A **mixture** of Gaussians (a "mixture density network") can be skewed or two-humped, for example "clear or overcast, rarely in between".
- **The chain.** Within one hour the values are drawn in order: temperature → humidity → cloud → rain → sun → wind. Each head sees the values already drawn for that hour, so a rainy hour gets its clouds and dim sun *in the same hour*.
- **Training is maximum likelihood with teacher forcing.** The network always sees the *real* previous hour, and the loss is the negative log-likelihood (NLL) of the real next hour.
  - Epochs were chosen by the NLL on 2023 (validation).
  - Then the model was refitted on 2022–2023.
- **Anomalies.** Temperature, humidity, cloud and wind are modelled as departures from a smooth *normal* for that hour of that day of the year.
  - The normal is a least-squares fit of 35 waves: 1–2 cycles a year × 1–3 cycles a day.
  - This is the classic weather-generator trick (Richardson, 1981): the seasons come from the normal; the LSTM only makes the departures.
- **Drift and its calibration: the most important lesson of this step.**
  - When generating, the network is fed its *own* samples, and small errors compound.
  - Temperature's hour-to-hour persistence is ρ ≈ 0.99, so a one-step bias b piles up towards b ÷ (1 − ρ) ≈ 100 b.
  - The measured bias was b = +0.0165 standard deviations per hour, far too small to notice in the NLL, yet it made whole generated years about 2 °C too warm.
  - The fix: after training, measure each head's average one-step error on the *training* hours and subtract it when sampling. For the rain-or-not head, apply a logit shift so the average P(wet) equals the real share of wet hours.
- **Guard rails.** Each drawn value stays within the training years' range ± 0.5 standard deviations, so one freak tail draw can't feed back into a runaway.
- **Speed.** Sampling runs the trained weights in NumPy (`lstm_step`, `head_forward`). A test checks it matches PyTorch to 10⁻⁶. NumPy's per-call cost on 64-wide matrices is a fraction of PyTorch's: a year takes about 4 s instead of 16 s.

**Judging a generator.**
- A generator is not a forecaster: its 8 July 2024 is a different day from the real one (Hurricane Beryl).
- An hour-by-hour RMSE against 2024 would reward a generator that outputs the *average* weather every day, which is no weather at all.
- So we compare **climate statistics**:
  - monthly means and extremes;
  - the daily cycle;
  - wet days (≥ 1 mm);
  - solar totals;
  - heat waves (≥ 3 days at or above the training years' 90th-percentile daily maximum).
- One real year is one draw of the weather, so we generate **20 years** per generator and ask whether real 2024 falls inside their **5–95 % band**. Real 2022 and 2023 show how much two real years differ.

**Generate mode in the engine.**
- `GeneratedWeather` wraps either generator. It makes one Houston calendar year at a time (seed + year, so the same seed always gives the same years), plus a lead week, because the demand model looks back 168 hours.
- It replays a generated year exactly like a real one (`ReplayWeather`).
- Demand comes from the demand model, and the facilities split their total by their training-years shares.
- Since 25 Nov 2026 the Control Panel's LIVE mode uses generate mode on the LSTM (`python app.py --mode live`; `--generator analog` for the baseline). REPLAY is the recorded hours. The engine no longer keeps generate mode inside 2022-2024, so LIVE can run on today's date.

**Read, in order:**
1. `dream_city/weather/weather_generator.py`, in this order:
   - `weather_table`;
   - `check_training_only` and `training_rows` (the 2024 guard);
   - `enforce_physics`;
   - `year_span`;
   - `AnalogDaysGenerator` (`__init__`, `candidates`, `_pick`, `generate`);
   - `GeneratedWeather`;
   - `load_weather_generator`.
2. `dream_city/weather/weather_lstm.py`, in this order:
   - the module docstring;
   - `_transformed`;
   - `harmonics` and `fit_scalers` (the normal);
   - `encode` / `decode`;
   - `WeatherNet`;
   - `mixture_nll`;
   - `loss_terms`;
   - `train_network`;
   - `one_step_shifts` (the drift calibration);
   - `lstm_step` / `head_forward` / `sample_mixture`;
   - `LSTMWeatherGenerator.generate_many`.
3. `dream_city/weather/weather_quality_checks.py`: the docstring (why statistics), `climate_statistics`, `annual_comparison`.
4. `dream_city/weather/train_weather_lstm.py`: the protocol in the docstring, `judge`, `main`.
5. `dream_city/city_engine.py`: `use_generator`, `_base_history`, `_compute` (the generate branch). Then `dream_city/run_modes.py`: `ModeController.start_live` and `_prepare_year` (they replaced `app.py`'s `switch_weather` and `prepare_year`). Then `bridge/screens/control_panel.py`: the mode buttons.

**Results.** The full run takes 12.6 minutes: `python dream_city/weather/train_weather_lstm.py`. All numbers are in `dream_city/weather/figures/step5_weather_scores.json`.

*Selection.* The best epoch was 158 (2023 NLL −3.39 per hour). Validation stopped improving well before training did, which is the usual picture.

![Training curve](../dream_city/weather/figures/step5_training.png)

*The validation judge.* These generators were built from 2022 only and scored against real 2023: the evidence used for choices.

| | analog days | LSTM | LSTM uncalibrated |
| --- | --- | --- | --- |
| real 2023 inside the 5–95 % band (17 annual statistics) | 5 | 2 | 7 |
| mean temperature, °C (real 2023: 22.2; 2022: 21.3) | 21.6 | 21.0 | 20.2 |
| rainy hours, % (real 33.8; 37.6) | 38.6 | 27.0 | 37.1 |
| mean humidity, % (real 72.1; 69.1) | 69.5 | 64.3 | 70.5 |

Analog days won, so it is generate mode's default (the ANALOG button). The calibration pulled the LSTM's temperature back towards its training year: this run's raw network drifted *cool*, whereas an earlier one drifted warm, so the drift's direction is luck. But the calibration left the moisture chain too dry.

*The test judge.* This ran once. The final generators were built from 2022–2023, with 20 generated years each against real 2024. ✓ = real 2024 is inside the 5–95 % band.

| Statistic | real 2022 | real 2023 | **real 2024** | analog days, median [5–95 %] | LSTM, median [5–95 %] |
| --- | --- | --- | --- | --- | --- |
| Mean temperature, °C | 21.3 | 22.2 | **21.9** | 22.0 [21.1, 22.9] ✓ | 22.0 [21.4, 22.5] ✓ |
| Hottest hour, °C | 42.2 | 44.6 | **40.4** | 43.7 [41.5, 44.6] | 44.3 [43.2, 45.3] |
| Coldest hour, °C | −8.8 | −0.7 | **−7.1** | −3.1 [−8.8, −0.7] ✓ | −5.8 [−7.9, −3.3] ✓ |
| Mean daily range, °C | 12.9 | 12.1 | **11.5** | 12.6 [12.0, 13.0] | 12.9 [12.8, 13.3] |
| Hours below 0 °C | 162 | 5 | **70** | 30.5 [6, 140] ✓ | 95.5 [49, 141] ✓ |
| Rain, mm | 817 | 883 | **1,379** | 857 [706, 1,221] | 667 [455, 863] |
| Rainy hours, % | 37.6 | 33.8 | **39.7** | 37.1 [29.7, 42.5] ✓ | 31.2 [26.3, 34.5] |
| Wet days (≥ 1 mm) | 105 | 101 | **121** | 111.5 [87, 128] ✓ | 84.5 [69, 96] |
| Longest dry spell, days | 25 | 29 | **34** | 19.5 [15, 28] | 30 [21, 54] ✓ |
| Sunlight, kWh/m² | 1,801 | 1,731 | **1,656** | 1,736 [1,648, 1,783] ✓ | 1,764 [1,718, 1,810] |
| Heat-wave days (≥ 40.0 °C, 3+ days) | 13 | 54 | **0** | 26 [0, 49] ✓ | 27 [22, 51] |
| Heat waves | 3 | 7 | **0** | 5 [0, 7] ✓ | 6 [4, 8] |
| Longest heat wave, days | 6 | 25 | **0** | 9.5 [0, 21] ✓ | 9 [6, 16.5] |
| Mean humidity, % | 69.1 | 72.1 | **76.2** | 71.1 [69.2, 74.2] | 68.7 [66.9, 70.2] |
| Mean cloud, % | 47.3 | 51.9 | **51.7** | 49.2 [44.8, 54.9] ✓ | 47.6 [43.9, 50.1] |
| Mean wind, m/s | 3.4 | 3.2 | **3.2** | 3.4 [3.3, 3.5] | 3.2 [3.1, 3.3] ✓ |
| Temperature step 23:00 → 00:00, °C | 0.5 | 0.4 | **0.4** | 1.3 [1.2, 1.4] | 0.5 [0.5, 0.5] |
| **Real 2024 inside the band** | | | | **10 of 17** | **5 of 17** |

Physics violations: **0** in all 100 generated years.

What the results say:
1. **Both generators keep Houston's seasons and its mean temperature** (22.0 °C against 21.9 °C in 2024), and both obey physics.
2. **Analog days matches more of 2024's climate** (10 of 17 against 5). Its weakness is the stitch: a 1.3 °C temperature step at midnight, three times the real one.
3. **The LSTM is too dry.** It has 31 % rainy hours against 34–40 % in the real years, 667 mm of rain, low humidity and therefore too much sun. Its strength is no seams: it moves hour to hour like real weather (0.5 °C step), and it invents days that never happened.
4. **2024 was unlike both training years.** It was wetter (1,379 mm: Hurricane Beryl and a wet spring), more humid, and had no day at 40 °C. A generator reproduces the climate of the years it learned from. Some "misses" (rain, the hottest hour, heat waves) are 2024 being out of character, not only the generators' fault: real 2022 and 2023 sit far from 2024 on the same rows.

![Monthly climate](../dream_city/weather/figures/step5_monthly.png)
![The average day](../dream_city/weather/figures/step5_daily_cycle.png)
![Whole-year statistics](../dream_city/weather/figures/step5_annual.png)
![A week of weather](../dream_city/weather/figures/step5_sample_weeks.png)
![The app on LSTM weather](../dream_city/weather/figures/step5_app_lstm.png)

**Questions.**
1. Why can't a weather generator be scored by its hourly RMSE against 2024, and what would a generator that "wins" that score look like?
2. The one-step temperature bias was 0.0165 standard deviations, yet generated years ran about 2 °C warm. Explain the 1 ÷ (1 − ρ) amplification with ρ = 0.99. Then explain why the fix is fitted on training hours, not on 2023 or 2024.
3. Analog days copy real days, so every value is "realistic". Name two things analog days can never do that the LSTM can, and one thing the analog days do better in the results above.

---

## Drills

Each drill is a function to rewrite without looking. Delete the body, write your own, and run its tests. Then explain your version aloud as if in an interview.

1. **`season_for(month)`** in `dream_city/data_to_train_the_city/build_dataset.py`.
   - Spec: 12, 1, 2 → `"winter"`; 3–5 → `"spring"`; 6–8 → `"summer"`; 9–11 → `"fall"`; anything else → `ValueError`.
   - One line of arithmetic does it (hint: `month % 12 // 3`).
   - Test: `pytest dream_city/tests/test_season_for.py`.
2. **`normalize_size_factors(raw, homes)`** in `dream_city/electricity_use/house_tiles.py`.
   - Spec: w_i = homes_i × raw_i ÷ Σ.
   - Raise `ValueError` if the shapes differ or any value is ≤ 0. The result sums to 1.
   - Test: `pytest dream_city/tests/test_house_tiles.py` (eight of its tests check this function).
3. **The training windows** (new function; put it in `dream_city/weather/weather_lstm.py`):
   - Signature: `training_windows(values, window, stride)`.
   - Spec: cut an (hours × columns) array into overlapping windows of `window + 1` consecutive hours, one starting every `stride` hours. Return a (n_windows, window + 1, columns) array. Never let a window run past the end.
   - Then compare with how `train_network` picks its windows (`starts[:, None] + torch.arange(window + 1)`), and say why it uses random starts instead.
   - Write the test yourself: 10 hours, window 3, stride 2 → 4 windows, the first [0, 1, 2, 3].
4. **`mae` and `rmse`** in `dream_city/electricity_use/electricity_demand_mlp.py`.
   - Spec: MAE = mean |y − ŷ| and RMSE = √mean (y − ŷ)², each returned as one float, for arrays or Series.
   - Test: `pytest dream_city/tests/test_electricity_demand_mlp.py -k metrics`.
   - Then answer: when is RMSE = MAE exactly? And extend both to skip rows where either value is NaN (`train_electricity_demand_mlp.py` must never pass NaNs today: why not?).
5. **The seasonal-naive baseline**, `seasonal_naive` in `dream_city/electricity_use/train_electricity_demand_mlp.py`.
   - Spec: ŷ_t = y_{t−168}, aligned to the test index, NaN where there is no week of history.
   - Then explain why it isn't an engine candidate.

---

## Every honest flag, in one place

Anything that could make a result look better than it is:

1. **Circular demand (steps 0 and 3).** The load is built from ERCOT's own weather-driven profiles, not meters.
   - The demand model's 8.5 % MAPE is easier to get than it would be on a real town's meters.
   - The r = 0.938 against ERCOT Coast load is partly built in.
2. **The slider test changed twice after seeing results (step 3).** That happened twice: the jump measure, then the "arms rise away from comfort" check. The business side only needs the cooling arm.
3. **Astronomy tolerance widened to 1.5 minutes (step 1).** This is for sunrise and sunset near the September equinox; it is a refraction difference, explained above.
4. **dP is not a grid result yet (step 4):** a placeholder 15 MW reactor, no storage, no physics.
5. **The step 5 design was tried three times on the 2023 validation judge:**
   - absolute values: generated years ran warm, mostly in autumn;
   - anomalies: still warm;
   - anomalies plus drift calibration.

   So the 2023 numbers are optimistic. Only 2024 is a clean test, and nothing was changed after it, except a figure's legend, redrawn with the same seeds and identical numbers.
6. **The drift calibration is a correction after training.** It is fitted on training hours only. The raw network's drift is shown as "LSTM uncalibrated" in the validation table.
7. **Guard rails clip the LSTM's tails:** each value stays within the training range ± 0.5 standard deviations. So it can never invent a more extreme hour than that.
8. **One test year, and a coarse score.** "Inside the band for 10 of 17" counts statistics that are not independent of each other (rain, rainy hours and wet days move together). 20 generated years make a rough band.
9. **No hurricanes.** Neither training year had one, so neither generator makes a Beryl. Analog days can never produce a day outside 2022–23.
10. **Seams.** Analog days have a 1.3 °C step at standard-time midnight. Separately generated years also meet at New Year without continuity.
