# Design decisions

Every design choice and the reason for it. Newest at the bottom.
Format: what we decided, why, and what we rejected.

---

## 2026-11-21 · Isometric city to match docs/reference_city.png

**Decision:** Rebuild the city in an isometric view, laid out like `docs/reference_city.png`, plus a data center.
**Why:** The old map was top-down: flat pixel rectangles, and `camera.py` mapped x to x and y to y. The target look is isometric.
**Kept:** `camera.py`. Pan and zoom work the same on top of the isometric projection.

## 2026-11-21 · Isometric projection: 2:1 tiles, formula gives the top corner

**Decision:** Tiles are diamonds 64 px wide and 32 px tall.
`screen_x = (col - row) * 32`, `screen_y = (col + row) * 16`.
The point this formula returns is the **top corner** of the tile's diamond, not its center.
**Why:** With the top-corner convention, every point inside tile (c, r)'s diamond inverts to a column in [c, c+1) and a row in [r, r+1). That makes the inverse a clean floor.
**Rejected:** Center convention. It needs a +0.5 shift in the inverse, which is easy to forget.

## 2026-11-21 · `screen_to_grid` uses `math.floor`, not `int`

**Decision:** Convert the fractional inverse to tile indices with `math.floor`. A test checks a click just outside the map.
**Why:** `int()` truncates toward zero, so `int(-0.3)` is `0`: a click just outside the top-left edge would land on tile 0, inside the map. `math.floor(-0.3)` is `-1`, which is correctly off the map.

## 2026-11-21 · Sign convention for `power_kw`

**Decision:** `power_kw > 0` means the building pushes power into the grid. `power_kw < 0` means it draws power from the grid.
**Why:** The power imbalance is then just `ΔP = sum(power_kw)` over all buildings, the same balance equation as in CLAUDE.md. Storage is positive when discharging, as CLAUDE.md says.
**Rejected:** Always-positive numbers plus a supply/load flag. Every sum would need an if.

## 2026-11-21 · Power lines are a radial graph in a plain dict

**Decision:** The network is an adjacency dict `{node_id: set(neighbour_ids)}`. Nodes are buildings and junctions. The network is radial: one path from the substation to each building. Storage connects at the substation.
**Why:**
- Real distribution feeders are mostly radial, which keeps "which buildings lose power if this line opens?" a simple search from the substation.
- Writing the graph ourselves is better practice than importing a library for it.
**Rejected:**
- The loop in the reference image (flywheel wired to both the substation and the house bus). It makes fault isolation harder to reason about.
- networkx: a dependency we don't need yet.

## 2026-11-21 · City layout choices

**Decisions:**
- The data center sits back-left, next to the nuclear plant and substation.
- The small battery sits next to the flywheel.
- The water pump is dropped.

**Why:**
- Putting the data center there keeps the heavy 10–20 MW load on a short line, off the residential feeder. Real AI data centers increasingly sit next to small modular reactors (SMRs).
- The battery is in the spec, even though the image doesn't show it.
- The water pump isn't in the spec.

## 2026-11-21 · Buildings drawn as shaded boxes in code

**Decision:** Each building is drawn as an isometric box: a top diamond plus left and right faces in three shades. Each type has its own height and colour, plus small details.
**Why:** No art files are needed, and the whole city is driven by `config/city.yaml`.
**Rejected:** PNG sprites. They'd need art made or found for every type.

## 2026-11-21 · Package layout and tooling

**Decisions:**
- Engine code lives in `src/smart_grid/`, installed with `pip install -e .`.
- `ui/` stays at the top level.
- pytest runs with `pythonpath = ["."]`, set in `pyproject.toml`.
- `requirements.txt` is written with `pip freeze` from Git Bash, so it's saved as UTF-8.

**Why:**
- With an editable install, `import smart_grid` works from anywhere: tests, notebooks and the app. There's no `sys.path` hacking.
- PowerShell's `>` saved the old `requirements.txt` as UTF-16, which git treats as a binary file.

## 2026-11-22 · City first, maths and engine later

**Decision:** Today's goal is the city's design and visuals. Claude writes the isometric code (`ui/iso.py`, `ui/city_view.py`) with comments. The hand calculations and "Sandil writes it first" drills wait until the maths-heavy phases (engine, physics, ML).
**Why:** Sandil's call: get the city right first, then build the engine, data and ML on top of it.

## 2026-11-22 · Power lines are drawn as L shapes

**Decision:** Each line `[a, b]` in city.yaml is drawn from `a` along the col direction, then along the row direction. Junctions at road centers (e.g. `[11.5, 8.5]`) steer the lines along streets.
**Why:** Straight diagonal lines cut across buildings. L shapes look like the reference image's wiring and need no routing algorithm.
**Note:** The order inside a line matters for the drawing only, not for the network (lines are two-way).

## 2026-11-22 · Depth sorting and clicks: simple rules, known limits

**Decisions:**
- Buildings and trees are drawn in order of the col + row of their front-most corner (painter's algorithm).
- A click selects the building whose ground footprint is under the cursor.

**Known limits:**
- Very differently sized neighbours could sort wrong.
- Clicking high up on a tall building's roof picks the tile behind it.

Neither is visible in the current layout. Fix them only if they show up.

## 2026-11-22 · Looks live in ui/styles.py, not in the engine

**Decision:**
- Colours, heights and shapes per building type live in `ui/styles.py`.
- A new type without a style is drawn as a plain grey box.
- Trees are scenery: placed from a fixed seed in `city.yaml`, never on roads, buildings or power lines.

**Why:** Architecture rule 1. The engine knows `power_kw` and tiers, and knows nothing about colours.

## 2026-11-22 · Old top-down map removed

**Decision:** Deleted `world_map.py`. Moved `camera.py` to `ui/camera.py` unchanged. The right-hand "ROOFTOP SOLAR" panel became "GRID (FAKE DATA)": supply, demand and dP from `city.balance_kw()`.
**Why:** The layout now lives in `config/city.yaml`, drawing lives in `ui/city_view.py`, and the camera works the same on top of the isometric projection.

## 2026-11-22 · Steeper view, like the reference picture (replaces the 2:1 tiles)

**Decisions:**
- Tiles are now 64 x 48 instead of 64 x 32. The map's edges tilt about 37 degrees instead of 27, like `docs/reference_city.png`.
- Building heights are doubled, so the city reads as 3D from the steeper view.
- The angle lives in one place, `TILE_HEIGHT` in `ui/iso.py`.

**Why:** Sandil compared three renders (27, 33 and 37 degrees) and picked 37.

## 2026-11-22 · Mouse controls: drag anywhere, scroll to zoom

**Decision:**
- Hold any mouse button on the map and drag to move the city.
- A left press that moves less than 5 px is a click, which selects a building.
- The scroll wheel zooms toward the cursor.
- The SELECT and PAN buttons are gone, and the map is wider.

**Why:** It's how city-builder games feel, and switching tools first was clumsy.

## 2026-11-22 · camera.py stays at the top level

**Decision:** Moved `camera.py` back from `ui/camera.py` to the project root, unchanged.
**Why:** Sandil's call. It's the file he knows, and it works for the isometric view as it is.

## 2026-11-22 · Bigger map: 30 x 30 tiles, opens zoomed in

**Decisions:**
- The map grew from 24 x 24 to 30 x 30 tiles.
- The whole city moved 3 tiles inward, so it keeps the same layout with open land on every side. Every coordinate in `city.yaml` is +3.
- A ring road runs around the town, and the avenues run to the edge of the board.
- The app opens zoomed in 1.35x past "whole map" (`START_ZOOM_FACTOR` in `city_app.py`). Home still fits the whole map.

**Why:** Sandil wanted both: more land around the city, and the city bigger on screen.

## 2026-11-22 · Detailed building designs drawn in code

**Decisions:**
- `ui/painter.py` is a small 3D kit: boxes, window grids, sloped roofs with solar panels, cylinders, cooling towers, and shapes mapped onto walls.
- `ui/building_art.py` has one design function per building type, modelled on the reference picture:
  - nuclear plant: cooling towers with radiation symbols
  - substation: lightning sign and transformer yard
  - flywheel: glass drum with the rotor visible inside
  - battery: ribbed containers
  - data center: LED stripes and roof fans
  - hospital: red cross sign
  - police: shield sign
  - school: orange entrance block
  - town hall: columns, pediment and flag
  - mall: glass front and cart sign
  - homes: four houses per lot, with solar roofs and lit windows
- A type without a design is drawn as a plain grey box.
- The per-type styles in `ui/styles.py` are gone. It now only holds shared colours.

**Why:** Everything stays driven by `city.yaml` and needs no art files. A new look is one function.
**Rejected:** PNG sprites, as before. They would need drawn art for every type and every zoom level.

## 2026-11-22 · Speed: reuse the last frame while the camera is still

**Decisions:**
- `CityView.draw` keeps the last picture of the city and reuses it while the camera hasn't moved: 0.4 ms per frame.
- A redraw only happens while dragging or zooming: about 17 ms per frame, roughly 60 FPS.
- The point conversion is written out in one line, and `shade()` results are cached.

**Why:** The detailed designs are about 40,000 shapes. Redrawing all of them every frame took 24 ms, which is too slow for 60 FPS.
**Watch out:** When the engine starts animating the city (day/night, lit windows, power flow), that state must go into the cache key, or the picture won't update.

## 2026-11-22 · A real calendar clock (Berea, US Eastern time)

**Decisions:**
- `simulation_clock.py` now runs on real dates, with UTC inside and local time on screen. Daylight saving works (EDT in summer, EST in winter).
- The start time comes from `config/city.yaml`: 21 June 2026, 05:30, just before the summer-solstice sunrise.
- Speeds are 1x, 10x, 60x (default: 1 real minute = 1 sim hour), 600x and 3600x (a day in 24 s).
- Controls can jump ±1 day or ±1 month.

**Why:** The sun, the moon and the seasons all need a real date and time.

## 2026-11-22 · Sunrise is NOT 6 a.m. in Berea (pushback)

**Decision:** Use real astronomy instead of a fixed 6:00 sunrise.
**Why:**
- Berea sits at 84.3° W, near the western edge of the Eastern time zone (centred on 75° W), so its solar noon is late: 13:39 EDT in June, 12:35 EST in December.
- Sunrise therefore ranges from 06:16 EDT (21 June) to 07:48 EST (21 December), and gets near 08:00 EDT in early November, before daylight saving ends.
- A fixed 6 a.m. sunrise would be physically wrong for this town.

## 2026-11-22 · Sun: NREL's Solar Position Algorithm (via pvlib)

**Decision:**
- The Sun's position comes from SPA (accurate to 0.0003°).
- Each simulated day is computed once, minute by minute (~10 ms), then interpolated each frame (microseconds).

**Validated:** Against the US Naval Observatory for 4 dates in 2026. Sunrise, solar noon, sunset and civil twilight all agree within 1 minute (USNO rounds to the minute). Noon sun height matches the hand calculation 90 − latitude ± 23.44°: 75.87° on 21 June and 29.0° on 21 December.

## 2026-11-22 · Moon: Astronomical Almanac low-precision formulas

**Decision:** Our own `moon_state()` uses the Almanac formulas (~0.3°), plus parallax and refraction. pvlib has no Moon.
**Validated:** Against all 8 USNO primary phases tested (within 0.2°, lit fraction within 1%) and 8 USNO moonrise/moonset times for Berea (all within 1 minute).
**Rejected:** skyfield or astropy. They need extra packages or downloaded ephemeris files, for no visible gain.

## 2026-11-22 · Map compass: +col = east, +row = south

**Decision:** North is up-right on screen, so the morning sun lights the right-hand walls and the noon sun lights the left-hand (south) walls.
**Why:** The roads already run on a grid, and US towns are usually laid out north-south / east-west. This orientation also keeps both visible walls lit at midday.

## 2026-11-22 · Weather from real normals (Phase 2 will add randomness)

**Decisions:**
- **Temperature:** daily high/low from NOAA 1991-2020 normals, Berea College station (USC00150619). The hour-by-hour curve uses Parton & Logan (1981). We rescaled the night-time exponential so it meets the next morning's low exactly; the original has a ~1 °C jump at dawn.
- **Wind:** Lexington's monthly averages (NWS, 1991-2020). Berea has no wind normals.
- **Clear-sky sunlight:** Ineichen-Perez model with pvlib's Linke turbidity climatology.
- **Clouds:** Kasten & Czeplak (1980), GHI × (1 − 0.75 N^3.4), so 100 % overcast leaves 25 %. The beam/diffuse split uses DISC, scaled so 0 % cloud equals the clear sky exactly.

**Known limits:**
- Every 21 June is the same "typical" day for now.
- K&C slightly overestimates sunlight under partly cloudy skies (Ahamed et al. 2017).
- No snow yet.

## 2026-11-22 · Rooftop solar: real products and the PVWatts/SAM chain

**Decision:** `roof_solar_model.py` runs the standard NREL chain, using pvlib's implementations:
1. Perez sky model
2. Glass reflection ("physical" IAM)
3. SAM NOCT cell temperature, with a 3" rail standoff
4. PVWatts DC power with each datasheet's temperature coefficient and low-light curve (Marion k)
5. PVWatts default losses minus availability (10.1 %), plus LID and 0.5 %/yr ageing
6. PVWatts inverter curve, with clipping at the real AC rating

**The town's fleet:**
- **Panels:** REC Alpha Pure-R (HJT), Qcells Q.TRON (TOPCon), Jinko Tiger Neo (TOPCon) and Qcells Q.PEAK DUO (older PERC).
- **Inverters:** Enphase IQ8A/IQ8M microinverters on 56 % of homes, SolarEdge SE6000H + S440 optimizers on the rest.
- **Roof directions:** 56 % south, 23 % west, 21 % east (LBNL Tracking the Sun).
- **Mix:** drawn per home from these shares with a fixed seed, so the town is the same every run.
- **Code layout:** all 2,000 homes are numpy arrays, about 2 ms per update.

**Checks:**
- The REC datasheet's NMOT power (327 W) is reproduced.
- Clear 21 June: 8.9 MW town peak at solar noon, 35.8 kWh per home.
- Clear 21 December: 19 kWh per home.
- Overcast: about 24 % of clear.

**Kept:** 6 kW per home (the CLAUDE.md spec), even though the 2024 US median is 7.2 kW. It's a one-line change in `config/solar.yaml`.
**Not modelled yet:** spectral effects, snow, real shading geometry (a flat 3 % loss for now).

## 2026-11-22 · No NVIDIA PhysicsNeMo here

**Decision:** Not used.
**Why:** PhysicsNeMo trains neural networks to *approximate* physics that is expensive to solve, such as fluid flow or heat transfer. Sun position, sky light and PV power already have exact, validated closed-form models that run in microseconds on a CPU. A neural network would only be a slower, less accurate copy. It stays an optional stretch goal, as in CLAUDE.md.

## 2026-11-22 · Day and night in the city view

**Decisions:**
- `ui/lighting.py` lights every surface from the real sunlight: beam × cos(angle) + sky light + ground bounce, through a square-root brightness curve. Low sun gives warm light; shade, twilight and night are bluish. The Moon brightens the night by its phase and height.
- **Shadows:** the solid shapes of every building (collected once) are pushed along the sun direction by height / tan(elevation). Each shape's convex hull is drawn on a shadow layer, clipped to the ground. Overcast removes them, because the beam is gone.
- **Lights:**
  - Outdoor light level in lux = GHI × 110, or a twilight curve (400 lux at sunset, 3.4 lux at −6°).
  - Indoor lights come on below ~3000 lux, by building schedule. Homes peak at 19-20 h; hospital and police are 24/7.
  - Street lamps have photocells: on below 30 lux.
  - Signs glow at night.
- **Speed:** the picture is cached until the light changes visibly (sun moved 1.5° / 3°, sunlight changed 40 W/m²...). A redraw costs ~30 ms, frames otherwise ~3 ms, so it stays smooth even at 3600x.

## 2026-11-22 · Where the new code lives

**Decision:**
- Engine physics is in the package: `src/smart_grid/site.py`, `astronomy.py`, `weather.py`.
- `roof_solar_model.py` and `simulation_clock.py` stay at the top level, as Sandil asked.
- `solar_model.py` (the old sine-curve model) is no longer used by the app, but is kept with its tests until Sandil decides.

**Later:** When `engine.step()` arrives (Phase 1), the solar model and the clock should move into the package, so the engine never imports top-level files. Ask first.

## 2026-11-22 · Control Panel and weather sliders

**Decision:** A CONTROL PANEL tab with two modes, as the CLAUDE.md spec asks.
- **LIVE:** the clock keeps running. Pause, slower, faster, reset. Four sliders change the weather now.
- **SCENARIO:** pick month, day, hour and minute (15-minute steps), or one of six presets (clear summer noon, passing clouds, thunderstorm, heat wave, snowstorm, morning after snow). The clock pauses.
- The city stays visible on the left so you see it react.
- Every slider has an **AUTO** button. AUTO temperature and wind follow the NOAA normals; AUTO cloud and rain mean clear and dry until the Phase 2 weather generator exists.

**Slider 0–100 → real units.** Chosen so the whole Berea range fits and the middle of each slider is ordinary weather:

| Slider | Formula | 0 / 50 / 100 |
| --- | --- | --- |
| Cloud | cover = s % | clear / half / overcast |
| Rain / snow (water) | 50 · (s/100)² mm/h | 0 / 12.5 / 50 mm/h (squared, so the low end, where most rain is, gets most of the slider) |
| Wind | 0.35 · s m/s | 0 / 17.5 / 35 m/s (Beaufort 0 → 12) |
| Temperature | −20 + 0.6 · s °C | −20 / 10 / 40 °C |

**How the town reacts** (`src/smart_grid/conditions.py`, engine side, no Pygame):
- **Rain or snow:** linear blend, all snow at or below 0 °C, all rain from 2 °C. Jennings et al. 2018 found a 50/50 split at 1.0 °C.
- **Snow depth:** 11 cm of snow per cm of water (Baxter et al. 2005, Kentucky stations). Melt is 3 mm of water per °C per day (USACE degree-day range).
- **Snow on panels:** NREL/Marion model, the one pvlib uses.
  - Buried when snow falls faster than 1 cm/h.
  - Slides off when T > irradiance / −80, at 0.197 · sin(tilt) per hour.
  - Gone when the ground has under 1 cm.
- **Dirt (Kimber model):**
  - More than 6 mm of rain in a day washes the panels.
  - After a 14-day grace period, the loss grows 0.15 %/day, capped at 2 %.
- **Rain makes clouds:**
  - Any rain means at least 80 % cloud cover.
  - Rain or snow at 2.5 mm/h or more (AMS "moderate") means full overcast.
  - Before this rule, a snowstorm showed long sunny shadows, which is physically wrong.
- **Clouds cut the day's temperature swing:** clear days get the normal range × 1.25, overcast × 0.75 (Dai, Trenberth & Karl 1999).

**Broken clouds** (`src/smart_grid/clouds.py`):
- A fractal noise map, thresholded so the requested fraction of ground is in shade.
- It drifts downwind at 1.5 × the surface wind (1 tile ≈ 100 m).
- **Two-state sunlight:** under a cloud a point gets sky light only; in a gap it gets the full clear-sky beam plus diffuse light. The diffuse level is set so the town average equals Kasten–Czeplak exactly (tested).
- Each house tile's panels use the shade at that tile, so the fleet output swings up and down as clouds pass. These are the fast changes the grid brain will have to handle (1-minute swings up to ~2 MW).

**Drawing:**
- On a partly cloudy day the city is lit as a sunny spot. Cloud shadows are a per-frame overlay, darkened by exactly the ratio between shaded and sunny brightness, so nothing is darkened twice.
- Building shadows fade by (1 − cloud), since only the gaps cast them.
- Rain streaks and snowflakes are pushed sideways by the wind.
- Snow whitens roofs, ground and panels.
- Wet roads are up to 30 % darker.
- Rain skies are dark grey.

**Speed:**
- Clear, rain or snow: 4–5 ms per frame.
- Partly cloudy: about 12–13 ms, because cloud shadows and solar are recomputed every frame. That is still inside the 16.7 ms a 60 FPS frame allows.
- The noise hashes each grid corner once per frame (a lookup table) instead of four times per sample. A test checks that it gives identical numbers.

**Kept simple / later:**
- No hail, fog or freezing rain. (Wind already cools the panels, through the NOCT cell-temperature model.)
- Clouds don't spill outside the map edge.
- The Phase 2 generator will drive AUTO cloud and rain from the Lexington sky statistics.

## 2026-11-23 · Dream City: a separate, real-data Houston dataset

**Decision:** Build a Kaggle-style hourly dataset (2022–2024) for a made-up 2,000-house Houston suburb from public data: NASA POWER weather and ERCOT load profiles.
- `python scripts/build_dream_city.py` rebuilds it.
- The town is described in `config/dream_city.yaml`.
- The data card is `data_for_city/README.md`.

**Why:** Real weather and real demand shapes to practise forecasting and anomaly detection on.
**Kept apart:** The app and the Berea town never read it.

## 2026-11-23 · Dream City time: UTC rows, hour-start labels, local calendar

**Decisions:**
- Every source is joined on UTC hours. Each timestamp is the start of its hour, and the values describe the whole hour.
- The window is 2022-01-01 00:00 to 2024-12-31 23:00 UTC (26,304 rows). In Houston time that is 31 Dec 2021 18:00 to 31 Dec 2024 17:00, so ERCOT's 2021 file is needed for 6 hours.
- `date`, `hour`, `day_of_week`, `is_weekend` and `season` use local time.
- `local_time` keeps its UTC offset, so the repeated November hour stays unambiguous.
- `season` is meteorological (Dec–Feb is winter, and so on), from the local month. Sandil writes `season_for`.

**Why:**
- UTC has no daylight saving, so no hour is missing or repeated.
- NASA POWER labels hours by their start. A check confirms it: NASA's sunlight matches pvlib's clear sky best at a 0-minute shift (r = 0.926, against 0.913 at −30 min and 0.915 at +30 min).
- People, and so electricity use, follow the local clock.

## 2026-11-23 · ERCOT daylight saving: count forward from local midnight

**Decision:** Interval k of an ERCOT local day starts at local midnight (in UTC) + (k − 1) × 15 min. ERCOT's clock times are never read.
**Why:**
- ERCOT numbers a day's quarter-hours in the order they happen:
  - 96 on a normal day;
  - 92 on the March day, because 02:00–03:00 never happens;
  - 100 on the November day, because 01:00–02:00 happens twice.
- Midnight is never skipped or repeated, because US clocks change at 2 a.m.
- A check confirms ERCOT gives exactly 92 or 100 values on all six clock-change days.

## 2026-11-23 · 15-minute kWh to hourly kW: sum the four

**Decision:** Hourly kW = the sum of the four 15-minute kWh values in that UTC hour.
**Why:**
- kWh used in one hour ÷ 1 h = average kW. Averaging the four values would give a quarter of the true kW.
- Central time is a whole number of hours from UTC, so each UTC hour holds exactly four intervals.

## 2026-11-23 · houses_kw: 2,000 average COAST homes

**Decision:** One home = 72.5 % RESLOWR + 27.5 % RESHIWR (ERCOT COAST profiles), so `houses_kw` = 2,000 × that blend.
- The weights are the shares of COAST homes ERCOT puts on each profile, averaged over 33 Profile Type Counts snapshots from 2022–2024.

**Why:**
- ERCOT's profiles already describe one average premise. That works out to about 16,000 kWh a year, above EIA's Texas average of 13,750, as expected on the hot, humid coast.
- RESLOWR alone (COAST's default) would leave out the electrically heated homes. Those homes drive winter peaks such as the January 2024 freeze.

**Rejected:** The rooftop-PV profiles. The dataset is gross use; solar can be modelled from `solar_w_m2`.

## 2026-11-23 · business_kw: ERCOT shape, CBECS size

**Decision:** Each facility = an ERCOT COAST business profile × one constant. The constant makes its 2022–2024 average equal floor area × EIA CBECS 2018 kWh/ft²/yr ÷ 8,760 h.

| Facility | Floor area | kWh/ft²/yr | Average kW | ERCOT shape |
| --- | --- | --- | --- | --- |
| Hospital | 100,000 ft² | 28.8 | 329 | BUSHILF |
| Police | 10,000 ft² | 12.8 | 15 | BUSHILF |
| School | 70,000 ft² | 8.4 | 67 | BUSLOLF |
| Town hall | 20,000 ft² | 12.8 | 29 | BUSMEDLF |
| Strip mall | 120,000 ft² | 20.6 | 282 | BUSMEDLF |

**Why:**
- ERCOT has no hospital or school profiles. It only has business classes by load factor (average ÷ peak): HILF > 0.6, MEDLF 0.4–0.6, LOLF < 0.4.
- CBECS gives measured electricity use per ft² by building type.
- One constant for all three years keeps the real differences between years.

**Known limits:**
- The shapes average many businesses, so the school has no summer break.
- CBECS is a 2018 US average.

## 2026-11-23 · Dream City gaps: fill only what we can honestly interpolate

**Decision:**
- Weather holes of up to 6 h, and ERCOT holes of up to 1 h, get a straight line in time.
- Sunlight is filled through the clear-sky index, so a hole at dawn follows the sun up.
- Longer holes, or holes at either end, stop the build.
- The build prints how many values it filled in each column.

**Result:** Nothing needed filling in 2022–2024.

## 2026-11-23 · Dream City tooling

**Decisions:**
- `openpyxl` is added to `requirements.txt`. ERCOT now ships each year as an `.xlsx` workbook inside the zip, not the CSVs its 2011 layout document describes.
- Reading one yearly workbook takes about a minute, so the build caches the COAST rows in `data_for_city/raw/ercot/`.
- `data_for_city/raw/` and `data_for_city/processed/` are gitignored (rule 5). `data_for_city/README.md` and `data_for_city/figures/` are committed.

## 2026-11-23 · data/ renamed to data_for_city/

**Decision:** The Dream City data folder is now `data_for_city/`. Every folder path was updated in:
- `.gitignore`
- `scripts/build_dream_city.py`
- `config/dream_city.yaml`
- the data card
- the Dream City entries above

**Why:** Sandil's call.
**Note:** A plain rename, not `git mv`: nothing in the folder had been committed yet, so there was no history to keep, and `git mv` refuses untracked files. `data_for_city/raw/` and `data_for_city/processed/` stay git-ignored.

## 2026-11-23 · Dream City validated against real-world benchmarks

**Decision:** `scripts/validate_dream_city.py` compares the dataset with outside sources. All 6 graded checks pass; the results are in the data card's *Validation* section.
- **Houses:** 16,022 kWh a year vs EIA's 13,752 (+17 %).
- **Summer/winter ratio:** 2.24 vs ERCOT Coast's 1.43.
- **Peak hours:** 18–19 h for homes, 15–16 h for facilities.
- **Facilities:** kWh/ft² and weekday/weekend use.
- **Weather:** within 0.9 °C and 22 % rain of the IAH station.
- **Sunlight:** 1,729 vs NREL NSRDB's 1,756 kWh/m².
- **Correlation with real ERCOT Coast load:** r = 0.94 hourly, reported without a pass mark.

**Why no pass mark for the correlation:** our load is built from ERCOT's own Coast profiles and the same weather, so a high r is partly built in. It proves the timing (UTC, daylight saving), not independent agreement.
**Open, needs Sandil's OK (nothing changed yet):**
- Weather explains only about 12 % of the houses' gap to the Texas average. The proposed fix: take the level from EIA, adjusted for weather, as already done for the facilities.
- The school drops only 1.47× at weekends; a school schedule would sharpen that.

## 2026-11-23 · Houses: ERCOT shape, EIA level (replaces the unscaled ERCOT level)

**Decision:** `houses_kw` = 2,000 × *k* × the RESLOWR/RESHIWR blend. *k* is one constant that makes a house's 2022–2024 average **13,980 kWh a year** (`kwh_per_house_year` in `config/dream_city.yaml`).
- The target is EIA's Texas average home, 1,146 kWh/month = 13,752 kWh/yr (table 5A, 2023).
- It is then × 1.0166 for Houston's weather vs Dallas–Fort Worth's, from a degree-day fit of the house.

**Why:**
- Unscaled, ERCOT's profiles gave 16,022 kWh a year, 17 % above EIA. Weather explained only ~12 % of that gap, because Houston's extra cooling is mostly offset by its milder winters.
- ERCOT uses profiles only for their shape when settling bills, so their level isn't a measured average.
- This matches how the facilities are scaled (CBECS level, ERCOT shape).

**Effect:** `houses_kw` is 12.7 % lower everywhere; its shape is unchanged.
- Houses peak at 10,157 kW (was 11,633); `total_kw` peaks at 11,216 kW.
- Hourly r with ERCOT Coast load is 0.938.

**Validation check 1** now passes by construction. It guards the target instead: the weather factor is recomputed from the data, and the check fails if the config drifts more than 1 % from it.
**Sandil's call.**

## 2026-11-23 · Virtual City Engine, Phase 0: Houston-time years, no 2024 leakage

**Decisions:**
- The dataset now covers whole **Houston-time** years: 2022-01-01 00:00 to 2024-12-31 23:00 Central. That is 26,304 rows, or 2022-01-01 06:00 to 2025-01-01 05:00 UTC.
  - Rows are still stored and joined by UTC.
- The split lives in `config/dream_city.yaml`:
  - **train** 2022-01-01 to 2023-12-31 (17,520 hours);
  - **test** 2024 (8,784 hours).
- Every number the build fits from the data uses the train dates only:
  - the houses' scale constant;
  - each facility's scale constant;
  - the RESLOWR/RESHIWR mix (21 snapshots from 2022–23 instead of 33 from 2022–24);
  - the Houston weather factor behind the houses' yearly target.
- The houses' target is now 13,847 kWh a year (factor 1.0069), down from 13,980 (factor 1.0166, fitted with 2024 inside).
- Validation check 1's tolerance is now 0.1 %, down from 1 %.
- NASA requests now ask only for the needed dates. The last one is the single UTC day 2025-01-01.
- ERCOT's 2021 workbook is no longer needed.

**Why:**
- The split is by Houston calendar years, so year boundaries must be Houston midnights. Under the old UTC window, the first 6 rows were local 2021 and the last 6 hours of local 2024 were missing.
- A scale constant is a fitted parameter, just like a scaler's mean. Fitting it with 2024 inside lets the test year shape the training data, so the test is no longer blind.
- The weather factor shows the leak clearly. 2024 was Houston's hottest year on record and pushed the factor from 1.0069 to 1.0166. The old 1 % tolerance was too loose to notice.

**Effect:**
- In the training years, the houses use exactly their target, and the facilities their CBECS sizes.
- 2024 houses use 2.2 % less than the training average. That is the test year's own real difference, no longer hidden by a constant fitted on it.

**Rejected:**
- Keeping the UTC window and splitting at 06:00 UTC on 1 January. That boundary falls in the middle of the local night, and it is easy to get wrong.

## 2026-11-23 · Virtual City Engine, Phase 1 setup: Houston, the app's tiles, two house counts

**Decisions (Sandil's answers):**
- **Site.** The engine's town sits in Houston (29.76° N, Central time), from `config/dream_city.yaml`.
  - It reuses the app's 20-tile layout from `config/city.yaml` (`homes_01` … `homes_20`, `homes_per_tile`).
  - The Pygame app stays Berea for now. Showing Dream City in the app is decided in Phase 4.
- **Config and solar code.** These wait for Sandil to commit the other session's finished work:
  - an engine section goes in `config/city.yaml`;
  - `roof_solar_model.py`'s code moves into `src/smart_grid/virtual_city_engine/rooftop_solar.py`, and the root file stays as a short re-export so the app and its tests run unchanged.
- **Panel sizes per tile.** A seeded draw from a range in config, like the size factors.
- **Two house counts, never mixed.**
  - per-house kW = `houses_kw` ÷ 2,000: the dataset's count, fixed by how the data was built.
  - town kW = per-house kW × the engine's homes, from the config.
  - "Make it 1,000 houses" halves the town, not the dataset.
- **Size factors.** Uniform between 0.8 and 1.2, seeded. Tile i's share is w_i = homes_i × s_i ÷ Σ(homes_j × s_j). The shares sum to 1, so the tiles always rebuild the town total.

**Why:**
- Houston's measured sunlight with Berea's sun angles would be physically wrong. At solar noon on 21 June the sun is 83.7° high in Houston but only 75.8° in Berea.
- Reusing the app's tiles keeps tile ids the same, so Phase 4 can show each tile's live state.
- Waiting for the commit avoids editing another session's uncommitted files.

**Rejected:**
- Wrapping the root `roof_solar_model.py` from inside the package. It breaks the 22 Nov rule that the engine never imports top-level files.
- An explicit list of 20 panel sizes. It's harder to change when tiles change.

## 2026-11-23 · Build night, step 1: Dream City is a Houston suburb; new layout

**Decisions (Sandil chose build-first tonight; he learns from docs/walkthrough.md tomorrow):**
- **One town: Dream City, Houston** (29.76° N, 95.37° W, America/Chicago).
  - `config/city.yaml` holds the site and the layout, plus the live-weather settings that used to sit in `climate.yaml`.
  - `config/dream_city.yaml` became `config/dataset.yaml` and only holds what building the dataset needs.
  - `climate.yaml`, Berea's NOAA normals, is deleted.
- **The app's weather comes from the engine.** `smart_grid.virtual_city_engine.engine.ReplayWeather` replays the real Houston hours of the dataset. Each hourly value sits mid-hour, and the engine draws straight lines between them. The Control Panel sliders override it; AUTO hands control back.
- **`sky.py` is what remains of `weather.py`:** the sun, the clear sky, Kasten–Czeplak and a DISC split of measured sunlight. Real hours keep their measured sunlight: clear sky × the hour's clear-sky index.
- **Houston numbers:**
  - temperature slider −10…45 °C;
  - the clock defaults to America/Chicago, starts 21 June 2024 05:30 and stays inside the data;
  - wind direction by month is the most common NASA POWER WD10M direction in 2022–23;
  - snow-to-liquid ratio 10.
- **Layout via `git mv`:**
  - `app.py`;
  - `src/smart_grid/core` (site, clock, astronomy, sky, conditions, clouds, city, network);
  - `src/smart_grid/solar/rooftop_solar.py`;
  - `src/smart_grid/virtual_city_engine`;
  - an empty `src/smart_grid/grid_brain`;
  - `ui/camera.py`;
  - `tests/` mirroring `src/`, `ui/` and `scripts/`.

  `main.py`, `solar_model.py` and its test are deleted.
- **Adjusted from the requested layout, for a good reason:** `core/` also holds `sky.py`, `conditions.py` and `clouds.py`. Both the engine and the app need that physics, so it can't live in the UI or in only one of them.
- **Astronomy tests re-validated for Houston** against USNO's API (fetched tonight), not deleted. Sunrise and sunset tolerance went from 1.0 to 1.5 minutes: around 21–22 September our sunsets (NREL SPA via pvlib) are 0.8–1.3 minutes later than USNO's, and the other dates agree within 0.7 minutes. Near the horizon the two algorithms' refraction assumptions differ. Solar noon stays at 1 minute.
- **`season_for` and `normalize_size_factors` were written by Claude** (Sandil chose build-first). Rewriting them is a drill in the walkthrough.

**Why:** Houston's measured sunlight with Berea's sun angles would be physically wrong, and keeping two towns would double every config. The new folders put each kind of code in one place.

## 2026-11-23 · Build night, step 2: house tiles and rooftop solar per tile

**Decisions:**
- **Tiles.** Each tile gets two seeded numbers in `config/city.yaml`:
  - a size factor (uniform 0.8–1.2) that shares the town's house demand: w_i = homes_i × s_i ÷ Σ;
  - a panel size (uniform 5–7 kW DC per home, mean 6 kW, the spec).
- **Two house counts.** The dataset's 2,000 houses fix per-house kW = `houses_kw` ÷ 2,000. The town's homes come from the layout, so "1,000 houses" halves the town, not the dataset.
- **Solar from measured hours.** `weather_for_hour()` feeds the unchanged PVWatts/SAM chain:
  - the measured hourly GHI;
  - its DISC split into beam and diffuse;
  - the sun's position averaged over the sunlit part of the hour.

  The default fleet (no per-tile sizes) gives exactly the old results.
- **Per tile:** demand, solar, and net = demand − solar. Negative net means the tile exports.

**Why the sunlit part of the hour:** at dawn the sun's mid-hour position can still be below the horizon while the hour's average sunlight is already positive. Using mid-hour would throw that light away.

**Check:** on 8 June and 16 January 2024 the 20 tiles rebuild the town's demand and solar to within 10⁻¹² kW every hour. The figure is `docs/figures/step2_tiles_summer_winter.png`.

## 2026-11-23 · Build night, step 3: the demand model (weather + time → kW)

**Decisions:**
- **What it predicts:** one house's kW and the five facilities' kW, from the clock and the weather alone, never past demand. The engine has to answer "what if it were 40 °C?" for weather that never happened, so it can't know that weather's past demand.
- **Features:**
  - hour, weekday and day of year as sin/cos pairs, plus weekend and US federal holiday flags;
  - humidity, cloud, sunlight, wind and rain;
  - heating degrees max(0, 18 − T) and cooling degrees max(0, T − 22), now and for the mean temperature of the past 3, 24, 72 and 168 hours. Buildings store heat, so demand lags the weather.
- **Protocol:**
  - settings chosen by training on 2022 and scoring on 2023;
  - every model refitted on 2022–23, with scalers fitted on training rows only;
  - 2024 scored once.

  The winner is the model with the best 2023 score that passes the slider test, so 2024 never chooses.
- **Results on 2024** (one house / facilities):

| Model | MAE kW | MAPE % | Slider |
| --- | --- | --- | --- |
| profile baseline | 0.298 / 49.1 | 20.9 / 6.8 | fail |
| seasonal naive | 0.288 / 46.5 | 19.3 / 6.4 | — |
| HistGradientBoosting | 0.123 / 21.1 | 8.1 / 2.9 | fail: jumps |
| MLP | 0.110 / 18.5 | 7.4 / 2.5 | fail: dips below comfort level at 14.5 °C |
| **structured MLP (winner)** | 0.129 / 22.7 | 8.5 / 3.1 | pass |

  The seasonal-naive forecast uses real demand from a week earlier, so it is a reference, not an engine candidate.
- **The structured MLP** = base + h1·H + h2·H² + c1·C + c2·C².
  - H and C are the heating and cooling degrees, mixed with weights that can't be negative.
  - The five coefficients come from a small network on everything else, each through softplus, so none can be negative.
  - So it is monotonic away from the comfort band, continuous, never negative, and keeps rising past the hottest week it saw.

**Why not the most accurate model:** the engine's sliders need physically valid answers. The plain MLP is 1.1 points of MAPE better on houses but says a week at 14.5 °C uses less power than one at 20 °C. Gradient boosting moves in steps and goes flat beyond the hottest weather it saw.

**Flag: the slider test changed twice tonight, after I saw results.**
1. The first jump check measured steepness, not jumps. It now measures how much a single step stands out from its neighbours.
2. I added the hockey stick's defining property: each arm only rises away from 18–22 °C. That check is what caught the plain MLP.
3. The business side only needs the air-conditioning arm: its ERCOT shapes barely react to cold.

All numbers are reported in `docs/figures/step3_demand_scores.json`.

**Flag: circular target.** The demand being learned is ERCOT's own weather-driven model output, so these errors look better than a real town's meters would.

## 2026-11-24 · Build night, step 4: the Virtual City Engine drives the app

*(Written after the step 4 commit: that commit forgot its entry.)*

**Decisions:**
- **One engine, one output.** `VirtualCityEngine.state_at(t)` returns a `CityState` for the hour holding t. It contains:
  - every tile's demand, rooftop solar and net;
  - the five facilities;
  - the data center and the reactor;
  - supply, demand and dP = supply − demand.

  The app only draws it. The engine never imports Pygame.
- **A slider in replay mode scales the real hour; it doesn't replace it:**
  demand = recorded × model(weather with the slider) ÷ model(real weather).
  - The hour keeps its real quirks (holidays, the shape of that day).
  - The slider moves demand exactly as far as the demand model says it should.
  - Replacing the hour with the model's output would add the model's ~8.5 % error the moment any slider moved.
- **A slider enters the weather history from the hour it is set.** The demand model looks back 168 hours, so a heat wave you start keeps warming the houses over the next hours instead of all at once. For example, 40 °C from 09:00 took house demand from 2.6 to 3.9, 4.8, 5.4 and 5.9 MW over the next hours. A jump in time of more than 3 hours restarts the override there.
- **Sunlight:** a cloud or rain slider recomputes sunlight with Kasten–Czeplak on the hour's clear sky. Without those sliders the measured sunlight is kept.
- **Generate mode (ready for step 5):** the demand model predicts the business kW. The five buildings split it by their average share for that local hour, weekday or weekend, and season, averaged over the training years only.
- **Placeholders until the grid physics lands:** nuclear 15 MW and data center 10 MW, from `config/city.yaml`.
- **Speed:** each hour is computed once and cached, because the app asks every frame. PyTorch and the demand model load only when a slider or generate mode needs them. Start-up takes about 3 s, and an hour about 14 ms.

**Flag:** the header's dP is supply minus demand with a placeholder reactor and no storage or physics yet. It shows the imbalance the grid brain will have to fix; it is not a grid result.

## 2026-11-24 · Build night, step 5: weather generators and generate mode

**Decisions:**
- **Two generators, both fitted on 2022–2023 only.** Each rejects any table that reaches past 2023-12-31 Houston time (`check_training_only`), scalers and calibration included.
  1. **Analog days** (the baseline). A new year is stitched from real training days within ±15 days of the date, in Houston standard-time days (24 hours each; weather follows the sun, not daylight saving).
     - Continuity uses the k-nearest-neighbour bootstrap (Lall & Sharma 1996): match the last 3 hours of temperature, humidity and cloud; keep the k = √n closest; weight them 1/rank.
     - Sunlight is copied as the clear-sky index k and multiplied by the new date's clear sky.
  2. **An LSTM** (64 units) predicting a distribution for the next hour, sampled and fed back.
     - **Distributions:** mixtures of 3 Gaussians on transformed values (logit for humidity, cloud and k; log for wind and rain amount), plus a Bernoulli for rain or not.
     - **The chain:** within an hour the values are drawn in order: temperature → humidity → cloud → rain → sun → wind.
     - **Inputs:** the hour of day and of the year as circles, and the clear sky.
- **Physics limits**, enforced on every generated hour by both (`enforce_physics`):
  - humidity and cloud within 0–100 %;
  - rain and wind ≥ 0;
  - sun 0 at night and ≤ the pvlib clear sky.

  The LSTM's transforms already guarantee them; the function is the belt and braces.
- **Anomalies.** The LSTM models temperature, humidity, cloud and wind as departures from a 35-term harmonic "normal" for the hour and day of the year, fitted by least squares on training hours (Richardson 1981).
- **Drift calibration.**
  - After training, each head's mean one-step error on the training hours is subtracted when sampling. The rain-or-not head gets a logit shift instead, so its mean P(wet) equals the real wet share.
  - Reason: temperature persistence is ρ ≈ 0.99, so a one-step bias b grows towards b/(1 − ρ) in free running. b = 0.0165 standard deviations made generated years about 2 °C off.
- **Guard rails.** Each drawn value stays within the training range ± 0.5 standard deviations. Each generated stretch starts with 720 hours of spin-up from the average hour, which is then thrown away.
- **Sampling in NumPy** with the trained weights, tested equal to PyTorch to about 10⁻⁶: a year takes ~4.6 s instead of ~16 s.
- **Protocol (as in step 3):**
  1. Choose the epochs on 2022 → 2023 next-hour NLL (best: 158).
  2. Judge 2022-only generators on 2023.
  3. Refit on 2022–2023.
  4. Judge on 2024 once.
- **Judged on climate statistics, not hourly error.** A generator's 8 July is not the real 8 July. The statistics are monthly means and extremes, daily cycle, wet days, solar totals, heat waves (≥ 3 days at or above 40.0 °C, the training years' 90th-percentile daily maximum), dry spells and the midnight step.
  - 20 generated years per generator.
  - The question: is the real year inside the 5–95 % band?
- **Generate mode.** `GeneratedWeather` makes one Houston calendar year at a time (seed + year) with a lead week for the demand model's 168-hour history, and replays it like a real year. The Control Panel's switch is **REAL / ANALOG / LSTM**.
  - **Analog days is the default**, because it won the 2023 validation judge (real 2023 inside its band for 5 of 17 statistics, against 2 for the LSTM).
  - A preset (a real moment) switches back to REAL.

**Results on 2024** (once; real 2024 inside the band):
- Analog days: **10 of 17** annual statistics.
- LSTM: **5 of 17**.
- Both: mean temperature 22.0 °C against 21.9, and 0 physics violations in 100 generated years.
- LSTM too dry: 31 % rainy hours against 34–40 % real; 667 mm against 817–1,379; humidity 68.7 % against 69–76 %.
- Analog days' stitch: a 1.3 °C temperature step at midnight against 0.4 °C real.

All numbers are in `docs/figures/step5_weather_scores.json`; the figures are `docs/figures/step5_*.png`.

**Rejected:**
- The LSTM as the default: it lost on validation.
- Scoring by hourly RMSE against 2024: it rewards a generator that outputs average weather.
- Sampling in PyTorch: 3–4× slower for 64-wide matrices.

**Flags:**
- **The LSTM's design was tried three times on the 2023 judge** (absolute values → anomalies → anomalies plus calibration), so the 2023 numbers are optimistic. 2024 was not used for any choice. The only change after it was a figure legend, redrawn with the same seeds (`--plots-only`, numbers checked identical).
- **Calibration fixed temperature but not the chain.** The calibrated LSTM is too dry, while the uncalibrated one had about the right moisture but drifted 1–2 °C (warm in one run, cool in another). Per-head shifts can't fix a coupled drift; multi-step training (scheduled sampling) is the principled next step.
- **2024 was wetter, more humid and had no 40 °C day**, unlike both training years. A generator learns its training years' climate, so some misses are 2024's own character.
- **No hurricane in the training years**, so neither generator makes one. Analog days can't make any day outside 2022–23.

## 2026-11-24 · Data center = formula, not MLP

**Decision:** the data center's power is a physics formula of the outdoor temperature, not a placeholder and not a demand-model target.
- **The formula** (`virtual_city_engine/data_center.py`; every number in `config/city.yaml` `data_center:`):
  - total = IT + IT ÷ COP(T) + 3 % fans + 5 % UPS and transformer losses + 1 % lights and offices (all % of IT).
  - COP = 0.5 × (18 + 273.15) ÷ (T + 5 − 18): half the Carnot COP of a chiller making 18 °C water, with the condenser air 5 °C above the outdoor air.
  - Free cooling (T + 5 ≤ 18 °C): 0 kW of cooling.
  - IT = the year's server capacity, at full load every hour: 10, 15, 20, 25 and 30 MW for 2022–2026.
- **Dataset:**
  - the old `total_kw` is now `town_kw` (same values);
  - a new `data_center_kw` column is CALCULATED from `temp_c` and the Houston year's capacity;
  - the new `total_kw` = `town_kw` + `data_center_kw`;
  - two build checks were added (22 in all).
- **Validation compares `town_kw` with ERCOT Coast load** (r = 0.938, unchanged), because the data center isn't in ERCOT's profiles.
- **Engine:**
  - every hour runs the formula at the temperature *after* slider overrides, so the temperature slider moves the cooling too;
  - in replay with no sliders it equals the CSV (within its 0.01 kW rounding);
  - `CityState.data_center` holds the breakdown;
  - the inspector shows total, IT, cooling, PUE and the outdoor temperature.
- **The demand model is unchanged:** targets are still `per_house_kw` and `business_kw`. Its 2024 MAE is 0.1285 kW / 22.69 kW, the same before and after the rebuild, so no retraining was needed.

**Why a formula, not the MLP:**
- The data center's power is physics we can write down: heat out = electricity in, chillers have a COP, overheads are fixed fractions.
- A network would only learn that formula back, with errors, and couldn't follow a capacity it never saw (25 or 30 MW).
- The MLP is for human behaviour, which has no formula.

**Results** (average data center power and energy-weighted PUE):

| Year | IT | Data center | PUE | Free-cooling hours | Share of `total_kw` |
| --- | --- | --- | --- | --- | --- |
| 2022 | 10 MW | 11.57 MW | 1.157 | 1,943 | 75 % |
| 2023 | 15 MW | 17.38 MW | 1.159 | 1,531 | 82 % |
| 2024 | 20 MW | 23.13 MW | 1.157 | 1,427 | 86 % |

**Flags:**
- **The data center now dwarfs the town.** It is 75–86 % of `total_kw` (11.6–23.1 MW against ~3.9 MW). That follows from the brief's sizes, but every total is now mostly this one formula.
- **The 15 MW reactor placeholder** now leaves dP strongly negative: for example −13.4 MW on 21 August 2024 at 15:00. Kept on purpose, as the gap the grid brain must close.
- **Flat server load.** The servers are at 100 % all hours. There is no inference/training split yet, so there is nothing for the brain to shift until that is added.
- **Optimistic in mild weather.** Just above the free-cooling line the formula's COP is very large (34 kW of cooling for 10 MW at 13.5 °C), whereas real chillers top out around COP 10–15. It was kept because it makes PUE continuous and never falling. A COP cap would add a jump at the free-cooling line.
- **25 and 30 MW for 2025–2026 extend the brief's "20 MW from year 3".** Those years aren't used yet. CLAUDE.md was updated to match the config.

## 2026-11-25 · Control Panel cleanup: REPLAY | LIVE | SCENARIO

**Why:** the city is a test bench for the grid brain, so it should be simple. There is one place to control time (the Control Panel), and one clear choice of where the numbers come from.

**What changed:**
- **City tab:**
  - removed the CONTROLS popup (month/day jumps, pause, speed, cloud ±, reset) and the zoom − / + buttons;
  - scroll-wheel zoom and the zoom label stay.
- **Inspector:**
  - the title is the building's name. House tiles are now named "Home set 1" to "Home set 20" (ids `homes_01`… are unchanged);
  - each item is a bullet label with its value on the next line, in full words;
  - house tiles show: number of homes, electricity demand, solar generation, panel size, sky above and size factor. Shed tier, net, panel temperature and roofs are gone;
  - the panel is wider (275 px), so the map is 80 px narrower.
- **Control Panel:**
  - three modes, in this order: REPLAY | LIVE | SCENARIO;
  - the REAL / ANALOG / LSTM buttons are gone;
  - `AnalogDaysGenerator` stays (the baseline in `scripts/train_weather.py`), and `python app.py --mode live --generator analog` runs LIVE on it for comparisons.
- **REPLAY** (the default):
  - recorded weather and electricity plus the data center formula;
  - starts at `config/city.yaml` `simulation.replay_start` = 2022-01-01 00:00 Houston, the first hour of the dataset. This key replaced `simulation.start`;
  - pressing REPLAY always restarts from there;
  - no sliders;
  - at the end of the data the clock pauses at 2024-12-31 23:59:59, the end of the last recorded hour (23:00–24:00), and the app says "End of recorded data."
- **LIVE:**
  - starts at `datetime.now()`, with no time limits;
  - the weather is a generated year from the weather LSTM, written the first time the clock enters that year (about 6 s);
  - demand comes from the demand model, plus the data center formula;
  - sliders override the weather until each one's AUTO button or RESET TO REALISTIC.
- **SCENARIO:** drawn greyed out with "coming soon". Its date pickers and presets are kept in `ui/control_panel.py`.
- **The mode logic** moved out of `app.py` into the engine-side `virtual_city_engine/modes.py` (`ModeController`):
  - it owns the clock;
  - it turns sliders into engine overrides;
  - it writes LIVE's year;
  - it is tested without a window (`tests/virtual_city_engine/test_modes.py`).

**Engine changes LIVE needed:**
- `VirtualCityEngine._clamp` keeps only replay mode inside the dataset. Generate mode can be any year.
- `data_center.it_capacity_kw`: a year after the last configured one (2026) keeps the last capacity, so LIVE in 2027 doesn't crash. A year before the first is still an error, because the data center didn't exist yet.
- `SimulationClock.restart(start, earliest, latest)` changes mode, and RESET then returns to that mode's start.

**Time zones:**
- LIVE shows the laptop's local time, because "now" is the user's now. A small "Houston: 13:24 CST" sits beside it, because the sun, the sky and the data are Houston's, and the engine works in UTC.
- Windows reports zone names in full ("Eastern Standard Time"), so `short_zone_name` shortens a name with spaces to its initials ("EST") instead of adding a dependency.

**Flags:**
- **LIVE uses the LSTM even though analog days won the weather judge** (2024: analog days matched 10 of 17 statistics, the LSTM 5). The LSTM is too dry. This was Sandil's choice for LIVE; `--generator analog` keeps the comparison one flag away.
- **A LIVE moment is generated weather, not a forecast for today.** The LSTM writes a plausible Houston year; it doesn't know today's real weather.
- **dP in LIVE is about −17 MW,** with 30 MW of servers in 2026 against the 15 MW reactor placeholder. That's the same gap as before, only bigger. It is the grid brain's job.

## 2026-11-25 · Grid brain, stage 1: the meter log, the brain's only data

**Why:** the grid brain is Sandil's project, and the city is a black box to it. A real power company sees its meters, the weather it observed, a weather *forecast*, the calendar and its own equipment's datasheets. It never sees the demand model, the weather LSTM, the data center formula or the city's solar model. So the brain gets exactly that, as files, and nothing else.

**What:** `python scripts/export_meter_log.py` (about 5 min) runs REPLAY over all 26,304 recorded hours and writes `data_for_brain/` (git-ignored, rebuildable):

| File | Rows | What |
| --- | --- | --- |
| `meter_log_hourly.csv` | 26,304 | time, observed weather, `total_demand_kw`, `rooftop_solar_kw`, `nuclear_needed_kw` = total − solar. Only the town's total demand: no per-sector columns |
| `area_meters_hourly.csv` | 26,304 | one breaker meter per area: 20 house tiles, hospital, police, school, town hall, mall, data center |
| `weather_forecast.csv` | 1,096 × 24 | a forecast issued at 00:00 Houston every day for the next 24 hours |

**Choices and reasons:**
- **Area meters measure the NET flow through each breaker.** For a house tile that is demand − its own rooftop solar, so it goes negative when the tile exports at noon.
  - A breaker meter measures what flows through the breaker.
  - Opening a tile's breaker also switches off its panels (anti-islanding, IEEE 1547). So cutting a tile that is exporting at noon makes a shortage *worse*, and the brain needs the net number to choose what to shed.
  - Bonus check: the 26 area meters add up to `nuclear_needed_kw` every hour; the export stops if they don't.
- **The forecast is the recorded weather plus a realistic error** (`virtual_city_engine/weather_service.py`):
  - each forecast gets a smooth random error path per weather value (AR(1), hour-to-hour correlation 0.9), so it is wrong in stretches, like a front arriving early;
  - the error's size grows in a straight line from lead hour 0 to 23;
  - cloud and sunlight share one path with opposite signs: more forecast cloud means less forecast sun;
  - the seed comes from (seed, issue date), so a day always gets the same forecast.
- **The error sizes live in `config/city.yaml` (`weather_forecast:`), on the city's side.** They are the world's secret: the brain may not read them and can only measure its forecasts' errors from its own history, like a real utility.
- **Cloud is harder to forecast than temperature.** Relative to how much each varies in Houston, the lead-23 cloud error is more than twice the temperature error (a test checks it on the real files).

**Numbers** (`nuclear_needed_kw` per Houston year, kW):

| Year | Min | Mean | Max |
| --- | --- | --- | --- |
| 2022 | 4,020 | 13,457 | 21,064 |
| 2023 | 10,334 | 19,346 | 28,739 |
| 2024 | 15,466 | 25,102 | 33,817 |

The mean steps up every year with the data center's New Year growth (10 → 15 → 20 MW of servers), which is the trap the forecaster has to survive.

**Flags (ASSUMPTIONs to know in an interview):**
- **The forecast errors are synthetic.** Their sizes are typical published day-ahead accuracies, not an archive of real Houston forecasts.
- **Errors are independent between temperature and humidity.** In reality they are linked (warmer usually means drier).
- **Rain never appears in the forecast when the hour was dry** (no false alarms). That keeps the rain model simple.
- **Daylight saving:** each forecast covers 24 UTC hours from local midnight. On the November fall-back day (25 local hours) its last local hour (23:00) isn't covered; on the March day (23 local hours) it reaches 00:00 of the next day.

## 2026-11-25 · Grid brain, stage 2: Algorithm 1, forecasting tomorrow's nuclear need

**Why:** every day at 00:00 the brain must decide how much nuclear power to schedule for the next 24 hours. So it needs a forecast of `nuclear_needed_kw` for 00:00–23:00, made only from what a utility knows at midnight:
- the last 168 h of its meter log;
- that day's weather forecast;
- the calendar.

**What:**
- **`config/brain.yaml`:** the brain's rules: its time zone, its data files, the split and every model setting.
- **`grid_brain/brain_data.py`:** loads the meter log and the forecasts, and builds the calendar (US federal holidays, seasons, hour and day as circles).
- **`grid_brain/nuclear_forecast.py`:** the samples, the features, the 7 contestants, the scorecard, and save/load.
- **`scripts/train_forecaster.py`:** the contest (about 4 min). It writes `models/nuclear_forecast.joblib` + `.json`, `docs/forecast_report.md` and 3 figures in `docs/figures/forecast/`.
- **`tests/grid_brain/`:** the wall, the data, the forecaster and the contest.

**Choices and reasons:**
- **The wall is tested, not promised.** `test_boundary.py` reads every brain file with Python's own parser: its imports, and the strings in its code (docstrings may explain the rule). It also imports the whole brain in a fresh Python and lists what got loaded, to catch a side door.
  - It caught a real slip during the build: the report's caveat text named the city's config file. It was reworded.
- **No peeking, by construction.** Every lag is read from the 168-hour history window, and `Samples.lag()` refuses anything under 24 h, which would reach past midnight. A test overwrites everything after midnight with 10⁹ and checks that no input moves.
- **One sample per day** (the 00:00 issue): 662 train, 61 validation, 366 test.
- **Level and change versions** for boosting, the MLP and the LSTM, so the target trick and the model type are judged separately.
- **Early stopping on the validation months** (time-ordered). For boosting that means scikit-learn's `X_val`/`y_val`, not a random slice of the training rows.
- **The winner is the lowest validation MAE.** 2024 never chooses.
- **Same seed, same models.** The seed is set before the starting weights are drawn: a test trains twice and compares.
- **Under-forecast MAE + over-forecast MAE = MAE,** because both are averaged over all hours. So the table shows how the error splits.

**Results (2024, MW):**

| Contestant | Validation MAE | 2024 MAE | Bias | Under-forecast MAE | 1–14 Jan |
| --- | --- | --- | --- | --- | --- |
| seasonal naive | 1.28 | 1.33 | −0.12 | 0.73 | 3.37 |
| boosting, level | **0.38** | 1.63 | −1.51 | 1.57 | 1.85 |
| boosting, change | 0.61 | 0.69 | −0.16 | 0.43 | **0.81** |
| MLP, level | 0.43 | 1.28 | −1.18 | 1.23 | 1.95 |
| MLP, change | 0.43 | **0.55** | −0.20 | **0.38** | 1.12 |
| LSTM, level | 0.52 | 3.52 | −3.52 | 3.52 | 3.80 |
| LSTM, change | 0.59 | 0.90 | −0.71 | 0.81 | 1.99 |

**Findings:**
- **The trap is real.** Every level model is biased low by 1.2–3.5 MW all through 2024, while every change model beats the seasonal naive.
- **The validation months picked the wrong model.** `boosting_level` wins Nov–Dec 2023 but is 6th of 7 on 2024. Those months contain no New Year step, so they cannot show the trap. The validation set has to look like what the model will face. Fixed in stage 2b (below).
- **The LSTM lost to the MLP and to boosting,** in both versions. About 660 training days is little data for a seq2seq net.
- **`boosting_change` learned the New Year jump from its single example,** January 2023, through the day-of-year features. That is why it is close even in the first week of 2024. One example is thin evidence: it works only because the data center really does grow every January.

**Flags:**
- **One seed per model:** small gaps between the neural nets may not be real.
- **The forecasts are synthetic** (see stage 1), and the demand is smooth ERCOT model output, so real errors would be bigger.

## 2026-11-25 · Grid brain, stage 2b: a New Year backtest chooses the winner

**Why:** the validation months alone picked `boosting_level`, 6th of 7 on 2024, because Nov–Dec 2023 holds no New Year step. The fix had to come from a better validation, not from a peek at 2024. Sandil chose a backtest.

**What:**
- **The backtest is the same setup one year earlier** (`config/brain.yaml`, `nuclear_forecast.backtest:`). Each contestant is trained again, from scratch, on 8 Jan – 31 Oct 2022, stopped early on Nov–Dec 2022, and scored on Jan–Feb 2023. Those months hold the data center's 10 → 15 MW step, the same kind of surprise 2024 brings.
- **The winner is the lowest mean of the validation MAE and the backtest MAE.** No 2024 data is used for any choice.

**Result (MW):**

| Contestant | Validation, Nov–Dec 2023 | Backtest, Jan–Feb 2023 | Mean (picks) | 2024 (judged once) |
| --- | --- | --- | --- | --- |
| seasonal naive | 1.28 | 1.80 | 1.54 | 1.33 |
| boosting, level | 0.38 | 2.03 | 1.21 | 1.63 |
| **boosting, change (winner)** | 0.61 | **1.38** | **0.99** | 0.69 |
| MLP, level | 0.43 | 1.93 | 1.18 | 1.28 |
| MLP, change | 0.43 | 1.66 | 1.04 | **0.55** |
| LSTM, level | 0.52 | 4.46 | 2.49 | 3.52 |
| LSTM, change | 0.59 | 2.99 | 1.79 | 0.90 |

- **The winner, `boosting_change`, is 2nd on 2024** (0.69 MW). It is saved as `models/nuclear_forecast.joblib`, because a boosting model is a scikit-learn object.
- **`mlp_change` is 1st on 2024 (0.55 MW) but 2nd on the mean (1.04 vs 0.99).** That is the honest outcome of choosing before looking. A gap of 0.14 MW between two good models is the price of never peeking.
- **The backtest MAEs are all higher.** The backtest models learned from 2022 alone (297 days), and nothing in 2022 showed them a New Year jump.

**Flags:**
- **The backtest holds one New Year.** It caught the trap, but one step is one example.
- **The backtest doubles the training time:** the whole contest now takes about 7 minutes.

## 2026-11-25 · Grid brain, stage 3: the equipment (world side)

**Why:** the brain needs equipment that behaves like the real thing:
- a reactor that can't do everything at once;
- storage with hard limits;
- a frequency that moves with the physics.

The brain may only request; the equipment decides what is possible.

**What:**
- **`config/grid.yaml`:** every datasheet number, each marked ASSUMPTION where it isn't from the brief.
- **`grid_assets/`:**
  - `nuclear_plant`, `battery`, `flywheels`, `grid_frequency` and `breakers`;
  - `grid` wires them together, one 0.1 s sub-step at a time.
- **`core/grid_interface.py`:** the only things that cross the wall, `MeterReading`, `GridStatus` and `Command`.
- **`scripts/size_grid.py`:** sizes everything from the data.
- **Tests:** 44 in `tests/grid_assets/` and `tests/core/test_grid_interface.py`.

**Sizes (`python scripts/size_grid.py`):**

| Equipment | Size | From |
| --- | --- | --- |
| Reactor | **40.6 MW** (floor 20.3 MW) | the 2024 peak, 35.26 MW with zero solar, × 1.15 |
| Reactor, before LIVE 2026 | 56.3 MW: add a ~16 MW module | the LSTM's 2026 peak of 48.9 MW with 30 MW of servers. A 56 MW plant now would sit above the 2024 need in 87 % of hours |
| Battery | **3 MW / 3 MWh** | the 99th percentile of the 2024 hourly under-forecast (2.86 MW), plus one hour at that power |
| Flywheels | **24 MW** (4 lead + 10 + 10 reserve) | the biggest credible sudden change that is not a reactor trip: the data center falling to 10 %, 23.0 MW in 2024 (35.1 MW in 2026) |
| Reactor trip | up to 33.8 MW lost | minus the 24 MW of flywheels leaves 9.8 MW that must leave in the same instant |

**Choices and reasons (the physics):**
- **The equipment moves in 0.1 s sub-steps, and the brain decides every 1 s.** When inertia is low the frequency takes even smaller steps. An explicit swing step is stable only while dt < 4H / (D + K); after a reactor trip H is 0.3 s, so a 0.1 s step becomes about 20 small ones.
- **Every flywheel bank has its own fast controller,** like a turbine governor. It applies droop beyond a deadband: 0.02 Hz for the lead bank, 0.2 Hz for the reserves. The lead bank also adds 2 s of synthetic inertia, solved together with the swing equation. The brain sets each bank's setpoint every second on top.
  - **WHY:** losing 5 MW drops the frequency about 0.6 Hz/s, so the first second can't wait for the brain.
- **The reactor model:**
  - a ramp of 5 %/min between 50 % and 100 %;
  - a quick 10 % step, which is a loan from stored steam that shrinks as the reactor catches up;
  - steam bypass for fast cuts, whose wasted steam is counted;
  - a trip that lasts.
- **The turbine has its own over-speed governor:** 5 % droop, downward only. Every turbine protects itself from over-speed, and raising output stays the brain's request.
  - It is what keeps the data center falling to 10 % inside the safe band: the test shows a peak of 60.39 Hz.
- **Storage alone can't hold a reactor trip.** The brain must arm a remedial action scheme (`Command.arm_on_reactor_trip`), and protection executes it in the same instant: the data center moves to its own generators, and its UPS bridges the start.
  - Without the scheme, a trip at the peak drops the frequency below the 58.5 Hz trip band. A test shows both cases.
- **The town's motors keep a little inertia (0.3 s).** After a trip it is the only physical inertia left.
- **The hard limits live inside the equipment,** in the battery's management system and each flywheel bank's controller, so no command can break them. Tests throw random command sequences at each machine.
- **The flywheel's two edges differ.** At the 50 % floor a bank must draw its standby loss from the grid. At the 100 % maximum it takes nothing more, and its losses slow it slightly, which is the safe direction.
- **Breakers:**
  - opening a house tile also drops its solar (anti-islanding);
  - the hospital, police and town hall are dark for 10 s, then on their generators;
  - pausing the data center's training ramps half its load away in 30 s, and the paused work is counted as deferred, not lost.

**Flags:**
- **Before LIVE 2026:** a second reactor module (to 56.3 MW total) and at least 36 MW of flywheels.
- **The battery is small on purpose:** it covers forecast misses, not the midday surplus (a median of 8.8 MWh on the 118 surplus days of 2024), so that surplus is curtailed. Shifting data center training into sunny hours (the project's headline experiment) would aim at exactly that waste.
- **Every response constant is an ASSUMPTION in `grid.yaml`:** time constants, droops, deadbands and frequency bands.

## 2026-11-25 · Grid brain, stage 4: Algorithm 2, the control algorithm

**Why:** the forecast and the equipment need a brain that plans the day and then holds the grid every second. Its order of priorities:
1. the safety limits;
2. supply = demand;
3. the protected buildings;
4. as few people cut as possible.

**What:**
- **`grid_brain/control_algorithm.py`:** `GridBrain`, holding Loop A (the planner) and Loop B (the dispatcher).
- **`config/brain.yaml`, `controller:`:** every threshold the ladders use.
- **`brain_data.py`:** now also loads the equipment's datasheets (`grid.yaml`), the area meters, and each area's normal level per hour (the median of the last 28 days).
- **`grid_assets/world.py`:** the world, second by second. It takes the brain as a plain function, so neither side imports the other.
- **`GridStatus.repaired_areas`:** the repair crew's report.
- **Tests:** 17 in `tests/grid_brain/test_control_algorithm.py`.

**Loop A (the planner, 00:00):**
- **Reactor schedule:** forecast − battery plan, held between 50 % and 100 % of rated.
- **Battery plan:** wait half full, charge to 80 % over the 3 hours before the forecast peak, then come back down.
- **Normal levels:** each area's normal level per local hour.

**Loop B (the dispatcher, every second), in order:**
1. **MEASURE.**
2. **SAFETY LIMITS:** what each machine may still do. The brain keeps off the edges: no discharging below 55 % flywheel speed, no charging above the 95 % warning, the battery inside 10–90 %.
3. **LOCATE and ISOLATE:** an area whose meter jumped by more than 1 MW against its last 10 s AND now reads over 3× its normal for the hour.
   - Five or more areas rising together is the weather, not a fault.
   - This runs before the balance. **WHY:** covering a fault with more power only feeds it.
4. **BALANCE**, as one calculation:
   - **Need** = the town's net load with every rooftop on, plus the flywheels' recharge, plus a small frequency push.
   - **Reactor** = the plan + the forecast's miss smoothed over 2 minutes, but never further from the need than the battery can cover.
   - **Battery** = what the reactor isn't making right now.
   - **Flywheels** = whatever is left this second: the lead bank first, the reserves only for gaps over 2 MW.
   - This gives the hand-off flywheels → battery → reactor by itself.
5. **SURPLUS:** with the reactor at its floor, the battery charges first, then rooftop solar is curtailed. Steam bypass is used only if no solar is left.
6. **EXTREME:** triggered by any of:
   - a deficit, meaning more than the reactor and the battery could ever give;
   - the frequency below 59.6 Hz for 2 s;
   - every flywheel bank at its floor while still carrying a gap.

   Then it acts in this order:
   1. the data center: pause its training if that covers the gap and it isn't urgent, otherwise send it to its own generators;
   2. the mall;
   3. house tiles in rotation, never one that is exporting (opening it would also drop its solar);
   4. LAST RESORT.
7. **RESTORE:** only when calm for 30 s, one area every 30 s, and only if the battery plus what the reactor can add within 60 s covers 1.2× the area's expected load.
   - Order: last-resort areas, then repaired faults, then house tiles (longest off first), then the mall, then the data center in two halves.
   - Shed tiles rotate every 15 minutes.
8. **THE COMMAND:** checked against the limits and the priorities once more. A never-shed building can only be opened as its own fault, or in the final last-resort switch-off.

**Interpretations to know:**
- **Never-shed means the hospital, police, town hall AND the school.** The brief says the school may be disconnected only if it is the fault, so LAST RESORT keeps all four on.
- **LAST RESORT has a final step.** If the reactor has tripped and the battery and flywheels are empty, even those four can't be fed. Then the brain switches the grid off in order: three of them run on their own generators, and the school goes dark. No machine is driven past a limit.
- **The scheme stays armed:** if the reactor trips, the data center goes to its own generators in the same instant. Without it, a trip at the peak blacks the town out before any brain can act (stage 3).

**Two bugs the smoke tests caught (worth remembering):**
- **"Never happened" vs "not happening now".** One helper returned ∞ for a missing time. That is right for "seconds since the last switch: never", but wrong for "seconds in alarm". It made a calm grid look permanently in alarm, and the brain sent the data center to its generators on a quiet night. The fix is two separate helpers, `_seconds_since` and `_held_for`.
- **Feedback on a fast output oscillates.** The reactor setpoint was first "plan + whatever the battery missed, measured against the reactor's output". The steam bypass moves that output within 2 s, so the setpoint swung 6 → 10 → 22 → 8 MW. The fix is a target that depends only on the state (the need and the battery's room), not on the output.

**Flags:**
- **The data center's pause is all-or-nothing** (its whole training share). A 0.6 MW gap pauses 11.5 MW of training: chunky, but it is deferred work, not lost power.
- **The brain only sees each second.** Everything faster belongs to the machines' own controllers and the armed scheme.
- **After a reactor trip the data center never comes back** within a scenario: with no reactor there is never enough room.

## 2026-11-25 · Grid brain, stage 5: eight stress tests, second by second

**Why:** the brain has to prove itself on real 2024 days and on the brief's events, and the safety limits must never break. Those limits:
- frequency inside 59.5–60.5 Hz;
- flywheels inside 50–100 % speed;
- battery inside 10–90 % and within its rating;
- no blackout.

**What:**
- **`scripts/run_brain_scenarios.py`:** the wiring. The REPLAY city drawn second by second, the equipment and the brain meet only here, and even here they only exchange `MeterReading`, `GridStatus` and `Command`.
- **Outputs:** `docs/brain_report.md` (the scorecard), `docs/figures/brain/a-h.png` and `docs/brain_logs/a-h.txt` (every decision).
- **Tests:** `tests/scripts/test_run_brain_scenarios.py`.

**The scenarios (ASSUMPTIONs in the script):**
- **Days chosen from the 2024 data:**

  | Day | Why |
  | --- | --- |
  | 20 Aug | the 2024 peak |
  | 16 Jan | the freeze |
  | 21 Aug | the hottest hour |
  | 3 Apr | the sunniest noon |
- **Normal days** run 24 hours; **event scenarios** run 3 hours, starting 1 hour before the event.
- **Meter noise:** ±1 % of smooth noise on every meter, wandering over ~30 s.
- **The events:**
  - **Faults:** a house tile +5 MW (the brief), the hospital +3 MW and the school +2 MW, each repaired by the crew 30 minutes later.
  - **Data center:** drops to 10 % at 15:00, comes back at 16:00 over 10 minutes.
  - **Cloud:** rooftop solar −80 % in 60 s at 12:30, back 15 minutes later.
  - **Reactor trip:** at 18:00, with no restart.
- **Starting state:** the battery starts at the plan's state of charge for that hour; the flywheels start at 70 %.

**What the full runs taught the code (all fixed before the final run):**
- **A fault is nobody's use.** The first runs counted the fault's own current as "energy not delivered", so the school looked like it lost 474 kWh. A fault now travels apart from demand: it draws power only while its breaker is closed.
- **No restores after a reactor trip.** With storage draining, every restore was borrowed time, and the log showed restore → shed → restore churn. Now the brain only rotates: one tile back on, one off.
- **Recharging the flywheels never sheds people.** The recharge counted toward the deficit, and a data center that had just come back was cut again one second later. The deficit now uses only the town's own load.
- **A data center returns already paused.** It pauses its jobs while still on its own generators, then reconnects at half load. The model used to bring it back at full load first.
- **Restores happen strictly by importance:** homes, then the mall, then the data center. A less important area never jumps the queue.
- **The log records episodes, not wobbles.** Curtailment and steam bypass get one line at the start and one at the end, with duration, peak and energy. Before, the meter noise gave 343 lines on the winter day.
- **RoCoF is measured over 0.5 s, like a relay.** The single 5 ms physics step at a trip read −10 Hz/s, which no relay would see.
- **A tripped reactor has no setpoint.** The figure used to show the brain's last request after the trip.
- **The reserve flywheel banks step in when the lead bank is spent.** After the battery emptied in the trip scenario, the lead bank drained to its floor. The reserves only joined for gaps over 2 MW, so the frequency sat at 59.80 Hz for an hour: their own droop was holding it at the edge of their deadband. Now a spent lead bank hands even the small corrections to the reserves.
- **One flywheel never refills another.** When calm, banks below 70 % ask to be recharged. After a trip, the only "supplier" was another flywheel bank, which discharged 3.4 MW just to refill the others, turning stored energy into losses. Recharging now comes only from the reactor or the battery, so never after a trip.
- **The flywheel edges have hysteresis.** A bank that reaches its 55 % low warning rests until it is back above 60 %; one that reaches 95 % absorbs again only below 90 % (`brain.yaml`). Without the gap, a bank hovering at 55 % switched between "use me" and "don't" every second, and the frequency dipped each time.
- **The final switch-off is logged once,** when it actually opens something. It used to repeat every few seconds.

**Results** (`docs/brain_report.md`; RoCoF over 0.5 s):

| Scenario | Lowest Hz | Highest Hz | Worst RoCoF | Not delivered | Who was cut | Curtailed | Safety breaks |
| --- | --- | --- | --- | --- | --- | --- | --- |
| a) normal summer day | 59.96 | 60.03 | −0.04 | 0 | nobody | 0 | **0** |
| b) normal winter day | 59.97 | 60.03 | −0.05 | 0 | nobody | 5.6 MWh | **0** |
| c) house tile 7 fault | 59.77 | 60.22 | +0.66 | 243 kWh | tile 7, isolated 30 min | 0 | **0** |
| d) data center to 10 % | 59.92 | 60.44 | +0.89 | 0 | nobody | 6.8 MWh | **0** |
| e) cloud | 59.96 | 60.15 | +0.27 | 0 | nobody | 7.4 MWh | **0** |
| f) hospital fault | 59.81 | 60.17 | +0.43 | 1 kWh | hospital, isolated 30 min (10 s dark, then its generators) | 0 | **0** |
| g) school fault | 59.86 | 60.10 | +0.26 | 76 kWh | school, isolated 30 min | 0 | **0** |
| h) reactor trip | 59.73 | 60.23 | +0.98 | 16.3 MWh | data center on its generators; mall and every house tile, rotated | 0 | **0** |

**Findings:**
- **0 safety-limit breaks in all eight.** The worst frequency was 59.73 Hz (the reactor trip) and the highest 60.44 Hz (the data center drop), both inside 59.5–60.5 Hz.
- **Faults cost only their own area.** Each was isolated within 1 s of the jump and reconnected the second the crew's report arrived. The hospital was dark for exactly its generators' 10 s start.
- **The 23 MW surplus was absorbed** by the turbine's governor, the flywheels, the battery and steam bypass, with rooftop solar curtailed. The peak stayed at 60.44 Hz.
- **A cloud is not a fault.** All 20 tiles rose together and nothing was isolated. The brain simply released the curtailment it was already doing.
- **Surplus days waste solar:** 5.6 MWh on the freeze day, 7.4 MWh in three hours of the sunny April day, while the reactor sits at its 20.3 MW floor and the 3 MWh battery is full. That waste is the headline experiment's target: shifting data center training into those hours.
- **A reactor trip is survivable but costly: 16.3 MWh not delivered in two hours.**
  - The armed scheme took the data center off in the same instant.
  - The 3 MW battery carried about 14 tiles' worth for 35 minutes, rotated every 15.
  - Then only the never-shed buildings stayed on, carried by the flywheels for 75 minutes, before an orderly switch-off to their own generators.
  - A bigger battery would stretch every one of those stages.

**Flags:**
- **One noise seed per scenario,** and one fault size each.
- **A fault is modelled as an extra load,** not a short circuit (real protection clears a short in cycles).
- **No network inside the town:** one bus, no line limits or voltage.
- **The brain decides once a second;** everything faster is the machines' own control.

## Stage 6A: two reactor modules, a 10 MW / 20 MWh battery and its rules, re-sized flywheels

**Decision:** the brief for stage 6 changed the equipment. `scripts/size_grid.py` sized it, and the nine stress tests checked it (0 safety-limit breaks).

| Equipment | OLD (stage 5) | NEW | Why |
| --- | --- | --- | --- |
| Nuclear | one 40.6 MW reactor (2024 peak × 1.15) | **two modules of 28.2 MW** (56.4 MW) | the plant must cover LIVE 2026 with zero solar: 48.9 MW × 1.15 = 56.3 MW, shared |
| Battery | 3 MW / 3 MWh | **10 MW / 20 MWh** | the brief; 3.5 × the 2024 forecaster's 99th-percentile miss |
| Flywheels | 24 MW (4 + 10 + 10) | **26 MW (4 + 11 + 11)**, 16,000 rpm rotors | they hold the first second of LIVE 2026's biggest sudden change (the data center falling to 10 %: −35.1 MW) until the 10 MW battery answers: 35.1 − 10 = 26 MW |

**The modules:**
- Each module has its own floor (50 % of ITS rating), 5 %/min ramp, 10 % quick step, steam bypass, over-speed governor, turbine inertia and trip.
- **Only the daily planner decides how many run.** `# ASSUMPTION:` a start takes ~6 h; a synchronised module loads from 0 to its floor at its ramp (10 min), and a stopping one unloads the same way. WHY: a 14.1 MW floor switched on or off at once would be a sudden change as big as a fault.
- **The rule:** one module when the day's forecast peak × 1.1 fits in one module (the 10 % covers the forecaster's worst-percentile miss). The dispatcher shares its setpoint equally between running modules.
- **The swing equation's base** is the installed 56.4 MW. The motors' inertia (12.2 MW s) and the lead bank's synthetic inertia (81.2 MW s) are now in MW s, so they don't change with the plant's size.

**The battery's rules** (`brain.yaml battery:`). WHY: lithium-ion ages fastest sitting at a high state of charge and when driven deep; it does not need to be cycled.
- **Rest band 50–60 %:** when calm, the planner brings it back there.
- **Normal floor 30 %**; only in an EMERGENCY (a module tripped, the frequency outside its alarm band, the brain cutting load or isolating a fault) down to the hard 10 %.
- **Normal ceiling 80 %**; the hard 90 % only in an emergency. It charges to 80 % only in the 3 h before the forecast peak, and keeps midday surplus it soaked up in the 6 h before the peak (no pointless round trip back to 60 % first).
- **Hold rule:** a gap the running modules can never cover is carried by the battery only as far as it could keep it up for 60 more minutes; the rest is cut at once (the data center first). WHY: the first version waited for the battery to run low and then shed every tile at once.

**The energy chain:** the battery refills the flywheels to 70 % (only above its 30 % floor; below it the flywheels wait); the reactor or surplus solar refills the battery; never flywheel → battery (a bank above 70 % gives back only while the battery isn't charging).

**The module-trip scheme:** every second the brain checks whether one running module makes more than the flywheels + battery + the other module's quick step can cover at once. Only then is "data center to its own generators if ONE module trips" armed. With today's sizes it never had to be (a module makes at most 28.2 MW; the cover is 38.8 MW).

**OLD vs NEW scorecard** (`docs/brain_report.md`; same days, events and seeds):

| Scenario | Lowest–highest Hz OLD → NEW | Not delivered OLD → NEW | Curtailed OLD → NEW | Steam dumped OLD → NEW | Breaks |
| --- | --- | --- | --- | --- | --- |
| a) summer day (2 modules) | 59.96–60.03 → 59.96–60.04 | 0 → 0 | 0 → 12.2 MWh | 0 → 0 | 0 |
| b) winter freeze (2 modules) | 59.97–60.03 → 59.96–60.10 | 0 → 0 | 5.6 → 56.9 MWh | 0 → 16.8 MWh | 0 |
| c) tile 7 fault | 59.77–60.22 → 59.77–60.20 | 243 → 243 kWh | 0 → 0 | 0 → 0 | 0 |
| d) data center to 10 % | 59.92–60.44 → 59.80–60.41 | 0 → 0 | 6.8 → 7.1 MWh | 3.0 → 11.2 MWh | 0 |
| e) cloud | 59.96–60.15 → 59.89–60.27 | 0 → 0 | 7.4 → 20.9 MWh | 0 → 4.5 MWh | 0 |
| f) hospital fault | 59.81–60.17 → 59.83–60.13 | 1 → 1 kWh | 0 → 0 | 0 → 0 | 0 |
| g) school fault | 59.86–60.10 → 59.88–60.11 | 76 → 76 kWh | 0 → 1.5 MWh | 0 → 0 | 0 |
| h) whole plant trips | 59.73–60.23 → 59.71–60.08 | **16.3 → 8.9 MWh** | 0 → 0 | 0 → 0 | 0 |
| h2) one module trips (new) | — → 59.62–60.05 | — → **0** (training paused 72 min) | — | — | 0 |

**Findings:**
- **Safety: unchanged, 0 breaks.** Faults cost exactly what they did; the bigger battery halved the loss of a whole-plant trip; one module tripping at the peak cuts nobody.
- **Waste: much worse in 2024.** Two 28.2 MW modules have a 28.2 MW floor, above the 2024 town's need in 65 % of hours (size_grid: 18,514 MWh a year below the floor, against 976 MWh for the old 40.6 MW reactor). Only 82 days of 2024 fit one module, because the data center already draws ~22 MW. The freeze day missed one module by 0.2 MW (forecast peak 25.8 MW × 1.1 = 28.4 > 28.2). This is the price of sizing the plant for LIVE 2026.
- **What would help (not done; a decision for Sandil):** run one module whenever ONE module + the battery can carry the peak (≤ 10 MWh above the module). `size_grid.py` estimates 161 one-module days and 10,231 MWh below the floor (−45 %). The cost: on those days a module trip is a whole-plant trip.
- **Steam dumped now counts valves held below the reactor for hours** (a "negative loan"), not only the bypass: same physics, honest accounting. The OLD column didn't count it, so its numbers are a little low.

**Flags:**
- The brain's module rule uses the forecast, so a forecast just above the line flips a whole day to two modules.
- A module's 6 h start is modelled, but no scenario starts one mid-run; the planner's change at midnight is ready by 06:00.

## Stage 6B: the grid brain inside the app (REPLAY and LIVE)

**Decision:** the app now runs the real chain every simulated second:

    city engine (world) -> meters -> grid brain -> commands -> equipment (world) -> frequency and flows -> the screen

**Where the wiring lives: a new package, `src/smart_grid/control_room/`.** WHY: the world must never import the brain (and the brain never the world), so the join can't live in `virtual_city_engine/` or `grid_assets/`. It is the app's "SCADA": it imports both sides, and passes only `MeterReading` / `GridStatus` / `Command` between them. `test_boundary.py` now also checks the other side of the wall: no world file imports `grid_brain` or `control_room`, and `control_room` imports no Pygame.
- `city_signal.py`: the engine's hours as a signal every second (straight lines through the hours' middles, ±1 % smooth meter wiggle; `config/grid.yaml meters:`). The stress tests read an engine hour the same way (`city_hour`).
- `brain_feed.py`: the brain's data. REPLAY: `data_for_brain/` exactly. LIVE: the world builds the same tables from the generated year: the last 8 days of meters (`# ASSUMPTION:` 8, not 28: each generated hour costs ~45 ms) and each day's forecast = that day's generated weather + the same forecast errors (`weather_service`). The brain never sees the weather to come.
- `live_grid.py`: city + equipment + brain, in step with the app's clock, plus the last 24 h (one point a minute) for the Graphs tab.

**Speed:** one simulated hour costs ~11 s of compute (the 0.1 s physics is most of it), so ~320 brain seconds per real second. 60x needs 60. Each frame may spend 60 % of its time on the grid (`config/grid.yaml app:`); if the clock gets ahead, it is pulled back to the grid's time and the screen says "brain-limited speed". WHY not skip seconds: a skipped second is physics that never happened (a frequency dip nobody saw).

**A jump of the clock** (RESET, a mode change, `--start`) of more than 2 h, or backwards, starts the grid afresh there: the brain plans that day, and the equipment starts with the planned module count and a battery inside its planned band. One frame never moves the clock by more than 0.25 s of real time (`MAX_FRAME_SECONDS` in `app.py`). WHY: a frame that hung (LIVE's start-up, the warmup) used to count as minutes of real time: hours of simulated time at 60x, so the grid started afresh and the Graphs lost their history.

**The first week of REPLAY (from 1 Jan 2022):** the forecaster needs 168 h of meters, and the normals need area meters, so on the first days the planner plans flat at what the meters show now ("no forecast yet" in the log), and "normal" is the anomaly rule's 100 kW floor. From day 8 on, the forecaster takes over.

**Removed:** the 15 MW nuclear placeholder in `config/city.yaml`, `CityState.supply_kw` / `delta_kw` / `nuclear_kw` and `City.balance_kw`. The engine is the demand side only; the grid supplies it.

**The screen:**
- **Inspector:** the nuclear plant (status and modules running, output and % of rated, the brain's setpoint, rated / floor, ramping in MW/min, steam bypass), the flywheel storage (each bank's % of max, rpm, rad/s, usable MWh, power with + = absorbing, status normal / warning / resting) and the battery (charge %, MWh, power, mode, the 30 % reserve line, with a bar).
- **GRID panel:** frequency (green normal / yellow alert / red emergency, always with the word), the five sources, demand (and the data center), sources = demand with the gap the spinning mass covers, the brain's mode and last decision. The top bar shows the frequency instead of dP.
- **Graphs:** the last 24 simulated hours: frequency (minute average with its lowest-highest band), sources stacked against demand, the three flywheel speeds, battery charge. One y-axis per chart; colours from a palette validated for colour-blind readers on the app's dark panel.
- **Control Panel:** a "Brain log" box with the last 5 decisions.

**Tests:** a whole simulated day in REPLAY and in LIVE balances: sources − demand equals the swing equation's imbalance every second (nothing appears or vanishes), that imbalance averages under 0.15 MW, and the frequency never leaves its safe band. The inspectors show no placeholder text.

**Flags:**
- LIVE's start-up takes ~50 s (writing the LSTM's year, then 8 days of meters for the brain).
- In LIVE the brain's meter history comes from the engine's hours as they are computed, sliders included; a slider set long ago is in the history from then on.
- A whole-plant trip or a fault can't be triggered in the app yet: that is SCENARIO mode's job.

## Stage 6C: no surplus parking, the lead flywheel's band, and standby losses from the grid

**What was wrong** (20 Aug 2024 in the app, `docs/screenshots/graphs_brain_before_parking_fix.png`): at the evening peak the reactor ran ~2 MW above the town's need. The battery charged during the peak (near its 80 % ceiling), and the lead flywheel drifted up to ~85 %, because a bank above 70 % may not give back while the battery charges.

**Decisions** (`control_algorithm.py`, `brain.yaml dispatcher.lead_band`):
- **No parking.** Once the battery is at its planned target (the bottom of its planned band) or its 80 % ceiling, it gets no planned charge, so the reactor's smooth target is the need itself: it is trimmed toward the need. WHY: energy parked in a full battery is energy the reactor needn't have made (and lithium-ion ages sitting full). Surplus the reactor CAN'T avoid (below its floor) still goes battery → curtail → bypass.
  - **Not a hard cap at this second's need.** The first version capped the reactor at the instant need; the meters wiggle ~1 % a second, so the reactor chased every wiggle and its total movement tripled on the summer day (406 → 1,241 MW). The battery still buffers those wiggles both ways; on average nothing is parked.
- **The lead's band, 65-75 %.** Outside it, the lead comes back to 70 % THROUGH THE GRID. Above the band, it gives its extra back and the reactor (or curtailment) takes it, and in that same second the battery is not allowed to charge. Below the band, the reactor makes the refill. That is not a flywheel → battery transfer, because the battery never charges while the lead gives back. Inside the band, the energy chain is unchanged (the battery refills, nothing gives back into a charging battery).
- **Standby losses come from the grid.** The first full day showed a hidden leak: every bank loses ~2 % of its rating (0.52 MW for all three), and the "refill to 70 %" was paying it from the battery all day: grid → battery → flywheel, losing 12 % on the way. Now the reactor covers each bank's standby loss directly ("holding speed"), and the battery only pays real refills.
  - **Counted once.** The holding losses are added to the reactor's target explicitly, so the forecast-miss correction (the smoothed error) must leave them out; counting them in both drifted the setpoint 0.5 MW too high, and the battery charged from it.
- **Labels.** A bank drawing only its standby loss shows "holding speed (standby loss X MW)", not "absorbing". In the scenario figures the frequency line is blank once the grid is switched off (a de-energised grid has no frequency).

**After** (`docs/screenshots/graphs_brain.png`): the lead holds 70 % all day; the battery fills to 80 % from the morning surplus, holds it through the peak without recharging, and returns to its rest band after 20:00.

**Tests:** a lead above its band comes back and the battery never charges while it does; a lead below its band is refilled by the reactor; a battery at its target takes no parked surplus (the reactor runs at the need + the standby losses); a bank holding speed takes its loss from the grid; the label function.

**LIVE 2026 vs 2024 waste** (`scripts/size_grid.py` section 2b: the brain's rules hour by hour, perfect forecast, an estimate):

| | 2024 (recorded) | LIVE 2026 (LSTM) |
| --- | --- | --- |
| hours below the running floor | 5,670 of 8,784 (65 %) | 29 of 8,760 (0.3 %) |
| rooftop solar curtailed | 9,476 MWh | 0 |
| steam dumped | 8,262 MWh | 0 |
| one-module days | 82 of 366 | 0 of 365 |

WHY the difference: 30 MW of servers in 2026 lift the need above two modules' 28.2 MW floor in almost every hour. The plant was sized for 2026 (the brief's rule), so 2024 is the year it is too big for. # ASSUMPTION in the estimate: LIVE 2026's rooftop solar = its sunlight × 2024's fleet ratio (9.74 kW per W/m²).

**Scenarios, Stage 6B → 6C** (`docs/brain_report.md`, same days, events and seeds; 0 safety breaks in all nine):

| Scenario | Lowest–highest Hz | Not delivered | Curtailed | Steam dumped | Reactor ramped |
| --- | --- | --- | --- | --- | --- |
| a) summer day | 59.96–60.04 → 59.96–60.04 | 0 → 0 | 12.2 → 12.4 MWh | 0 → 0 | **406 → 89 MW** |
| b) winter freeze | 59.96–60.10 → 59.96–60.10 | 0 → 0 | 56.9 → 56.8 MWh | 16.8 → 16.7 MWh | **118 → 11 MW** |
| d) data center to 10 % | 59.80–60.41 → 59.79–60.41 | 0 → 0 | 7.1 → 7.1 MWh | 11.2 → 11.2 MWh | 7 → 7 MW |
| h2) one module trips | 59.62–60.05 → 59.62–60.05 | 0 → 0 | 0 → 0 | 0 → 0 | 26 → 25 MW |
| h) whole plant trips | 59.71–60.08 → 59.71–60.08 | 8.9 → 8.7 MWh | 0 → 0 | 0 → 0 | 9 → 9 MW |

The reactor moves far less: it no longer ramps up to feed a battery that is already at its target, and back down afterwards.

## Stage 7A: a read-only Control Panel and one scrollable Graphs page

**Decisions:**
- **No weather sliders on the Control Panel, in REPLAY or LIVE.** WHY: you can't change the weather of a running grid. `modes.py` no longer turns sliders into engine overrides, and every mode change clears any override, so the real city always runs on its own weather. "What if it were cloudier?" moved to the Graphs tab (Stage 7B), on a copy.
- **The freed space is four read-only boxes** (`control_room/grid_report.py`, engine side):
  - current weather;
  - the brain's forecast vs actual. "Need" means what the brain forecasts: net draw + curtailed solar. The error is shown only for whole hours. It is green below 1 MW (the chosen forecaster's 2024 MAE is 0.69 MW), yellow below 3 MW (`config/grid.yaml app.forecast_error_colours_mw`);
  - energy since local midnight. Power is integrated over each step. Steam dumped and energy not delivered are the growth of the equipment's own running totals. A step that ends at 00:00:00 still belongs to yesterday;
  - the plan: modules today, the battery band, the next planned change.
- **Pushback: tomorrow's module count is shown as "decided at 00:00".** WHY: the planner runs at midnight with that day's forecast, so before then it doesn't exist. (A real planner would have to decide by ~18:00, because starting a module takes ~6 h. That is a follow-up for the brain.)
- **Graphs: one tall page, one time axis.** Every chart draws lines on the whole local hours 00, 03, 06 ... of the same 24 h. The page is drawn on one tall surface and only its visible part is copied to the screen, so `--graphs-page` can save the whole page as one image.
- **Battery current: # ASSUMPTION a 1,000 V DC bus** (`config/grid.yaml battery.dc_bus_v`; utility racks run at 1,000-1,500 V DC). I = P / V, so 10 MW = 10 kA. At this voltage the kA and MW axes line up, and the graph says so. + = charging (the opposite sign to `battery_mw`).
- **Snow isn't in the data:** one function, `core.conditions.split_precipitation` (all snow at or below 0 °C, all rain from 2 °C, Jennings et al. 2018), now serves the drawn weather, the engine and the graphs.
- **The nuclear chart's floor is the reactor's.** The electric output can sit below it while the steam bypass dumps steam (20 Aug 2024 at 09:30: 25.5 MW against a 28.2 MW floor).

## Stage 7B: the what-if, a copy of the world and the brain

**The promise:** the real simulation (City tab, Control Panel, brain log) is never changed. `tests/control_room/test_what_if.py` runs the real grid twice, alone and with a what-if made from it every hour, and compares every second's meter reading as text: byte for byte equal (3 h by default; `SMART_GRID_FULL_DAY=1` for 24 h).

**Decisions:**
- **Snapshots.** The live grid saves a deep copy of itself every 15 simulated minutes (equipment, brain, city signal, today's counters) and keeps 24 h of them. APPLY copies the oldest one inside the graphs' window AGAIN, so the saved ones stay clean. The big read-only parts (the brain's data tables, the city engine) are shared through deepcopy's memo, so a copy takes ~10 ms. The brain's log lists are copied shallowly.
- **The engine copy** (`what_if.engine_copy`) shares the dataset, the demand model, the generator and the solar fleet (all read-only; the fleet's `update` keeps no state). It has its OWN overrides and cache.
- **The brain keeps its real day plan and data.** WHY: the day-ahead forecast was issued before this weather. The what-if weather is a surprise it didn't see, so it is the dispatcher that reacts: the battery first, then the reactor follows the forecast miss. In LIVE the copy only READS the real feed's tables; asking the feed to update for an earlier hour would rebuild the real brain's meter log.
- **The weather overrides start one hour before the snapshot.** WHY: between hours the city follows a straight line through the hours' middles. Starting at the snapshot's hour made the clouds take 30 minutes to reach the chosen value.
- **Temperature is an offset:** chosen - real now, added to every hour, so nights stay cooler than afternoons. The window passes the real value it showed, so "+8 °C" is exactly what you saw. Clouds, rain, snow and wind are held. Only moved sliders become overrides.
- **Rain and snow are separate.** A rain slider stays rain (below 0 °C that is freezing rain, as in Houston's February 2021 and 2023 ice storms).
  - **Pushback:** snow only falls as snow where it is cold enough; in warmer hours the same water falls as rain. The window warns ("At 30 °C, 100% of this snow falls as RAIN").
  - The snow's water joins the precipitation (10 cm of snow = 1 cm of water), so the demand model and the clouds see it.
  - **# ASSUMPTION:** panels under falling snow are covered in proportion to the snowfall, fully from 1 cm/h (NREL, Marion et al. 2013, already in `solar.yaml`). Covered panels give ~nothing, and nothing slides off while the snow keeps falling.
- **Sunlight is not a slider.** Clouds set it through Kasten & Czeplak (clear sky x (1 - 0.75 c^3.4)), so it follows the clouds and the time of day. A snow slider at zero keeps the measured sunlight.

**The time step (the question "which one and why"):**
- **Full detail is too slow.** At the real grid's detail (brain 1 s, physics 0.1 s) one simulated second costs 2.1 ms, so 24 h takes ~3 minutes.
- **The what-if uses 30 s steps** (`config/grid.yaml app.what_if_step_s`): the brain decides every 30 s.
- **The physics uses QUASI-STEADY STATE** (`GridEquipment.coarse_step`, a new method; the real 0.1 s `substep` is untouched).
  - The slow machines move with their own formulas. They were already safe for big steps: ramps are clipped per step, and lags use exp(-dt/tau).
  - The fast loop settles in 2H/(D+K) = 0.09 s, so it is replaced by its SETTLED frequency: the df where supply - demand + flywheel droop - governor cut = load damping x df (bisection).
- **The over-speed governor had to go INSIDE that solve.** Following the previous step's frequency, it over-corrected every step, and the grid swung 59.8 <-> 60.2 Hz with the reactor jumping 25 <-> 28 MW.
- **The meter wiggle** is stepped with rho = exp(-30/30) per call, so it has the right size at that step.
- **Fidelity, a what-if with NO change vs the real 1 s run over 24 h (20 Aug 2024):** nuclear within 0.17 MW on average, battery charge within 1.1 % points, 425.8 vs 425.4 MWh of nuclear.
  - 60 s steps were as close on nuclear, but on the cloudy 10 Apr 2024 the frequency swung to 59.79-60.20 Hz (30 s: 59.95-60.12).
- **Time:** ~4 s for 24 h once the demand model is loaded. It loads when CONTROLS opens (~3 s), not after APPLY.
- **What the what-if can't show:** dips that last only seconds (its frequency is the settled value every 30 s).

**Results, 24 h to 20 Aug 2024 15:00:**

| What-if | Rooftop solar (fed) | Nuclear | Demand |
| --- | --- | --- | --- |
| real | 1.74 MW | 29.74 MW | 30.70 MW |
| clouds 100 % | 0.61 | 30.25 | 30.27 |
| clouds 80 %, +8 °C | 1.66 | 32.06 | 33.19 |

More clouds: less solar, and the reactor makes the difference. Hotter: more air conditioning and data-center cooling, so ~2.5 MW more demand.

**The CONTROLS window's picture:** the cloud layer is the same cloud field that casts the shadows (thicker and greyer with more cover). Haze uses Koschmieder: hidden fraction = 1 - exp(-3.912 d / V). Visibility V comes from humidity, rain and snow (`config/city.yaml weather.visibility_km`, # ASSUMPTION rules of thumb; snow cuts visibility far more than rain, Rasmussen et al. 1999). For snow, the preview shows white ground and roofs at once, as if it had been falling for a few hours.

## 2026-11-28 · Reorganized into dream_city / smart_grid_ai / bridge

**Note for reading older entries:** every entry above this one uses the OLD paths (`src/smart_grid/...`, `config/`, `scripts/`, `ui/`, `tests/`, `models/`, `data_for_city/`, `data_for_brain/`). They are history, so they were not rewritten. `docs/file_moves_2026-11-28.md` says where every old file went.

**What changed:** only where files live, their names, and the addresses that point at them (imports, folder paths, the paths written in comments and messages). No logic and no number changed.
- **`dream_city/`** is the virtual town, the test world, including the power machines the AI controls (`power_equipment/`).
- **`smart_grid_ai/`** is the AI: the nuclear forecaster and the control algorithm.
- **`bridge/`** joins the two: the messages (`city_ai_messages.py`), the app's control room and screens, the meter-log export, the stress tests and the equipment sizing.
- `app.py` stays at the top. Each part has its own `settings/` (the numbers) and `tests/`.

**Why:**
- **The black-box rule is visible in the folders.** Before, the brain sat in `src/smart_grid/grid_brain/`, next to the city's code in the same package, and only a test kept them apart. Now the city and the AI are separate top-level packages, and the one file both may import, `bridge/city_ai_messages.py`, sits in neither.
- **Things are easy to find.** Every file sits with its part, and its name says what it does (`city_signal.py` -> `city_meters.py`, `grid.py` -> `grid_physics.py`). Each folder's `__init__.py` docstring is a map of that folder.

**How:**
- **One `folders.py` per part.** It holds every path that part uses (ROOT, SETTINGS, DATASET_CSV, TRAINED_MODEL, ...). Before, nine scripts, five modules and four tests each counted `Path(__file__).parents[1]`, `[2]` or `[3]`; now if a folder moves, one line changes. `dream_city` and `smart_grid_ai` never import another part's `folders.py`: they only point at another part's file by path (both read `bridge/settings/grid.yaml`). `bridge/folders.py` may import the AI's, to find `smart_grid_ai/data_for_the_ai/`.
- **The only settings value that changed** is `data.folder` in `smart_grid_ai/settings/brain.yaml` (`data_for_brain` -> `smart_grid_ai/data_for_the_ai`), because it is a folder path. A check compared every value of all five YAML files before and after.
- **The black-box test** (`smart_grid_ai/tests/test_black_box_rule.py`, was `tests/grid_brain/test_boundary.py`) now checks every `.py` in `smart_grid_ai/` except its `tests/`, and every `.py` in `dream_city/` except its `tests/` (before: only the brain's package and the city's engine and equipment folders). The AI may import only `smart_grid_ai` and `bridge.city_ai_messages`; the city may import no AI module and no bridge module except the messages; `bridge/control_room/` draws nothing.
- **The two saved models were re-labelled, not retrained.** A pickled `.joblib` file stores each object's class by its module address, so the old files asked for `smart_grid.grid_brain.nuclear_forecast` and `smart_grid.virtual_city_engine.demand_model`. A one-time script loaded each original with the old address mapped to the new one and saved it again. Same weights: the fingerprint before and after (every forecast and demand prediction, and a hash of every weight) is exactly equal. `weather_lstm.pt` stores plain tensors only, so it needed nothing.
- **Install:** `pyproject.toml` now builds with hatchling and lists the three packages, so `pip install -e .` writes no `*.egg-info` folder into the project. `import smart_grid` now fails, so nothing can quietly use the old package.
- **Proof that nothing else changed (`Desktop/reorg_check/`, outside the repo):** every test passed before and after (matched by name through the move table); the fingerprint of the city in REPLAY, both LIVE weather generators, the demand MLP and the nuclear forecaster is exactly equal; the nine stress tests give byte-for-byte the same logs, scorecards and figures; seeded screenshots of the City, Graphs and Control Panel tabs are equal pixel for pixel.
