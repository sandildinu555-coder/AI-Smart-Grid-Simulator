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
