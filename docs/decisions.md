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
