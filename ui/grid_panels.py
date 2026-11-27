"""What the screen shows of the grid: the equipment inspectors, the GRID panel, the brain log.

Everything comes from the app's live grid (smart_grid.control_room.live_grid.LiveGrid):
the equipment's status (GridStatus), the meters (MeterReading) and the brain's last
Command. This file only turns those numbers into words and draws them.

    equipment_items(id, grid)   the inspector's bullets for the nuclear plant,
                                the flywheel storage and the battery
    draw_battery_bar(...)       the battery's charge against its rules (30 % reserve line)
    draw_grid_panel(...)        the City tab's GRID panel (bottom right)
    draw_brain_log(...)         the Control Panel's last 5 decisions
"""

from __future__ import annotations

import math

import pygame

TEXT = (225, 235, 245)
MUTED = (150, 170, 190)
ACCENT = (0, 180, 220)
HEADER = (12, 20, 32)
TRACK = (52, 70, 96)
# Status colours (frequency and the brain's mode), always shown WITH a word.
GOOD = (90, 200, 120)
WARN = (240, 190, 70)
BAD = (240, 100, 100)
MODE_COLOUR = {"normal": GOOD, "alert": WARN, "emergency": BAD}
# The sources, in a fixed order (dataviz: validated on the app's #1c2a3c panel).
SOURCE_COLOURS = {"nuclear": (0x39, 0x87, 0xE5), "solar": (0xD9, 0x59, 0x26), "battery": (0x19, 0x9E, 0x70),
                  "flywheels": (0xC9, 0x85, 0x00), "backup": (0xD5, 0x51, 0x81)}
BANK_TITLES = {"lead": "Flywheel 1 (lead)", "reserve_1": "Flywheel 2 (reserve)", "reserve_2": "Flywheel 3 (reserve)"}
MODULE_WORDS = {"running": "running", "loading": "loading up", "unloading": "unloading", "starting": "starting",
                "standby": "standby", "tripped": "TRIPPED"}


def mw(value: float, sign: bool = False) -> str:
    return f"{value:+.2f} MW" if sign else f"{value:.2f} MW"


# ═══════════════════════════════════════════════════════════════════════════
# The equipment inspectors
# ═══════════════════════════════════════════════════════════════════════════

def nuclear_items(grid) -> list[tuple[str, str]]:
    st = grid.status
    sheet = grid.sheets["nuclear_plant"]
    module = float(sheet["module_rated_mw"])
    running = [m for m in st.modules if m.state == "running"]
    online = [m for m in st.modules if m.state in ("running", "loading", "unloading")]
    rated = sum(m.rated_mw for m in running)
    floor = rated * float(sheet["min_fraction"])
    tripped = [m for m in st.modules if m.state == "tripped"]
    status = "TRIPPED" if st.nuclear_tripped else ("online, a module tripped" if tripped else "online")
    # Only name the modules when they are not all simply running.
    others = [f"{m.name.replace('_', ' ')} {MODULE_WORDS.get(m.state, m.state)}" for m in st.modules
              if m.state != "running"]
    ramp = grid.ramp_mw_per_min
    ramping = "steady" if abs(ramp) < 0.05 else ("ramping up" if ramp > 0 else "ramping down")
    share = st.nuclear_mw / rated * 100 if rated else 0.0
    return [
        ("Status · modules running", f"{status} · {len(online)} of {len(st.modules)}"
                                     + (f" ({', '.join(others)})" if others else "")),
        ("Output · % of rated", f"{mw(st.nuclear_mw)} · {share:.0f} %"),
        ("Brain's setpoint", mw(st.nuclear_setpoint_mw)),
        ("Rated / floor", f"{rated:.1f} / {floor:.1f} MW ({len(running)} x {module} MW)"),
        ("Ramping", f"{ramping}, {ramp:+.2f} MW/min"),
        ("Steam bypass", mw(st.nuclear_bypass_mw)),
    ]


def bank_power_words(power_mw: float, standby_loss_mw: float) -> str:
    """A bank's power in words, + = absorbing (spinning up), as an operator reads it.
    A bank drawing just its standby loss isn't spinning up: it is HOLDING its speed."""
    absorbing = -power_mw
    if abs(absorbing - standby_loss_mw) <= max(0.25 * standby_loss_mw, 0.01):
        return f"holding speed (standby loss {standby_loss_mw:.2f} MW)"
    if absorbing > 0.005:
        return f"{absorbing:+.2f} MW absorbing"
    if absorbing < -0.005:
        return f"{absorbing:+.2f} MW releasing"
    return "idle"


def flywheel_items(grid) -> list[tuple[str, str]]:
    items = []
    for bank in grid.status.flywheels:
        bank_obj = grid.equipment.flywheels.bank(bank.name)
        rad_s = bank.rpm * 2 * math.pi / 60
        items.append((BANK_TITLES.get(bank.name, bank.name),
                      f"{bank.speed * 100:.1f} % of max  ·  {bank.rpm:,.0f} rpm  ·  {rad_s:,.0f} rad/s  ·  "
                      f"{bank_obj.usable_mwh:.2f} MWh usable  ·  {bank_power_words(bank.power_mw, bank_obj.loss_mw)}  ·  "
                      f"{grid.bank_state(bank.name)}"))
    return items


def battery_items(grid) -> list[tuple[str, str]]:
    st = grid.status
    sheet = grid.sheets["battery"]
    capacity = float(sheet["energy_mwh"])
    rules = grid.brain_config["controller"]["battery"]
    floor = float(rules["normal_floor"])
    power = st.battery_mw
    word = "discharging" if power > 0.05 else "charging" if power < -0.05 else "idle"
    above = max(st.battery_soc - floor, 0.0) * capacity
    return [
        ("Charge", f"{st.battery_soc * 100:.1f} %  ·  {st.battery_soc * capacity:.1f} of {capacity:.0f} MWh stored"),
        ("Power", f"{abs(power):.2f} MW {word}  (rating {float(sheet['power_mw']):.0f} MW)"),
        ("Mode", grid.battery_mode),
        ("Reserve line", f"{floor:.0%}: the last {floor * capacity:.0f} MWh is kept for emergencies "
                         f"({above:.1f} MWh usable above it)"),
    ]


def equipment_items(building_id: str, grid):
    """The inspector's bullets for the utility's equipment, or None for any other building."""
    if grid is None or grid.status is None:
        return None
    return {"nuclear": nuclear_items, "flywheel": flywheel_items, "battery": battery_items}.get(
        building_id, lambda g: None)(grid)


def draw_battery_bar(screen, rect: pygame.Rect, grid, font):
    """The charge as a bar: rest band shaded, the 30 % reserve line, the 10/90 % hard limits."""
    rules = grid.brain_config["controller"]["battery"]
    low_hard, high_hard = grid.sheets["battery"]["soc_limits"]
    soc = grid.status.battery_soc
    pygame.draw.rect(screen, TRACK, rect, border_radius=4)
    x = lambda f: rect.x + rect.width * f
    rest = rules["rest_band"]
    pygame.draw.rect(screen, (70, 92, 120), (x(rest[0]), rect.y, x(rest[1]) - x(rest[0]), rect.height))
    pygame.draw.rect(screen, SOURCE_COLOURS["battery"], (rect.x, rect.y + 3, x(soc) - rect.x, rect.height - 6),
                     border_radius=3)
    for f, colour in ((low_hard, MUTED), (rules["normal_floor"], WARN), (high_hard, MUTED)):
        pygame.draw.line(screen, colour, (x(f), rect.y - 3), (x(f), rect.bottom + 3), 2)
    label = font.render("30 % reserve", True, WARN)
    screen.blit(label, (x(rules["normal_floor"]) - label.get_width() // 2, rect.bottom + 4))


# ═══════════════════════════════════════════════════════════════════════════
# The GRID panel (City tab, bottom right) and the brain log (Control Panel)
# ═══════════════════════════════════════════════════════════════════════════

def frequency_state(hz: float, bands: dict) -> tuple[str, tuple]:
    """('normal' | 'alert' | 'emergency', colour) for a frequency."""
    if bands["normal_band"][0] <= hz <= bands["normal_band"][1]:
        return "normal", GOOD
    if bands["safe_band"][0] <= hz <= bands["safe_band"][1]:
        return "alert", WARN
    return "emergency", BAD


def fit(font, text: str, width: int) -> str:
    """Cut a line to `width` pixels with an ellipsis."""
    if font.size(text)[0] <= width:
        return text
    while text and font.size(text + "…")[0] > width:
        text = text[:-1]
    return text + "…"


def wrap(font, text: str, width: int) -> list[str]:
    lines, line = [], ""
    for word in text.split():
        candidate = f"{line} {word}".strip()
        if line and font.size(candidate)[0] > width:
            lines.append(line)
            line = word
        else:
            line = candidate
    return lines + ([line] if line else [])


def draw_grid_panel(screen, title_font, font, panel: pygame.Rect, grid):
    """Frequency, the sources, the demand, the balance and the brain, this second."""
    pygame.draw.rect(screen, HEADER, panel, border_radius=8)
    x, y, width = panel.x + 12, panel.y + 8, panel.width - 24
    line = font.get_linesize()
    screen.blit(title_font.render("GRID", True, ACCENT), (x, y))
    if grid is None or grid.status is None:
        screen.blit(font.render("Starting the grid...", True, MUTED), (x, y + 30))
        return
    st, f = grid.status, grid.flows
    bands = grid.sheets["grid"]["frequency_hz"]
    word, colour = frequency_state(st.frequency_hz, bands)
    limited = "  ·  brain-limited speed" if grid.brain_limited else ""
    screen.blit(font.render(f"{st.frequency_hz:.3f} Hz  ({word}){limited}", True, colour), (x + 60, y + 3))
    y += title_font.get_linesize() + 2

    def row(label, value, swatch=None, colour=TEXT):
        nonlocal y
        if swatch:
            pygame.draw.rect(screen, swatch, (x, y + 4, 9, 9), border_radius=2)
        screen.blit(font.render(label, True, MUTED), (x + (14 if swatch else 0), y))
        value_surface = font.render(value, True, colour)
        screen.blit(value_surface, (panel.right - 12 - value_surface.get_width(), y))
        y += line

    row("Nuclear", mw(f["nuclear"]), SOURCE_COLOURS["nuclear"])
    row("Rooftop solar", mw(f["solar"]), SOURCE_COLOURS["solar"])
    row("Battery", mw(f["battery"], sign=True), SOURCE_COLOURS["battery"])
    row("Flywheels", mw(f["flywheels"], sign=True), SOURCE_COLOURS["flywheels"])
    row("Backup generators", mw(f["backup"]), SOURCE_COLOURS["backup"])
    row("Demand", mw(f["demand"]))
    row("   of which data center", mw(f["data_center"]))
    gap_kw = (f["demand"] - grid.sources_mw) * 1000
    row("Sources = demand", f"{grid.sources_mw:.2f} = {f['demand']:.2f}")
    row("   spinning mass covers", f"{gap_kw:+.0f} kW")
    mode = grid.brain_mode
    screen.blit(font.render("Brain", True, MUTED), (x, y))
    screen.blit(font.render(mode.upper(), True, MODE_COLOUR.get(mode, TEXT)), (x + 60, y))
    y += line
    last = grid.decisions(1)
    screen.blit(font.render(fit(font, last[0] if last else "no decisions yet", width), True, TEXT), (x, y))


def draw_brain_log(screen, title_font, font, rect: pygame.Rect, grid, n: int = 5):
    """The brain's last n decisions, newest at the bottom."""
    pygame.draw.rect(screen, HEADER, rect, border_radius=8)
    x, y = rect.x + 10, rect.y + 6
    mode = grid.brain_mode if grid is not None else "normal"
    screen.blit(title_font.render("BRAIN LOG", True, ACCENT), (x, y))
    tag = font.render(mode.upper(), True, MODE_COLOUR.get(mode, TEXT))
    screen.blit(tag, (rect.right - 10 - tag.get_width(), y + 1))
    y += title_font.get_linesize() + 2
    lines = grid.decisions(n) if grid is not None else []
    if not lines:
        screen.blit(font.render("No decisions yet.", True, MUTED), (x, y))
    for text in lines:
        screen.blit(font.render(fit(font, text, rect.width - 20), True, TEXT), (x, y))
        y += font.get_linesize()
