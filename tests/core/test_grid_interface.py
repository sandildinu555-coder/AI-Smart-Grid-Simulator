"""The brain <-> world messages are neutral: plain data that imports neither side."""

import ast
from pathlib import Path

from smart_grid.core.grid_interface import Command, GridStatus, MeterReading

SOURCE = Path(__file__).resolve().parents[2] / "src" / "smart_grid" / "core" / "grid_interface.py"


def test_the_messages_import_nothing_from_the_project():
    tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
    modules = [alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names]
    modules += [node.module or "" for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)]
    assert not [m for m in modules if m.startswith(("smart_grid", "ui", "scripts"))]


def test_an_empty_command_changes_nothing():
    command = Command()
    assert command.nuclear_setpoint_mw is None and command.battery_mw is None and command.flywheel_mw is None
    assert command.open_breakers == () and command.arm_on_reactor_trip is None
    assert command.arm_on_module_trip is None and command.nuclear_modules is None


def test_messages_are_frozen():
    reading = MeterReading(time_utc=None, area_kw={}, total_demand_kw=0.0, rooftop_solar_kw=0.0)
    try:
        reading.total_demand_kw = 1.0
    except AttributeError:
        pass
    else:
        raise AssertionError("a MeterReading must not change after it is sent")
    assert "frequency_hz" in GridStatus.__dataclass_fields__
