"""THE BIG RULE: the grid brain never looks inside the city.

The brain (src/smart_grid/grid_brain/ and the scripts that train or run it) may use:
  - its own package, smart_grid.grid_brain;
  - the neutral brain <-> world messages, smart_grid.core.grid_interface;
  - outside libraries (numpy, pandas, torch, scikit-learn, yaml, matplotlib...).
It may read data_for_brain/, config/brain.yaml and config/grid.yaml: nothing else.

Each test FAILS if the rule is broken:
  1. a brain file imports any other project module (the city's engine, the
     grid equipment, the solar model, the city's core modules, the app, ui);
  2. a brain file names a city file in its code (config/city.yaml, data_for_city/...);
  3. importing the brain in a fresh Python drags a city module in through a
     side door (an allowed module that imports a forbidden one);
  4. the forecaster touches the area meters (they are for locating faults only).
The last tests prove the checker itself catches each kind of break.
"""

import ast
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
BRAIN_PACKAGE = ROOT / "src" / "smart_grid" / "grid_brain"
BRAIN_SCRIPTS = [ROOT / "scripts" / "train_forecaster.py"]          # brain-side scripts (more come later)
FORECASTER_FILES = [BRAIN_PACKAGE / "nuclear_forecast.py", ROOT / "scripts" / "train_forecaster.py"]

ALLOWED = ("smart_grid.grid_brain", "smart_grid.core.grid_interface")
PROJECT = ("smart_grid", "ui", "scripts", "app", "tests")            # top-level names that are OUR code
CITY_FILES = ("city.yaml", "dataset.yaml", "solar.yaml", "data_for_city", "dream_city_",
              "virtual_city_engine", "grid_assets")


def brain_files() -> list[Path]:
    return sorted(BRAIN_PACKAGE.glob("*.py")) + [path for path in BRAIN_SCRIPTS if path.exists()]


# ═══════════════════════════════════════════════════════════════════════════
# The checker: read a file's code (not its docstrings) with Python's own parser
# ═══════════════════════════════════════════════════════════════════════════

def imported_names(source: str, package: str = "smart_grid.grid_brain") -> list[str]:
    """Everything a file imports, as full dotted names.

    `from smart_grid.core import city` gives "smart_grid.core.city", so a
    forbidden module can't hide behind its allowed parent package. Relative
    imports (`from ..x import y`) are resolved against `package`.
    """
    names = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            names += [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if node.level:
                parts = package.split(".")
                base = parts[: len(parts) - (node.level - 1)]
                module = ".".join(base + ([module] if module else []))
            names += [module if alias.name == "*" else f"{module}.{alias.name}" for alias in node.names]
    return names


def forbidden_imports(source: str) -> list[str]:
    """The project modules a brain file imports that it isn't allowed to."""
    return [name for name in imported_names(source)
            if name.split(".")[0] in PROJECT and not name.startswith(ALLOWED)]


def code_strings(source: str) -> list[str]:
    """Every string written in the code, except docstrings: a docstring may
    EXPLAIN the rule ("never reads config/city.yaml"), code may not break it."""
    tree = ast.parse(source)
    docstrings = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
                docstrings.add(id(first.value))
    return [node.value for node in ast.walk(tree)
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docstrings]


def forbidden_text(source: str) -> list[str]:
    """City file names written in the code (not in docstrings)."""
    return [text for text in code_strings(source) if any(name in text for name in CITY_FILES)]


def code_words(source: str) -> list[str]:
    """Every name (variables, attributes, functions, arguments) and code string in a file."""
    words = code_strings(source)
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Name):
            words.append(node.id)
        elif isinstance(node, ast.Attribute):
            words.append(node.attr)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            words.append(node.name)
        elif isinstance(node, ast.arg):
            words.append(node.arg)
    return words


# ═══════════════════════════════════════════════════════════════════════════
# 1-2. Every brain file: only allowed imports, no city files in its code
# ═══════════════════════════════════════════════════════════════════════════

def test_there_is_a_brain_to_check():
    assert len(brain_files()) >= 3                       # __init__, brain_data, nuclear_forecast (+ scripts)


@pytest.mark.parametrize("path", brain_files(), ids=lambda p: p.name)
def test_brain_file_imports_nothing_from_the_city(path):
    assert forbidden_imports(path.read_text(encoding="utf-8")) == []


@pytest.mark.parametrize("path", brain_files(), ids=lambda p: p.name)
def test_brain_file_names_no_city_file(path):
    assert forbidden_text(path.read_text(encoding="utf-8")) == []


# ═══════════════════════════════════════════════════════════════════════════
# 3. No side doors: import the whole brain in a fresh Python, list what loaded
# ═══════════════════════════════════════════════════════════════════════════

def test_importing_the_brain_loads_no_city_module():
    modules = [f"smart_grid.grid_brain.{p.stem}" for p in sorted(BRAIN_PACKAGE.glob("*.py")) if p.stem != "__init__"]
    modules += [f"scripts.{p.stem}" for p in BRAIN_SCRIPTS if p.exists()]
    code = ("import importlib, sys\n"
            + "".join(f"importlib.import_module({m!r})\n" for m in modules)
            + "print('\\n'.join(sorted(sys.modules)))")
    result = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=600)
    assert result.returncode == 0, result.stderr
    loaded = result.stdout.split()
    ours = [m for m in loaded if m.split(".")[0] in PROJECT]
    allowed_parents = {"smart_grid", "smart_grid.core", "scripts"}
    side_doors = [m for m in ours if m not in allowed_parents and not m.startswith(ALLOWED)
                  and m not in {f"scripts.{p.stem}" for p in BRAIN_SCRIPTS}]
    assert side_doors == []
    assert "pygame" not in loaded


# ═══════════════════════════════════════════════════════════════════════════
# 4. The forecaster never touches the area meters
# ═══════════════════════════════════════════════════════════════════════════

@pytest.mark.parametrize("path", [p for p in FORECASTER_FILES if p.exists()], ids=lambda p: p.name)
def test_the_forecaster_never_touches_the_area_meters(path):
    words = code_words(path.read_text(encoding="utf-8"))
    assert [w for w in words if "area_meter" in w] == []


# ═══════════════════════════════════════════════════════════════════════════
# The checker works: each kind of break is caught
# ═══════════════════════════════════════════════════════════════════════════

@pytest.mark.parametrize("bad", [
    "from smart_grid.virtual_city_engine.engine import VirtualCityEngine",
    "import smart_grid.grid_assets.battery",
    "from smart_grid.core import city",
    "from smart_grid import solar",
    "from ..virtual_city_engine import data_center",
    "import ui.city_view",
])
def test_the_checker_catches_a_city_import(bad):
    assert forbidden_imports(bad)


@pytest.mark.parametrize("fine", [
    "from smart_grid.grid_brain.brain_data import load_meter_log",
    "from smart_grid.core.grid_interface import MeterReading",
    "from smart_grid.core import grid_interface",
    "from . import brain_data",
    "import numpy as np\nimport torch",
])
def test_the_checker_allows_the_brain_its_own_modules(fine):
    assert forbidden_imports(fine) == []


def test_the_checker_catches_a_city_file_in_code_but_not_in_a_docstring():
    assert forbidden_text("path = ROOT / 'config' / 'city.yaml'")
    assert forbidden_text("df = read_csv('data_for_city/processed/x.csv')")
    assert forbidden_text('"""This brain never reads config/city.yaml."""') == []


def test_the_checker_catches_the_forecaster_reading_area_meters():
    words = code_words("meters = load_area_meters(config)")
    assert any("area_meter" in w for w in words)


# ═══════════════════════════════════════════════════════════════════════════
# 5. The other side of the wall: the world never imports the brain
#    (only the wiring may join them: scripts/run_brain_scenarios.py and
#    src/smart_grid/control_room/, the app's control room)
# ═══════════════════════════════════════════════════════════════════════════

WORLD_PACKAGES = [ROOT / "src" / "smart_grid" / "virtual_city_engine", ROOT / "src" / "smart_grid" / "grid_assets"]
CONTROL_ROOM = ROOT / "src" / "smart_grid" / "control_room"


@pytest.mark.parametrize("path", [p for folder in WORLD_PACKAGES for p in sorted(folder.glob("*.py"))],
                         ids=lambda p: f"{p.parent.name}/{p.name}")
def test_the_world_imports_neither_the_brain_nor_the_control_room(path):
    package = f"smart_grid.{path.parent.name}"
    names = imported_names(path.read_text(encoding="utf-8"), package)
    assert not [n for n in names if n.startswith(("smart_grid.grid_brain", "smart_grid.control_room"))]


@pytest.mark.parametrize("path", sorted(CONTROL_ROOM.glob("*.py")), ids=lambda p: p.name)
def test_the_control_room_draws_nothing(path):
    """The wiring is engine side too: no Pygame, no ui (a web front end could replace them)."""
    names = imported_names(path.read_text(encoding="utf-8"), "smart_grid.control_room")
    assert not [n for n in names if n.split(".")[0] in ("pygame", "ui")]
