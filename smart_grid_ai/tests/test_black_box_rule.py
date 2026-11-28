"""THE BIG RULE: the AI never looks inside the city.

The AI (smart_grid_ai/: every .py in it except its tests/, which are the
examiners, not the AI) may use:
  - its own package, smart_grid_ai;
  - the neutral AI <-> city messages, bridge.city_ai_messages;
  - outside libraries (numpy, pandas, torch, scikit-learn, yaml, matplotlib...).
It may read its own folder (smart_grid_ai/) and bridge/settings/grid.yaml: nothing else.

Each test FAILS if the rule is broken:
  1. an AI file imports any other project module (anything in dream_city, any
     bridge module except bridge.city_ai_messages, the app);
  2. an AI file names a city file or folder in its code (city.yaml, dream_city/...);
  3. importing the whole AI in a fresh Python drags a city module, another bridge
     module or Pygame in through a side door (an allowed module that imports a forbidden one);
  4. the forecaster touches the area meters (they are for locating faults only).
The checker tests prove the checker itself catches each kind of break.
  5. The other side of the wall: no dream_city file (except its tests) imports the
     AI, or any bridge module except bridge.city_ai_messages; and the control room
     (bridge/control_room/) draws nothing.
"""

import ast
import subprocess
import sys
from pathlib import Path

import pytest

from smart_grid_ai.folders import ROOT, SMART_GRID_AI

AI_TESTS = SMART_GRID_AI / "tests"                    # the examiners: not the AI's code
FORECASTER = SMART_GRID_AI / "nuclear_forecaster"     # Algorithm 1: never touches the area meters
DREAM_CITY = ROOT / "dream_city"
CONTROL_ROOM = ROOT / "bridge" / "control_room"

MESSAGES = "bridge.city_ai_messages"                  # the only bridge module either side may import
ALLOWED = ("smart_grid_ai", MESSAGES)
PROJECT = ("dream_city", "smart_grid_ai", "bridge", "app", "tests")      # top-level names that are OUR code
CITY_FILES = ("city.yaml", "dataset.yaml", "solar.yaml", "dream_city", "data_to_train_the_city",
              "clean_dataset", "raw_downloads", "power_equipment", "time_and_sky", "town_map",
              "electricity_use", "solar_panels", "city_drawing")


def python_files(folder: Path, leave_out: Path | None = None) -> list[Path]:
    """Every .py file in `folder` and its subfolders, except those inside `leave_out`."""
    return sorted(p for p in folder.rglob("*.py")
                  if "__pycache__" not in p.parts and (leave_out is None or leave_out not in p.parents))


def ai_files() -> list[Path]:
    return python_files(SMART_GRID_AI, leave_out=AI_TESTS)


def package_of(path: Path) -> str:
    """The package a file sits in, e.g. smart_grid_ai/nuclear_forecaster/x.py -> smart_grid_ai.nuclear_forecaster."""
    return ".".join(path.relative_to(ROOT).parent.parts)


def file_id(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


# ═══════════════════════════════════════════════════════════════════════════
# The checker: read a file's code (not its docstrings) with Python's own parser
# ═══════════════════════════════════════════════════════════════════════════

def imported_names(source: str, package: str = "smart_grid_ai") -> list[str]:
    """Everything a file imports, as full dotted names.

    `from dream_city.town_map import city_layout` gives "dream_city.town_map.city_layout",
    so a forbidden module can't hide behind its parent package. Relative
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


def is_ai_or_messages(name: str) -> bool:
    """smart_grid_ai and its modules (not its tests), or the messages."""
    if name == MESSAGES or name.startswith(MESSAGES + "."):
        return True
    return ((name == "smart_grid_ai" or name.startswith("smart_grid_ai."))
            and not name.startswith("smart_grid_ai.tests"))


def forbidden_imports(source: str, package: str = "smart_grid_ai") -> list[str]:
    """The project modules an AI file imports that it isn't allowed to."""
    return [name for name in imported_names(source, package)
            if name.split(".")[0] in PROJECT and not is_ai_or_messages(name)]


def code_strings(source: str) -> list[str]:
    """Every string written in the code, except docstrings: a docstring may
    EXPLAIN the rule ("never reads dream_city/settings/city.yaml"), code may not break it."""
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
    """City file and folder names written in the code (not in docstrings)."""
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
# 1-2. Every AI file: only allowed imports, no city files in its code
# ═══════════════════════════════════════════════════════════════════════════

def test_there_is_a_brain_to_check():
    assert len(ai_files()) >= 3                       # ai_data_loader, the forecaster, the control algorithm...


@pytest.mark.parametrize("path", ai_files(), ids=file_id)
def test_brain_file_imports_nothing_from_the_city(path):
    assert forbidden_imports(path.read_text(encoding="utf-8"), package_of(path)) == []


@pytest.mark.parametrize("path", ai_files(), ids=file_id)
def test_brain_file_names_no_city_file(path):
    assert forbidden_text(path.read_text(encoding="utf-8")) == []


# ═══════════════════════════════════════════════════════════════════════════
# 3. No side doors: import the whole AI in a fresh Python, list what loaded
# ═══════════════════════════════════════════════════════════════════════════

def test_importing_the_brain_loads_no_city_module():
    modules = [".".join(p.relative_to(ROOT).with_suffix("").parts) for p in ai_files()]
    modules = [m[: -len(".__init__")] if m.endswith(".__init__") else m for m in modules]
    code = ("import importlib, sys\n"
            + "".join(f"importlib.import_module({m!r})\n" for m in modules)
            + "print('\\n'.join(sorted(sys.modules)))")
    result = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=600)
    assert result.returncode == 0, result.stderr
    loaded = result.stdout.split()
    ours = [m for m in loaded if m.split(".")[0] in PROJECT]
    allowed_parents = {"bridge"}                        # the package that holds the messages
    side_doors = [m for m in ours if m not in allowed_parents and not is_ai_or_messages(m)]
    assert side_doors == []
    assert "pygame" not in loaded


# ═══════════════════════════════════════════════════════════════════════════
# 4. The forecaster never touches the area meters
# ═══════════════════════════════════════════════════════════════════════════

@pytest.mark.parametrize("path", python_files(FORECASTER), ids=file_id)
def test_the_forecaster_never_touches_the_area_meters(path):
    words = code_words(path.read_text(encoding="utf-8"))
    assert [w for w in words if "area_meter" in w] == []


# ═══════════════════════════════════════════════════════════════════════════
# The checker works: each kind of break is caught
# ═══════════════════════════════════════════════════════════════════════════

@pytest.mark.parametrize("bad", [
    "from dream_city.city_engine import VirtualCityEngine",
    "import dream_city.power_equipment.battery",
    "from dream_city.town_map import city_layout",
    "from dream_city import solar_panels",
    "from ..dream_city.electricity_use import data_center_power",
    "import dream_city.city_drawing.city_view",
])
def test_the_checker_catches_a_city_import(bad):
    assert forbidden_imports(bad)


@pytest.mark.parametrize("fine", [
    "from smart_grid_ai.ai_data_loader import load_meter_log",
    "from bridge.city_ai_messages import MeterReading",
    "from bridge import city_ai_messages",
    "from . import ai_data_loader",
    "import numpy as np\nimport torch",
])
def test_the_checker_allows_the_brain_its_own_modules(fine):
    assert forbidden_imports(fine) == []


def test_the_checker_catches_a_city_file_in_code_but_not_in_a_docstring():
    assert forbidden_text("path = ROOT / 'dream_city' / 'settings' / 'city.yaml'")
    assert forbidden_text("df = read_csv('dream_city/data_to_train_the_city/clean_dataset/x.csv')")
    assert forbidden_text('"""This AI never reads dream_city/settings/city.yaml."""') == []


def test_the_checker_catches_the_forecaster_reading_area_meters():
    words = code_words("meters = load_area_meters(config)")
    assert any("area_meter" in w for w in words)


# ═══════════════════════════════════════════════════════════════════════════
# 5. The other side of the wall: the city never imports the AI
#    (only the bridge may join them: bridge/run_stress_tests.py and
#    bridge/control_room/, the app's control room)
# ═══════════════════════════════════════════════════════════════════════════

@pytest.mark.parametrize("path", python_files(DREAM_CITY, leave_out=DREAM_CITY / "tests"), ids=file_id)
def test_the_world_imports_neither_the_brain_nor_the_control_room(path):
    """No Dream City file imports the AI, or any bridge module (the control room, the screens...)
    except the messages, bridge.city_ai_messages."""
    names = imported_names(path.read_text(encoding="utf-8"), package_of(path))
    assert not [n for n in names if n == "smart_grid_ai" or n.startswith("smart_grid_ai.")]
    assert not [n for n in names
                if (n == "bridge" or n.startswith("bridge.")) and not (n == MESSAGES or n.startswith(MESSAGES + "."))]


@pytest.mark.parametrize("path", python_files(CONTROL_ROOM), ids=file_id)
def test_the_control_room_draws_nothing(path):
    """The wiring is engine side too: no Pygame, no screens, no city drawing (a web front end could replace them)."""
    names = imported_names(path.read_text(encoding="utf-8"), package_of(path))
    assert not [n for n in names if n.split(".")[0] == "pygame"
                or n.startswith(("bridge.screens", "dream_city.city_drawing"))]
