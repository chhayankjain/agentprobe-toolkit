"""The release check on what the sdist and wheel contain (.github/scripts)."""

from __future__ import annotations

import importlib.util
import io
import tarfile
import zipfile
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / ".github" / "scripts" / "check_dist_contents.py"
if not SCRIPT.exists():  # the sdist ships tests but not .github
    pytest.skip("the release scripts aren't in this checkout", allow_module_level=True)

_spec = importlib.util.spec_from_file_location("check_dist_contents", SCRIPT)
assert _spec is not None and _spec.loader is not None
check = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(check)

ROOT = "agentprobe_toolkit-9.9.9"
SDIST_FILES = [
    "pyproject.toml",
    "PKG-INFO",
    "LICENSE",
    "README.md",
    "agentprobe/__init__.py",
    "agentprobe/py.typed",
    "agentprobe/pytest_plugin.py",
    "tests/test_x.py",
]
INFO = "agentprobe_toolkit-9.9.9.dist-info"
ENTRY_POINTS = "[pytest11]\nagentprobe = agentprobe.pytest_plugin\n"
WHEEL_FILES = [
    "agentprobe/__init__.py",
    "agentprobe/py.typed",
    "agentprobe/pytest_plugin.py",
    f"{INFO}/METADATA",
    f"{INFO}/RECORD",
    f"{INFO}/WHEEL",
    f"{INFO}/entry_points.txt",
]


def _sdist(tmp_path: Path, files: list[str], root: str = ROOT) -> Path:
    path = tmp_path / f"{ROOT}.tar.gz"
    with tarfile.open(path, "w:gz") as tar:
        for name in files:
            full = (
                name
                if "/" in name and name.split("/", 1)[0].startswith("agentprobe_toolkit-")
                else f"{root}/{name}"
            )
            data = b"x"
            info = tarfile.TarInfo(full)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return path


def _wheel(tmp_path: Path, files: list[str], entry_points: str = ENTRY_POINTS) -> Path:
    path = tmp_path / f"{ROOT}-py3-none-any.whl"
    with zipfile.ZipFile(path, "w") as whl:
        for name in files:
            whl.writestr(name, entry_points if name.endswith("entry_points.txt") else "x")
    return path


def test_a_complete_distribution_passes(tmp_path):
    assert check.check_sdist(_sdist(tmp_path, SDIST_FILES)) == []
    assert check.check_wheel(_wheel(tmp_path, WHEEL_FILES)) == []


@pytest.mark.parametrize(
    ("files", "problem"),
    [
        ([f for f in SDIST_FILES if f != "pyproject.toml"], "missing pyproject.toml"),
        ([f for f in SDIST_FILES if f != "agentprobe/py.typed"], "missing agentprobe/py.typed"),
        ([*SDIST_FILES, "research/samples/demo/pyproject.toml"], "unexpected file research/"),
        ([*SDIST_FILES, "tests/sample/pyproject.toml"], "manifest other than the root"),
        ([*SDIST_FILES, "pyproject.toml"], "pyproject.toml is in the archive 2 times"),
        ([*SDIST_FILES, "agentprobe_toolkit-0.0.1/README.md"], "expected one root directory"),
    ],
    ids=[
        "no pyproject",
        "no py.typed",
        "sample project",
        "nested manifest",
        "duplicate",
        "two roots",
    ],
)
def test_a_bad_sdist_is_rejected(tmp_path, files, problem):
    problems = check.check_sdist(_sdist(tmp_path, files))
    assert any(problem in p for p in problems), problems


@pytest.mark.parametrize(
    ("files", "entry_points", "problem"),
    [
        (WHEEL_FILES[1:], ENTRY_POINTS, "missing agentprobe/__init__.py"),
        ([f for f in WHEEL_FILES if not f.endswith("RECORD")], ENTRY_POINTS, "RECORD"),
        (WHEEL_FILES, "[console_scripts]\nx = y\n", "pytest11 entry point"),
        ([*WHEEL_FILES, "tests/test_x.py"], ENTRY_POINTS, "unexpected file tests/test_x.py"),
        (
            [*WHEEL_FILES, "agentprobe_toolkit-0.0.1.dist-info/METADATA"],
            ENTRY_POINTS,
            "one .dist-info",
        ),
    ],
    ids=["no package", "no RECORD", "no plugin", "stray file", "two dist-infos"],
)
def test_a_bad_wheel_is_rejected(tmp_path, files, entry_points, problem):
    problems = check.check_wheel(_wheel(tmp_path, files, entry_points))
    assert any(problem in p for p in problems), problems


def test_a_duplicate_wheel_entry_is_rejected(tmp_path):
    path = tmp_path / f"{ROOT}-py3-none-any.whl"
    with zipfile.ZipFile(path, "w") as whl:
        for name in WHEEL_FILES:
            whl.writestr(name, ENTRY_POINTS if name.endswith("entry_points.txt") else "x")
        with pytest.warns(UserWarning, match="Duplicate name"):
            whl.writestr("agentprobe/__init__.py", "again")
    assert any("2 times" in p for p in check.check_wheel(path))
