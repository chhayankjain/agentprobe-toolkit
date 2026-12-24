"""Check the built sdist and wheel contain what should ship, and only that.

Usage: python .github/scripts/check_dist_contents.py dist/

The sdist may hold only the package, its tests, examples and docs, the experiment
scripts the tests import, and the top-level project files, all under one root
directory named for the release. It must have exactly one pyproject.toml, at that
root: another one (a sample project) would make dependency scanners attribute its
dependencies to agentprobe-toolkit. The wheel holds only the package and its metadata,
including the pytest plugin's entry point. No archive may list a file twice.
"""

from __future__ import annotations

import re
import sys
import tarfile
import zipfile
from collections import Counter
from pathlib import Path

SDIST_ALLOWED = re.compile(
    r"""^(?:
        agentprobe/.+
      | tests/.+
      | examples/.+
      | docs/.+
      | research/experiments/[^/]+\.py
      | research/experiments/schemas/[^/]+\.json
      | (?:ARCHITECTURE|CHANGELOG|CONTRIBUTING|GOVERNANCE|MAINTAINERS|README|RELEASE
          |ROADMAP|SECURITY|SUPPORT)\.md
      | action\.yml  # the composite Action: its tests read it
      | skills/[^/]+/SKILL\.md  # bundled skills: their tests read them
      | LICENSE | CITATION\.cff | pyproject\.toml | PKG-INFO | \.gitignore
    )$""",
    re.X,
)
SDIST_REQUIRED = (
    "pyproject.toml",
    "PKG-INFO",
    "LICENSE",
    "README.md",
    "agentprobe/__init__.py",
    "agentprobe/py.typed",
    "agentprobe/pytest_plugin.py",
)
WHEEL_PACKAGE = ("agentprobe/__init__.py", "agentprobe/py.typed", "agentprobe/pytest_plugin.py")
WHEEL_METADATA = ("METADATA", "RECORD", "WHEEL", "entry_points.txt")
MANIFESTS = re.compile(r"(?:^|/)(?:pyproject\.toml|setup\.py|setup\.cfg|requirements[^/]*\.txt)$")


def _duplicates(kind: str, names: list[str]) -> list[str]:
    return [f"{kind}: {n} is in the archive {k} times" for n, k in Counter(names).items() if k > 1]


def check_sdist(path: Path) -> list[str]:
    with tarfile.open(path) as tar:
        members = [m.name for m in tar.getmembers() if m.isfile()]
    expected_root = path.name.removesuffix(".tar.gz")
    roots = {m.split("/", 1)[0] for m in members}
    problems = []
    if roots != {expected_root}:
        problems.append(
            f"sdist: expected one root directory {expected_root}/, found {sorted(roots)}"
        )
    names = [m.split("/", 1)[1] for m in members if "/" in m]
    problems += _duplicates("sdist", names)
    problems += [f"sdist: unexpected file {n}" for n in names if not SDIST_ALLOWED.match(n)]
    problems += [f"sdist: missing {n}" for n in SDIST_REQUIRED if n not in names]
    extra = [n for n in names if MANIFESTS.search(n) and n != "pyproject.toml"]
    problems += [
        f"sdist: a project manifest other than the root pyproject.toml: {n}" for n in extra
    ]
    return problems


def check_wheel(path: Path) -> list[str]:
    with zipfile.ZipFile(path) as whl:
        names = [n for n in whl.namelist() if not n.endswith("/")]
        entry_points = ""
        info = [n for n in names if re.match(r"^agentprobe_toolkit-[^/]+\.dist-info/", n)]
        dist_info = {n.split("/", 1)[0] for n in info}
        if len(dist_info) == 1:
            ep = f"{next(iter(dist_info))}/entry_points.txt"
            if ep in names:
                entry_points = whl.read(ep).decode("utf-8", "replace")
    problems = _duplicates("wheel", names)
    problems += [
        f"wheel: unexpected file {n}"
        for n in names
        if not (n.startswith("agentprobe/") or n in info)
    ]
    problems += [f"wheel: missing {n}" for n in WHEEL_PACKAGE if n not in names]
    if len(dist_info) != 1:
        problems.append(f"wheel: expected one .dist-info directory, found {sorted(dist_info)}")
    else:
        root = next(iter(dist_info))
        problems += [
            f"wheel: missing {root}/{n}" for n in WHEEL_METADATA if f"{root}/{n}" not in names
        ]
        if not re.search(
            r"(?m)^\[pytest11\]\s*\nagentprobe\s*=\s*agentprobe\.pytest_plugin", entry_points
        ):
            problems.append(
                "wheel: the pytest11 entry point for agentprobe.pytest_plugin is missing"
            )
    return problems


def main(dist: Path) -> int:
    sdists, wheels = sorted(dist.glob("*.tar.gz")), sorted(dist.glob("*.whl"))
    if len(sdists) != 1 or len(wheels) != 1:
        print(
            f"expected one sdist and one wheel in {dist}, found {[p.name for p in sdists + wheels]}"
        )
        return 1
    problems = check_sdist(sdists[0]) + check_wheel(wheels[0])
    for problem in problems:
        print(problem)
    if not problems:
        print(f"ok: {sdists[0].name}, {wheels[0].name}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1] if len(sys.argv) > 1 else "dist")))
