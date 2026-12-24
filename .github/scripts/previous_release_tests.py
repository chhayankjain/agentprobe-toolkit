"""Run the previous release's test suite against this code.

A test that passed in the last release and fails now is either a regression or an
intended change. Intended changes are listed, with the reason, in
``.github/compat/expected_changes.txt``; every other failure fails this check.

The previous release is the newest ``vX.Y.Z`` tag whose version is at most this one's
(``agentprobe.__version__``), or the tag given with ``--against``. The check copies this
working tree (with local changes) to a temporary folder, replaces its
``tests/`` with the release's, and runs the offline suite there, so this checkout isn't
changed. Run it from the repository root, with the test dependencies installed::

    python .github/scripts/previous_release_tests.py            # or: nox -s previous_release
    python .github/scripts/previous_release_tests.py --against v1.10.0
"""

from __future__ import annotations

import argparse
import io
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXPECTED = ROOT / ".github" / "compat" / "expected_changes.txt"
OFFLINE = "not slow and not integration"
_TAG = re.compile(r"^v(\d+)\.(\d+)\.(\d+)$")


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=ROOT, check=True, capture_output=True, text=True
    ).stdout


def _version() -> tuple[int, int, int]:
    text = (ROOT / "agentprobe" / "__init__.py").read_text(encoding="utf-8")
    m = re.search(r'^__version__ = "(\d+)\.(\d+)\.(\d+)"', text, re.M)
    if m is None:
        sys.exit("can't read __version__ from agentprobe/__init__.py")
    major, minor, patch = (int(x) for x in m.groups())
    return major, minor, patch


def previous_release() -> str:
    """The newest release tag at or below this version."""
    current = _version()
    tags = []
    for tag in _git("tag", "--list", "v*").split():
        m = _TAG.match(tag)
        if m:
            major, minor, patch = (int(x) for x in m.groups())
            if (major, minor, patch) <= current:
                tags.append(((major, minor, patch), tag))
    if not tags:
        sys.exit(
            "no release tag found at or below this version: fetch the tags "
            "(git fetch --tags, or actions/checkout with fetch-depth: 0)"
        )
    return max(tags)[1]


def expected_changes(tag: str) -> dict[str, str]:
    """The tests of *tag* that are allowed to fail, with why. Lines are
    ``<tag> <test id> <reason>``; entries for other tags are ignored, so the list
    starts empty again after each release."""
    out: dict[str, str] = {}
    for n, line in enumerate(EXPECTED.read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(None, 2)
        if len(parts) < 3:
            sys.exit(f"{EXPECTED.name}:{n}: expected '<tag> <test id> <reason>'")
        if parts[0] == tag:
            out[parts[1]] = parts[2]
    return out


def _copy_tree(dest: Path, tag: str) -> None:
    """This working tree's files (tracked, and new ones git doesn't ignore), with the
    release's tests in place of ours."""
    for name in _git("ls-files", "-z", "--cached", "--others", "--exclude-standard").split("\0"):
        src = ROOT / name
        if not name or name.startswith("tests/") or not src.is_file():
            continue
        target = dest / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, target)
    archive = subprocess.run(
        ["git", "archive", "--format=tar", tag, "tests"], cwd=ROOT, check=True, capture_output=True
    ).stdout
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        tar.extractall(dest, filter="data")


def _collected(tree: Path) -> set[str]:
    run = subprocess.run(
        [sys.executable, "-m", "pytest", "tests", "--collect-only", "-q", "-p", "no:cacheprovider"],
        cwd=tree,
        capture_output=True,
        text=True,
        env=_env(tree),
    )
    return {line.strip() for line in run.stdout.splitlines() if "::" in line}


def _env(tree: Path) -> dict[str, str]:
    import os

    env = dict(os.environ)
    # The copied package, never an installed or editable one.
    env["PYTHONPATH"] = os.pathsep.join([str(tree), env.get("PYTHONPATH", "")]).rstrip(os.pathsep)
    return env


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--against", help="the release tag to take the tests from")
    parser.add_argument("pytest_args", nargs="*", help="extra pytest arguments")
    args = parser.parse_args(argv)
    tag = args.against or previous_release()
    allowed = expected_changes(tag)
    print(f"Running the {tag} tests against this code ({len(allowed)} expected change(s))")
    sys.stdout.flush()
    with tempfile.TemporaryDirectory(prefix="agentprobe-previous-") as tmp:
        tree = Path(tmp)
        _copy_tree(tree, tag)
        check = subprocess.run(
            [sys.executable, "-c", "import agentprobe; print(agentprobe.__file__)"],
            cwd=tree,
            capture_output=True,
            text=True,
            env=_env(tree),
        )
        if not Path(check.stdout.strip()).resolve().is_relative_to(tree.resolve()):
            print(f"agentprobe was imported from {check.stdout.strip()!r}, not the copy")
            return 2
        unknown = sorted(set(allowed) - _collected(tree))
        if unknown:
            print(f"{EXPECTED.name} lists tests that {tag} doesn't have (a typo?):")
            print("\n".join(f"  {t}" for t in unknown))
            return 2
        deselect = [arg for t in allowed for arg in ("--deselect", t)]
        run = subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                "tests",
                "-q",
                "--tb=short",
                "-p",
                "no:cacheprovider",
                "-m",
                OFFLINE,
                *deselect,
                *args.pytest_args,
            ],
            cwd=tree,
            env=_env(tree),
        )
    if run.returncode not in (0, 5):
        print(
            f"\nA test from {tag} fails against this code. If the change is intended, add a "
            f"line to {EXPECTED.relative_to(ROOT)}:\n  {tag} <test id> <why it changed>"
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
