"""Installing AgentProbe must not break a test suite on pytest older than 8.

pytest loads the plugin automatically, so on older pytest the plugin may only
register its marker, its option and a fixture that explains the requirement.
Run with the interpreter of an environment that has the old pytest and
agentprobe-toolkit installed:

    python .github/scripts/check_plugin_old_pytest.py
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

TESTS = """
import pytest

def test_unrelated():
    assert 1 + 1 == 2

@pytest.mark.agentprobe(enforce=False)
def test_marker_is_registered():
    pass

def test_uses_the_fixture(probe):
    pass
"""


def pytest_run(project: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", *args],
        cwd=project,
        capture_output=True,
        text=True,
    )


def main() -> int:
    import pytest

    print(f"pytest {pytest.__version__}, Python {sys.version.split()[0]}")
    assert int(pytest.__version__.split(".")[0]) < 8, "run this with pytest older than 8"
    with tempfile.TemporaryDirectory() as tmp:
        project = Path(tmp)
        (project / "test_smoke.py").write_text(TESTS)

        run = pytest_run(project, "-rA", "--strict-markers")
        out = run.stdout + run.stderr
        print(out)
        assert "PASSED test_smoke.py::test_unrelated" in out, "an unrelated test didn't pass"
        assert "PASSED test_smoke.py::test_marker_is_registered" in out, "marker not registered"
        assert "ERROR test_smoke.py::test_uses_the_fixture" in out
        assert "needs pytest 8 or later" in out, "the fixture didn't explain the requirement"

        run = pytest_run(project, "--agentprobe-report=report.json", "-k", "unrelated")
        out = run.stdout + run.stderr
        print(out)
        assert run.returncode != 0 and "needs pytest 8 or later" in out
        assert not (project / "report.json").exists()
    print("OK: the plugin doesn't break pytest", pytest.__version__)
    return 0


if __name__ == "__main__":
    sys.exit(main())
