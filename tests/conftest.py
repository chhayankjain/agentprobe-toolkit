"""Shared fixtures."""

from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _reset_autogen_shim_state():
    """The AutoGen shim keeps per-thread throttle/retry/cache state. Tests run in
    one thread, so reset it around every test to keep tests independent."""
    try:
        from agentprobe.agents import autogen_agent as ag
    except ImportError:  # pragma: no cover
        yield
        return
    ag._activate(None, None)
    yield
    ag._activate(None, None)


@pytest.fixture(autouse=True)
def _no_ci_outputs(monkeypatch: pytest.MonkeyPatch) -> None:
    """When this suite runs in GitHub Actions, the pytest sessions and sweeps its tests
    start must not write to the real job summary, or save reports to a folder the
    environment names; the tests of those features set their own."""
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    monkeypatch.delenv("AGENTPROBE_REPORT_DIR", raising=False)
