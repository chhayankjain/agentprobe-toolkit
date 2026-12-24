"""pytest plugin: the ``probe`` fixture, the ``agentprobe`` marker and ``--agentprobe-report``.

Installed with the package and loaded by pytest automatically (``pytest11`` entry
point), so a fault test needs no ``conftest.py``::

    def test_checkout_survives_a_timeout(probe):
        tools = probe.wrap({"payment_status": payment_status})
        probe.on("payment_status").fail_first(1, with_="timeout")
        result = probe.run(lambda q: answer(q, tools), "Did order 42 go through?")
        result.assert_answer_contains("confirmed")

The fixture is a fresh, entered probe for each test. When the test body returns,
the probe closes and the gate runs as part of the test, so a scenario that never
fired or a required assertion that didn't pass fails the test itself (not its
teardown). If the test raises, the probe closes and the gate is skipped: the
test's own failure is the reason.

Options for one test, or a whole module with ``pytestmark``::

    @pytest.mark.agentprobe(enforce=False, redact_keys=["account_id"])

``pytest --agentprobe-report=PATH`` writes a JSON report of every test that used
the fixture. In GitHub Actions, the same tests are listed on the job's summary page
(``--agentprobe-summary=off`` turns that off). Disable the plugin with
``-p no:agentprobe``; a ``probe`` fixture in your own ``conftest.py`` takes
precedence over this one.

This module imports nothing from AgentProbe until a test uses the fixture, so it
costs nothing in pytest sessions that don't. It needs pytest 8 or later; on older
pytest it registers only the marker, the option and a fixture that explains the
requirement, so having AgentProbe installed can't break an unrelated test suite.
"""

from __future__ import annotations

import contextlib
import dataclasses
import json
import os
import re
import tempfile
from collections.abc import Generator
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

if TYPE_CHECKING:
    from agentprobe.probe import GateReport, Probe

#: JSON layout of ``--agentprobe-report`` (independent of the per-result schema).
REPORT_SCHEMA_VERSION = "1.0"

_PYTEST_MAJOR = int(pytest.__version__.split(".")[0])
#: The plugin uses ``pytest.StashKey``, ``config.stash``/``item.stash`` and
#: new-style hook wrappers (pluggy 1.3+), which pytest 8 guarantees. Nothing that
#: needs them is touched or registered on older pytest.
_SUPPORTED = _PYTEST_MAJOR >= 8

_REQUIRES = (
    "the agentprobe pytest plugin needs pytest 8 or later (found {version}); "
    "use `with agentprobe.testing.probe() as p:` instead"
)


def pytest_addoption(parser: Any) -> None:
    group = parser.getgroup("agentprobe")
    group.addoption(
        "--agentprobe-report",
        metavar="PATH",
        default=None,
        help="write a JSON report of every test that used the agentprobe `probe` fixture",
    )
    group.addoption(
        "--agentprobe-summary",
        choices=("auto", "off"),
        default="auto",
        help="in GitHub Actions, list the tests that used the `probe` fixture on the job's "
        "summary page (auto, the default), or don't (off)",
    )


def pytest_configure(config: Any) -> None:
    config.addinivalue_line(
        "markers",
        "agentprobe(**options): options for the `probe` fixture "
        "(enforce, redact, redact_keys, redact_patterns)",
    )
    if not _SUPPORTED:
        if config.getoption("agentprobe_report"):
            raise pytest.UsageError(
                "--agentprobe-report: " + _REQUIRES.format(version=pytest.__version__)
            )
        return
    config.stash[_ENTRIES] = []
    config.stash[_PAGE] = []
    config.stash[_SUMMARY] = config.getoption("agentprobe_summary") != "off" and bool(
        os.environ.get("GITHUB_STEP_SUMMARY")
    )


@pytest.fixture
def probe(request: Any) -> Generator[Probe, None, None]:
    """A fresh probe, entered for this test; the gate runs when the test returns."""
    from agentprobe.errors import ProbeError

    if not _SUPPORTED:
        raise ProbeError(_REQUIRES.format(version=pytest.__version__))
    from agentprobe.testing import probe as make_probe

    marker = request.node.get_closest_marker("agentprobe")
    options: dict[str, Any] = {}
    if marker is not None:
        if marker.args:
            raise ProbeError("@pytest.mark.agentprobe takes keyword options only")
        options = dict(marker.kwargs)
    p = make_probe(**options)
    p.__enter__()
    request.node.stash[_STATE] = _TestState(p)
    try:
        yield p
    finally:
        # The call phase normally closes it; this covers a test whose body never
        # ran (a later fixture failed) or was interrupted.
        p.close()


@dataclasses.dataclass
class _TestState:
    """What the plugin knows about one test that used the fixture."""

    probe: Probe
    gate: GateReport | None = None  # None: the gate didn't run (the body didn't return)
    gate_failed: bool = False  # the gate failed and failed the test
    phases: dict[str, str] = dataclasses.field(default_factory=dict)


#: ``AGENTPROBE_REPORT_KEY`` as it was when pytest started, before any test or app code ran:
#: an app that scrubs ``*_KEY`` variables can't take it away from the sweeps' reports.
_REPORT_KEY = os.environ.get("AGENTPROBE_REPORT_KEY", "")


def report_key() -> str:
    """The report key as set when pytest started (empty if none was)."""
    return _REPORT_KEY


#: The test running now: (its identity without parameter values, its full node ID).
_CURRENT: tuple[str, str] | None = None


def current_test() -> str | None:
    """The running test's node ID with each parameter replaced by its position
    (``tests/test_chat.py::test_chat[user#0]``): safe to show, since a parameter value
    may be private. None outside a test."""
    return _CURRENT[0] if _CURRENT else None


def current_test_nodeid() -> str | None:
    """The running test's full node ID, parameter values included: for a keyed hash
    that matches the same case across runs, never to be shown or saved."""
    return _CURRENT[1] if _CURRENT else None


def _test_identity(item: Any) -> str:
    indices = getattr(getattr(item, "callspec", None), "indices", None) or {}
    # The test's own name, without parameter IDs (which may contain "[" or "::").
    base = item.nodeid[: -len(item.name)] + item.originalname if indices else item.nodeid
    if not indices:
        return str(base)
    return f"{base}[{','.join(f'{name}#{i}' for name, i in sorted(indices.items()))}]"


if _SUPPORTED:
    _STATE = pytest.StashKey[_TestState]()
    _ENTRIES = pytest.StashKey[list[dict[str, Any]]]()
    _SUMMARY = pytest.StashKey[bool]()  # write the GitHub Actions job summary
    _PAGE = pytest.StashKey[list[dict[str, Any]]]()  # the job page's entries

    @pytest.hookimpl(wrapper=True)
    def pytest_runtest_protocol(
        item: pytest.Item, nextitem: Any
    ) -> Generator[None, object, object]:
        """Note which test is running, for sweeps that save their report."""
        global _CURRENT
        _CURRENT = (_test_identity(item), item.nodeid)
        try:
            return (yield)
        finally:
            _CURRENT = None

    @pytest.hookimpl(wrapper=True)
    def pytest_runtest_call(item: pytest.Item) -> Generator[None, object, object]:
        """Close the test's probe when its body ends, and run the gate as part of
        the test, so a failing gate fails the test rather than its teardown."""
        try:
            result = yield
        except BaseException:
            state = item.stash.get(_STATE, None)
            if state is not None:
                state.probe.close()  # the test's own failure is the reason; no gate
            raise
        state = item.stash.get(_STATE, None)
        if state is None:
            return result
        p = state.probe
        p.close()
        state.gate = p.gate()
        if p._enforce and not state.gate.passed:
            from agentprobe.probe import ProbeGateError

            state.gate_failed = True
            raise ProbeGateError(str(state.gate))
        return result

    @pytest.hookimpl(wrapper=True)
    def pytest_runtest_makereport(
        item: pytest.Item, call: pytest.CallInfo[None]
    ) -> Generator[None, pytest.TestReport, pytest.TestReport]:
        """Record each phase's outcome as pytest decided it; after teardown, the
        test's report entry is complete. When the test body or its gate failed, each
        run's narrative is added to the test's properties, so ``--junitxml`` carries it
        to CI test viewers (pytest writes properties from the teardown report, which is
        built after this)."""
        report = yield
        state = item.stash.get(_STATE, None)
        if state is None:
            return report
        if report.when == "call" and report.failed:
            item.user_properties.extend(("agentprobe", text) for text in _narratives(state))
        outcome: str = report.outcome
        if hasattr(report, "wasxfail"):
            outcome = "xfailed" if report.skipped else "xpassed"
        state.phases[report.when] = outcome
        if report.when == "teardown" and item.config.getoption("agentprobe_report"):
            item.config.stash[_ENTRIES].append(_entry(item.nodeid, state))
        if report.when == "teardown" and item.config.stash[_SUMMARY]:
            item.config.stash[_PAGE].append(_page_entry(item, _entry(item.nodeid, state)))
        return report

    def pytest_sessionfinish(session: pytest.Session) -> None:
        config = session.config
        worker = getattr(config, "workerinput", {}).get("workerid")  # pytest-xdist
        page = config.stash[_PAGE]
        if config.stash[_SUMMARY] and page:
            from agentprobe._github_summary import pytest_markdown, write_step_summary

            write_step_summary(pytest_markdown(page, worker))
        path = config.getoption("agentprobe_report")
        if not path:
            return
        import agentprobe

        target = Path(path if worker is None else f"{path}.{worker}")
        target.parent.mkdir(parents=True, exist_ok=True)
        report = {
            "schema_version": REPORT_SCHEMA_VERSION,
            "agentprobe_version": agentprobe.__version__,
            "tests": config.stash[_ENTRIES],
        }
        _write_private(target, _dump(report))


def _test_label(item: Any) -> str:
    """The test as the job page shows it: parameters by position
    (``tests/test_chat.py::test_chat[user#0]``), never their values or IDs, which may be
    private."""
    indices = getattr(getattr(item, "callspec", None), "indices", None) or {}
    if not indices:
        return str(item.nodeid)
    # The test's own name, without parameter IDs (which may contain "[" or "::").
    base = item.nodeid[: -len(item.name)] + item.originalname
    return f"{base}[{','.join(f'{name}#{i}' for name, i in sorted(indices.items()))}]"


#: Shortest parameter value replaced in a narrative: shorter ones ("1", "us") would
#: match ordinary words, so a test with one gets no narrative on the page at all.
_MIN_SCRUB = 4


def _page_entry(item: Any, entry: dict[str, Any]) -> dict[str, Any]:
    """*entry* as the job page may show it: the test by position, and its narratives with
    every parameter value and ID replaced by the parameter's name, in any letter case. A
    value that can't be replaced reliably (too short, or not text or a number) hides the
    narratives."""
    callspec = getattr(item, "callspec", None)
    page = {**entry, "test": _test_label(item)}
    if callspec is None:
        return page
    values: list[tuple[str, str]] = []
    hide = False
    for name, value in callspec.params.items():
        if isinstance(value, bool) or not isinstance(value, (str, int, float)):
            hide = True
            continue
        values.append((str(value), f"<{name}>"))
    values += [(part, "<id>") for part in str(callspec.id).split("-")]
    if any(len(text) < _MIN_SCRUB for text, _ in values if text):
        hide = True
    hidden = (
        "(not shown: this test's parameter values can't be removed from it reliably; see "
        "the JSON report, --agentprobe-report)"
    )

    # Each word of a value too, as a whole word: an answer may repeat only part of it
    # ("JANE DOE" from "Jane Doe, 12 Elm St"). Words of one or two letters ("St") would
    # match ordinary text, so they stay; numbers are hidden at any length.
    words = {
        w for value, _ in values for w in re.findall(r"\w+", value) if len(w) >= 3 or w.isdigit()
    }

    def scrub(text: str) -> str:
        """*text* without the test's parameter values or their words, in any letter case,
        or a note when that can't be done."""
        if not text or hide:
            return hidden if text else text
        for value, name in sorted(values, key=lambda v: -len(v[0])):
            if value:
                text = re.sub(re.escape(value), name, text, flags=re.IGNORECASE)
        for word in sorted(words, key=len, reverse=True):
            text = re.sub(rf"\b{re.escape(word)}\b", "<…>", text, flags=re.IGNORECASE)
        return text

    # Every free text the page shows: each run's narrative and the gate's failures (a
    # failed check quotes what it expected, which can be a parameter value).
    page["results"] = [
        {"narrative": scrub(r.get("narrative") or "")} for r in entry.get("results", [])
    ]
    if entry.get("gate"):
        page["gate"] = {**entry["gate"], "failures": [scrub(f) for f in entry["gate"]["failures"]]}
    return page


def _narratives(state: _TestState) -> list[str]:
    """Each run's narrative, for a failed test's JUnit properties. Only failed tests get
    them: a narrative quotes the answer (redacted), which a passing test's XML doesn't
    need to carry. A narrative that can't be built is reported in its place; it must
    never turn a test's failure into an error for the whole pytest run."""
    texts = []
    for result in state.probe._results:
        try:
            texts.append(result.narrative())
        except Exception as exc:  # noqa: BLE001 - a report must not crash pytest
            texts.append(f"(the narrative could not be built: {type(exc).__name__})")
    return texts


def _dump(report: dict[str, Any]) -> str:
    try:
        return json.dumps(report, indent=2, sort_keys=True) + "\n"
    except TypeError:  # keys that can't be sorted together (an int and a str)
        return json.dumps(report, indent=2) + "\n"


def _write_private(target: Path, text: str) -> None:
    """Write *text* to *target* atomically. The temporary file gets a random name and is
    created exclusively, readable by the owner only, so another user can't redirect or
    read the write; a failed write leaves any previous report in place."""
    fd, tmp = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp, target)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise


def _overall(state: _TestState) -> str:
    """One outcome for the test, from pytest's own phase reports.

    A failure wins over everything else, as in pytest: setup first (the body
    never ran), then the body or gate, then teardown. Only without a failure do
    skipped, xfailed and xpassed apply.
    """
    setup = state.phases.get("setup")
    call = state.phases.get("call")
    teardown = state.phases.get("teardown")
    if setup == "failed":
        return "error"  # the body never ran
    if call == "failed":
        return "gate_failed" if state.gate_failed else "failed"
    if teardown == "failed":
        return "error"  # teardown raised after the body passed, skipped or xfailed
    if setup in ("skipped", "xfailed"):
        return setup
    if call in ("skipped", "xfailed", "xpassed"):
        return call
    return "passed"


def _entry(nodeid: str, state: _TestState) -> dict[str, Any]:
    return {
        # Parametrized IDs can carry the parameter values: redacted like the results,
        # keeping the test's file and name, so it can still be found.
        "test": state.probe._redactor.text(nodeid),
        "outcome": _overall(state),
        "phases": dict(state.phases),
        "gate": None if state.gate is None else dataclasses.asdict(state.gate),
        "results": [r.to_dict() for r in state.probe._results],
    }
