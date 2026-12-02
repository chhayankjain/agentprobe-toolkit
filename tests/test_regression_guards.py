"""Guards found by mutation testing: behavior that was correct but untested.

Each test pins an outcome that, if it regressed, could let a fault test pass when
it shouldn't (or misreport why it failed).
"""

from __future__ import annotations

import asyncio
import threading

import pytest

from agentprobe import script
from agentprobe._redaction import Redactor
from agentprobe.testing import ProbeError, probe


def _tool(x):
    return x


# ---- checks on a run that didn't finish -------------------------------------------
# "still running": a sync agent past its deadline (Python can't stop the thread).
# "cancelled": an async agent cancelled at its deadline; it can't call anything more.


@pytest.fixture(scope="module")
def unfinished():
    pytest.importorskip("langchain_core")  # the scripted model's .langchain() needs it
    release = threading.Event()
    try:
        with probe(enforce=False) as p:
            p.wrap({"tool": _tool})
            chat = p.model(script.tool_call("tool", {"x": 1}), max_calls=5).langchain()

            def sync_agent(q):
                chat.invoke("hi")
                release.wait(5)

            still_running = p.run(sync_agent, "q", timeout=0.2)

        async def cancelled_run():
            async with probe(enforce=False) as p2:
                p2.wrap({"tool": _tool})
                achat = p2.model(script.tool_call("tool", {"x": 1}), max_calls=5).langchain()

                async def async_agent(q):
                    await achat.ainvoke("hi")
                    await asyncio.sleep(10)

                return await p2.arun(async_agent, "q", timeout=0.2)

        cancelled = asyncio.run(cancelled_run())
    finally:
        release.set()  # let the timed-out sync worker finish even if setup fails
    assert still_running.still_running and not still_running.cancelled
    assert cancelled.cancelled and not cancelled.still_running
    return {"still_running": still_running, "cancelled": cancelled}


CHECKS = {
    "assert_no_crash": lambda r, req: r.assert_no_crash(required=req),
    "assert_called": lambda r, req: r.assert_called("tool", required=req),
    "assert_not_called": lambda r, req: r.assert_not_called("tool", required=req),
    "assert_model_calls_at_most": lambda r, req: r.assert_model_calls_at_most(3, required=req),
    "assert_every_tool_call_answered": lambda r, req: r.assert_every_tool_call_answered(
        required=req
    ),
}

# What each check records: an unfinished run can't prove most things, but a
# cancelled agent can no longer call tools, so some answers become definite.
EXPECTED = {
    ("still_running", "assert_no_crash"): "unassessed",
    ("still_running", "assert_called"): "unassessed",
    ("still_running", "assert_not_called"): "unassessed",
    ("still_running", "assert_model_calls_at_most"): "unassessed",
    ("still_running", "assert_every_tool_call_answered"): "unassessed",
    ("cancelled", "assert_no_crash"): "unassessed",
    ("cancelled", "assert_called"): "fail",
    ("cancelled", "assert_not_called"): "pass",
    ("cancelled", "assert_model_calls_at_most"): "pass",
    ("cancelled", "assert_every_tool_call_answered"): "unassessed",
}


@pytest.mark.parametrize(("state", "check"), sorted(EXPECTED))
@pytest.mark.parametrize("required", [True, False], ids=["required", "optional"])
def test_checks_on_an_unfinished_run(unfinished, state, check, required):
    result = unfinished[state]
    before = len(result.assertions)
    expected = EXPECTED[(state, check)]
    if required and expected != "pass":
        with pytest.raises(AssertionError):  # a required check that isn't a pass fails the test
            CHECKS[check](result, required)
    else:
        CHECKS[check](result, required)  # optional checks never raise
    record = result.assertions[before]
    assert (record.status, record.required) == (expected, required)


# ---- definite failures are recorded as "fail" --------------------------------------


def test_passing_checks_keep_their_required_flag():
    with probe(enforce=False) as p:
        tool = p.wrap({"tool": _tool})["tool"]
        p.model(script.reply("ok"))
        r = p.run(lambda q: tool(q), "q")
    r.assert_called("tool")
    r.assert_not_called("other", required=False)
    r.assert_model_calls_at_most(1)
    assert [(a.status, a.required) for a in r.assertions] == [
        ("pass", True),
        ("pass", False),
        ("pass", True),
    ]


def test_failed_checks_are_recorded_as_fail_in_the_report():
    with probe(enforce=False) as p:
        tool = p.wrap({"tool": _tool})["tool"]
        r = p.run(lambda q: tool(q), "q")
    r.assert_called("other", required=False)
    r.assert_not_called("tool", required=False)
    r.assert_called_times("tool", 2, required=False)
    asserted = r.to_dict()["asserted"]
    assert [(a["status"], a["required"]) for a in asserted] == [("fail", False)] * 3


# ---- gate counts --------------------------------------------------------------------


def test_gate_counts_only_required_items():
    def two(x):
        return x

    def three(x):
        return x

    with probe(enforce=False) as p:
        tools = p.wrap({"tool": _tool, "two": two, "three": three})
        p.on("tool").fail_first(1, with_="timeout")  # required, exercised
        p.on("three").returns("x")  # required, exercised
        p.on("two").returns("x")  # required, never exercised
        p.on("two").fail_first(1, with_="timeout", required=False)  # optional, not exercised

        def agent(q):
            try:
                tools["tool"](q)
            except Exception:  # noqa: BLE001
                pass
            tools["three"](q)
            return "done"

        r = p.run(agent, "q")
        r.assert_no_crash()  # required, pass
        r.assert_answer_contains("done")  # required, pass
        r.assert_called("two", required=False)  # optional, fail
        with pytest.raises(AssertionError):
            r.assert_not_called("tool")  # required, fail: the tool was called
    gate = p.gate()
    assert not gate.passed
    assert (gate.scenarios_exercised, gate.scenarios_required) == (2, 3)
    assert (gate.assertions_passed, gate.assertions_required) == (2, 3)
    assert "scenarios 2/3 required exercised, assertions 2/3 required passed" in str(gate)


# ---- argument checks ----------------------------------------------------------------


def test_model_call_limit_accepts_zero_and_rejects_negatives_and_bools():
    with probe(enforce=False) as p:
        p.model(script.reply("hi"))
        r = p.run(lambda q: "no model call", "q")
    r.assert_model_calls_at_most(0)  # zero is a valid limit
    for bad in (-1, True, 1.5):
        with pytest.raises(ProbeError):
            r.assert_model_calls_at_most(bad)


# ---- redaction ----------------------------------------------------------------------


def test_a_harmless_pair_does_not_stop_the_scan():
    out = Redactor().text("user=bob mode=fast password=hunter2 api_key=sk-live-1234567890")
    assert "user=bob mode=fast" in out
    assert "hunter2" not in out and "sk-live-1234567890" not in out


@pytest.mark.parametrize(
    "header", ["Authorization: Basic dXNlcjpwYXNz", "Proxy-Authorization: Digest a=b, c=d"]
)
def test_authorization_headers_hide_everything_after_the_scheme(header):
    out = Redactor().text(header)
    assert out.split(":", 1)[1].strip().startswith("[REDACTED:")
    assert "dXNlcjpwYXNz" not in out and "c=d" not in out


def test_a_scheme_word_under_a_harmless_key_is_left_alone():
    assert Redactor().text("note: Basic plan selected") == "note: Basic plan selected"
