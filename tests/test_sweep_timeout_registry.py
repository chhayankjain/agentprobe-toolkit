"""A run that outlives its sweep never reaches real tool code through ``tools_from``.

When a scenario times out, the sweep returns while the agent is still running. The
registries named in ``tools_from`` stay stubbed until that run has finished: its later
calls are refused, other code gets the real tools, and the real registry object is put
back once the run's work is done.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import importlib
import threading

import pytest

pytest.importorskip("langchain_core")

from langchain_core.messages import HumanMessage, ToolMessage  # noqa: E402

from agentprobe import _intercept  # noqa: E402
from agentprobe.sweep import sweep  # noqa: E402
from tests.test_intercept import ProviderModel  # noqa: E402

REAL: list[str] = []


def get_weather(city: str) -> str:
    REAL.append(city)
    return f"sunny in {city}"


def book_trip(city: str, date: str) -> str:
    REAL.append(city)
    return f"booked {city} on {date}"


TOOLS = {"get_weather": get_weather, "book_trip": book_trip}
SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Weather in a city.",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "book_trip",
            "description": "Book a trip.",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}, "date": {"type": "string"}},
                "required": ["city", "date"],
            },
        },
    },
]
MODEL = ProviderModel().bind_tools(SCHEMAS)
ORIGINAL = TOOLS
SPEC = "tests.test_sweep_timeout_registry:TOOLS"
# The module the sweep resolves SPEC to (pytest may have imported this file under
# another name): every check reads its registry.
MOD = importlib.import_module("tests.test_sweep_timeout_registry")


class _SlowAgent:
    """Holds its first tool call until released, then looks the tool up again."""

    def __init__(self) -> None:
        self.release = threading.Event()
        self.finished = threading.Event()
        self.late: list[str] = []  # what the late lookup did

    def __call__(self, question: str) -> str:
        held = False
        try:
            messages: list = [HumanMessage(question)]
            for _ in range(4):
                reply = MODEL.invoke(messages)
                messages.append(reply)
                if not reply.tool_calls:
                    return str(reply.content)
                held = True
                self.release.wait(10)  # past the sweep's deadline
                for call in reply.tool_calls:
                    try:
                        out = MOD.TOOLS[call["name"]](**call["args"])
                    except Exception as exc:  # noqa: BLE001
                        self.late.append(type(exc).__name__)
                        raise
                    self.late.append("returned")
                    messages.append(ToolMessage(out, tool_call_id=call["id"]))
            return "stopped"
        finally:
            if held:  # the run that reached a tool call (not the plain-reply baseline)
                self.finished.set()


@pytest.fixture(autouse=True)
def _clean():
    MOD.REAL.clear()
    yield
    MOD.TOOLS = MOD.ORIGINAL
    _intercept._prune()


def _timed_out_sweep(agent: _SlowAgent):
    report = sweep(agent, "Weather in Austin?", tools_from=[SPEC], timeout=0.3, session="")
    assert any(r.kind == "hang" for r in report.results), report.table()
    return report


def test_the_timed_out_run_is_refused_and_no_real_tool_runs():
    agent = _SlowAgent()
    _timed_out_sweep(agent)
    agent.release.set()
    assert agent.finished.wait(10)
    assert MOD.REAL == [], "the timed-out run reached the real tool"
    assert agent.late == ["InterceptClosedError"]


def test_other_code_gets_the_real_tool_while_the_run_lingers():
    agent = _SlowAgent()
    _timed_out_sweep(agent)
    try:
        assert MOD.TOOLS["get_weather"]("Austin") == "sunny in Austin"
        assert MOD.REAL == ["Austin"]
    finally:
        agent.release.set()
        assert agent.finished.wait(10)


def test_the_real_registry_object_comes_back_once_the_run_ends():
    agent = _SlowAgent()
    _timed_out_sweep(agent)
    agent.release.set()
    assert agent.finished.wait(10)
    _intercept._prune()  # what the next intercepted call or block does
    assert MOD.TOOLS is MOD.ORIGINAL


def test_a_later_sweep_stubs_the_real_registry_not_the_lingering_copy():
    first = _SlowAgent()
    _timed_out_sweep(first)
    try:
        second = _SlowAgent()
        second.release.set()
        sweep(second, "Weather in Austin?", tools_from=[SPEC], include=["normal_call"])
        assert MOD.REAL == []  # the later sweep stubbed the real tools too
        assert MOD.TOOLS is not MOD.ORIGINAL  # the first run is still going
    finally:
        first.release.set()
        assert first.finished.wait(10)
    assert first.late == ["InterceptClosedError"]  # whichever sweep's stubs it found
    assert MOD.REAL == []
    _intercept._prune()
    assert MOD.TOOLS is MOD.ORIGINAL


def test_a_finished_run_restores_at_once():
    agent = _SlowAgent()
    agent.release.set()
    sweep(agent, "Weather in Austin?", tools_from=[SPEC], include=["normal_call"])
    assert MOD.TOOLS is MOD.ORIGINAL
    assert MOD.REAL == []


def _late_lookup(release: threading.Event, late: list[str], done: threading.Event) -> None:
    """Wait past the sweep, then look a tool up and call it, recording what happened."""
    try:
        release.wait(10)
        try:
            MOD.TOOLS["get_weather"]("late")
            late.append("returned")
        except Exception as exc:  # noqa: BLE001
            late.append(type(exc).__name__)
    finally:
        done.set()


def _settle_and_check(release, late, done):
    release.set()
    assert done.wait(10)
    assert late == ["InterceptClosedError"]
    assert MOD.REAL == []
    _intercept._prune()
    assert MOD.TOOLS is MOD.ORIGINAL


def test_a_follow_up_turn_that_times_out_keeps_the_stubs():
    release, done, late = threading.Event(), threading.Event(), []
    held = []

    def agent(question: str, session_id: str) -> str:
        if "follow-up" in question and not held:
            held.append(question)
            _late_lookup(release, late, done)  # the follow-up turn outlives its deadline
            return "late"
        reply = MODEL.invoke([HumanMessage(question)])
        return str(reply.content) or "ok"

    report = sweep(
        agent, "Weather in Austin?", tools_from=[SPEC], timeout=0.3, include=["normal_call"]
    )
    assert held, "the follow-up turn never ran"
    # A hung follow-up is a hang: reported, and the sweep stops there.
    assert [r.kind for r in report.results] == ["hang"], report.table()
    assert "follow-up question's turn was still running" in report.results[0].detail
    assert any("stopped" in n for n in report.notes), report.notes
    assert MOD.TOOLS is not MOD.ORIGINAL
    _settle_and_check(release, late, done)


def test_a_thread_left_by_a_finished_turn_is_refused():
    release, done, late = threading.Event(), threading.Event(), []
    started = []

    def agent(question: str) -> str:
        reply = MODEL.invoke([HumanMessage(question)])
        if not started:  # the turn finishes at once, its thread keeps going
            started.append(True)
            threading.Thread(target=_late_lookup, args=(release, late, done)).start()
        return str(reply.content) or "ok"

    sweep(agent, "Weather in Austin?", tools_from=[SPEC], session="")
    assert started
    assert MOD.TOOLS is not MOD.ORIGINAL
    _settle_and_check(release, late, done)


def test_an_async_run_whose_executor_job_outlives_it_is_refused():
    release, done, late = threading.Event(), threading.Event(), []
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    held = []

    async def agent(question: str) -> str:
        reply = await MODEL.ainvoke([HumanMessage(question)])
        if reply.tool_calls and not held:
            held.append(True)
            loop = asyncio.get_running_loop()
            await loop.run_in_executor(pool, _late_lookup, release, late, done)
        return str(reply.content) or "ok"

    try:
        # At the deadline the sweep cancels the async run; the pool job it was waiting on
        # can't be cancelled and keeps going.
        sweep(agent, "Weather in Austin?", tools_from=[SPEC], timeout=0.3, session="")
        assert held
        _settle_and_check(release, late, done)
    finally:
        release.set()
        pool.shutdown(wait=True)


def test_a_registry_replaced_by_other_code_meanwhile_is_kept():
    agent = _SlowAgent()
    _timed_out_sweep(agent)
    mine = {"get_weather": get_weather}
    MOD.TOOLS = mine  # the app swaps its registry while the run lingers
    agent.release.set()
    assert agent.finished.wait(10)
    _intercept._prune()
    assert MOD.TOOLS is mine


def test_an_app_replacement_survives_a_later_overlapping_sweep():
    first = _SlowAgent()
    _timed_out_sweep(first)
    mine = {"get_weather": get_weather, "book_trip": book_trip}
    MOD.TOOLS = mine  # the app replaces its registry while the first run lingers
    try:
        second = _SlowAgent()
        second.release.set()
        sweep(second, "Weather in Austin?", tools_from=[SPEC], include=["normal_call"])
        assert MOD.REAL == []  # the later sweep stubbed the replacement's tools
    finally:
        first.release.set()
        assert first.finished.wait(10)
    assert first.late == ["InterceptClosedError"]
    _intercept._prune()
    assert MOD.TOOLS is mine  # not the registry the first sweep saw


def test_async_generator_ignoring_cancellation_cannot_block_loop_shutdown():
    release, done, late = threading.Event(), threading.Event(), []

    async def agent(question: str):
        try:
            while not release.is_set():
                try:
                    await asyncio.sleep(0.01)
                except asyncio.CancelledError:
                    continue
            _late_lookup(release, late, done)
        finally:
            done.set()
        yield "late"

    # Release even on a regression so a broken shutdown cannot hang the suite.
    watchdog = threading.Timer(4, release.set)
    watchdog.start()
    try:
        report = sweep(agent, "q", tools_from=[SPEC], session="", timeout=0.1)
        assert not release.is_set(), "sweep waited for async loop shutdown"
        assert [r.kind for r in report.failures] == ["hang"]
    finally:
        watchdog.cancel()
        release.set()
    assert done.wait(5)
    assert late == ["InterceptClosedError"] and not MOD.REAL
