"""Scripted tool-call arguments computed from earlier tool results (#205).

A value the app creates during the run (an approval ID) can be passed to a later scripted
call. Anything that can't be computed rejects the request and fails the gate: nothing is
ever sent with guessed arguments.
"""

from __future__ import annotations

import asyncio
import json
import threading
import time
import uuid
from typing import Any

import pytest

pytest.importorskip("langchain_core")

from langchain_core.messages import HumanMessage, ToolMessage  # noqa: E402

from agentprobe.testing import (  # noqa: E402
    ComputedArgumentsFailed,
    ProbeError,
    probe,
    script,
)
from tests.test_scripted_model import USER, gate_failures, post  # noqa: E402

PLACED: list[str] = []


def propose(item: str) -> str:
    """Propose an order; the app creates the approval ID."""
    return json.dumps({"approval_id": f"appr-{uuid.uuid4().hex[:8]}", "item": item})


def place(approval_id: str) -> str:
    """Place an approved order."""
    PLACED.append(approval_id)
    return f"placed {approval_id}"


TOOLS = {"propose": propose, "place": place}


def agent(llm: Any, question: str, *, catch: bool = False) -> str:
    bound = llm.bind_tools(list(TOOLS.values()))
    messages: list[Any] = [HumanMessage(question)]
    for _ in range(6):
        try:
            ai = bound.invoke(messages)
        except ComputedArgumentsFailed:
            if catch:
                return "sorry"
            raise
        messages.append(ai)
        if not ai.tool_calls:
            return str(ai.content)
        for c in ai.tool_calls:
            result = TOOLS[c["name"]](**c["args"])
            messages.append(ToolMessage(result, tool_call_id=c["id"]))
    return "stopped"


def _approval(seen: script.Seen) -> dict[str, Any]:
    return {"approval_id": seen.tool_json("propose")["approval_id"]}


def test_a_computed_argument_carries_the_value_the_app_created():
    PLACED.clear()
    with probe() as p:
        m = p.model(
            script.tool_call("propose", {"item": "lamp"}),
            script.tool_call("place", _approval),
            script.reply("Ordered."),
        )
        assert agent(m.langchain(), "Order a lamp") == "Ordered."

    (placed,) = PLACED
    assert placed.startswith("appr-")
    record = m.calls[1]
    assert record.step_description == "tool call place(<computed>)"
    # The record keeps the arguments actually sent.
    assert record.returned_tool_calls[0]["args"] == {"approval_id": placed}


def test_the_http_front_end_computes_from_a_tool_message_without_a_name():
    # OpenAI tool messages carry only the tool-call ID; the name comes from the call
    # this model returned under that ID.
    with probe() as p:
        m = p.model(
            script.tool_call("propose", {"item": "lamp"}),
            script.tool_call("place", _approval),
        )
        with m.serve() as s:
            _, first = post(s.base_url, USER)
            call = first["choices"][0]["message"]["tool_calls"][0]
            follow = {
                "model": "m",
                "messages": [
                    *USER["messages"],
                    first["choices"][0]["message"],
                    {
                        "role": "tool",
                        "tool_call_id": call["id"],
                        "content": json.dumps({"approval_id": "appr-1234"}),
                    },
                ],
            }
            status, second = post(s.base_url, follow)
    assert status == 200
    sent = second["choices"][0]["message"]["tool_calls"][0]
    assert sent["function"]["name"] == "place"
    assert json.loads(sent["function"]["arguments"]) == {"approval_id": "appr-1234"}


def test_a_repeated_computed_step_reads_the_latest_result_each_time():
    PLACED.clear()
    with probe() as p:
        m = p.model(
            script.tool_call("propose", {"item": "lamp"}),
            script.tool_call("place", _approval),
            script.tool_call("propose", {"item": "desk"}),
            script.tool_call("place", _approval),
            script.reply("Both ordered."),
        )
        agent(m.langchain(), "Order a lamp and a desk")
    assert len(PLACED) == 2 and PLACED[0] != PLACED[1]


@pytest.mark.parametrize(
    ("compute", "reason"),
    [
        (lambda seen: {"approval_id": seen.tool_json("quote")["id"]}, "hasn't received a result"),
        (lambda seen: ["not", "a", "dict"], "must be computed as a dict, got list"),
        (lambda seen: {"when": object()}, "aren't JSON-serializable"),
        (lambda seen: {"value": float("nan")}, "aren't JSON-serializable"),
        (lambda seen: {"value": float("inf")}, "aren't JSON-serializable"),
        (lambda seen: {"nested": {"values": [1.0, float("-inf")]}}, "aren't JSON-serializable"),
        (lambda seen: seen.tool_json("place"), "isn't JSON"),
    ],
    ids=[
        "missing-result",
        "not-a-dict",
        "not-json-serializable",
        "nan",
        "infinity",
        "nested-infinity",
        "result-not-json",
    ],
)
def test_arguments_that_cant_be_computed_reject_the_request_and_fail_the_gate(compute, reason):
    PLACED.clear()
    with probe(enforce=False) as p:
        m = p.model(
            script.tool_call("propose", {"item": "lamp"}),
            script.tool_call("place", {"approval_id": "fixed"}),
            script.tool_call("place", compute),
            script.reply("Done."),
        )
        # The agent catches the rejection and answers anyway: the gate still fails.
        assert agent(m.langchain(), "Order a lamp", catch=True) == "sorry"

    assert PLACED == ["fixed"], "nothing may be sent with guessed arguments"
    rejected = m.calls[-1]
    assert rejected.outcome == "args_failed"
    assert reason in (rejected.detail or "")
    assert rejected.returned_tool_calls == []
    failures = gate_failures(p)
    assert any(reason in f for f in failures), failures
    assert any("unused" in f for f in failures), failures


def test_seen_messages_are_a_copy():
    def mutate(seen: script.Seen) -> dict[str, Any]:
        seen.messages[0]["content"] = "changed"
        return {"approval_id": seen.tool_json("propose")["approval_id"]}

    with probe() as p:
        m = p.model(
            script.tool_call("propose", {"item": "lamp"}),
            script.tool_call("place", mutate),
            script.reply("Ordered."),
        )
        agent(m.langchain(), "Order a lamp")
    assert m.calls[1].messages[0]["content"] == "Order a lamp"


def test_a_computed_call_can_sit_beside_fixed_ones_in_one_response():
    PLACED.clear()
    with probe() as p:
        m = p.model(
            script.tool_call("propose", {"item": "lamp"}),
            script.tool_calls(
                script.tool_call("place", _approval),
                script.tool_call("place", {"approval_id": "fixed"}),
            ),
            script.reply("Ordered."),
        )
        agent(m.langchain(), "Order a lamp")
    assert PLACED[0].startswith("appr-") and PLACED[1] == "fixed"


def test_computed_args_and_raw_args_are_exclusive():
    with pytest.raises(ProbeError, match="args or raw_args, not both"):
        script.tool_call("place", _approval, raw_args="{}")


# ---- fail closed on everything, outside the model's lock --------------------------


def _deep(n: int) -> dict:
    out: dict = {}
    for _ in range(n):
        out = {"a": out}
    return out


class Stop(BaseException):
    """Not an Exception: the kind of error a broad except misses."""


@pytest.mark.parametrize(
    "compute",
    [
        lambda seen: _deep(100_000),  # RecursionError while serializing
        lambda seen: (_ for _ in ()).throw(Stop()),  # a BaseException
    ],
    ids=["recursion", "base-exception"],
)
def test_every_failure_is_recorded_and_fails_the_gate(compute):
    PLACED.clear()
    with probe(enforce=False) as p:
        m = p.model(
            script.tool_call("propose", {"item": "lamp"}),
            script.tool_call("place", compute),
            script.reply("Done."),
            allow_unused=True,  # even then: a failed attempt must fail the gate
        )

        def run(q):
            try:
                return agent(m.langchain(), q, catch=True)
            except Stop:
                return "stopped"

        p.run(run, "Order a lamp")
    assert PLACED == []
    assert m.calls[-1].outcome == "args_failed"
    assert m.calls[-1].returned_tool_calls == []
    assert gate_failures(p), "a failed computation must fail the gate"


def test_a_function_that_reads_its_own_model_doesnt_hang():
    with probe(enforce=False) as p:
        m = p.model(
            script.tool_call("propose", {"item": "lamp"}),
            script.tool_call("place", lambda seen: {"approval_id": f"after-{len(m.calls)}"}),
            script.reply("Ordered."),
        )
        result = p.run(lambda q: agent(m.langchain(), q), "Order a lamp", timeout=5)
    assert not result.still_running, "the run deadlocked"
    assert result.answer == "Ordered."
    assert m.calls[1].returned_tool_calls[0]["args"] == {"approval_id": "after-1"}


class _Held:
    """A computation that signals when it starts and runs until the test releases it,
    so a deadline test doesn't depend on how fast the machine reaches the step."""

    def __init__(self, outcome: str = "returns") -> None:
        self.outcome = outcome
        self.started = threading.Event()
        self.release = threading.Event()
        self.finished = threading.Event()

    def __call__(self, seen: script.Seen) -> dict[str, Any]:
        self.started.set()
        try:
            self.release.wait(10)
            if self.outcome == "raises":
                raise RuntimeError("the lookup failed after the caller gave up")
            return {"approval_id": "late"}
        finally:
            self.finished.set()


def _held_model(p, held: _Held):
    return p.model(
        script.tool_call("propose", {"item": "lamp"}),
        script.tool_call("place", held),
        script.reply("Ordered."),
        allow_unused=True,
    )


def _settle(m, held: _Held) -> None:
    """Release the computation and wait until its request is recorded."""
    held.release.set()
    assert held.finished.wait(10)
    deadline = time.monotonic() + 10
    while len(m.calls) < 2 and time.monotonic() < deadline:
        time.sleep(0.01)
    time.sleep(0.05)


def test_a_slow_function_doesnt_hold_up_the_deadline():
    held = _Held()
    with probe(enforce=False) as p:
        m = _held_model(p, held)
        result = p.run(lambda q: agent(m.langchain(), q), "Order a lamp", timeout=1.0)
        assert held.started.is_set(), "the step was never reached"
        assert not held.finished.is_set(), "the run waited for the computation"
        _settle(m, held)
    assert result.still_running


async def test_a_slow_function_doesnt_hold_up_an_async_deadline():
    held = _Held()

    async def run(q):
        return await asyncio.to_thread(agent, m.langchain(), q)

    with probe(enforce=False) as p:
        m = _held_model(p, held)
        result = await p.arun(run, "Order a lamp", timeout=1.0)
        assert held.started.is_set(), "the step was never reached"
        assert not held.finished.is_set(), "the run waited for the computation"
        await asyncio.to_thread(_settle, m, held)
    assert result.deadline_exceeded


def test_an_overlapping_request_while_computing_is_still_rejected():
    from agentprobe.testing import ScriptOverlap

    overlap: list[BaseException] = []

    def compute(seen):
        try:
            m.langchain().invoke([HumanMessage("meanwhile")])  # a second request
        except ScriptOverlap as exc:
            overlap.append(exc)
        return {"approval_id": "x"}

    with probe(enforce=False) as p:
        m = p.model(
            script.tool_call("propose", {"item": "lamp"}),
            script.tool_call("place", compute),
            script.reply("Ordered."),
        )
        p.run(lambda q: agent(m.langchain(), q), "Order a lamp")
    assert len(overlap) == 1
    outcomes = [r.outcome for r in m.calls]
    assert outcomes.count("overlap") == 1 and "served" in outcomes
    assert sorted(r.index for r in m.calls) == list(range(1, len(m.calls) + 1))


def test_a_failure_detail_is_redacted_before_it_is_shortened():
    secret = "ghp_" + "Q7wErTyUiOpAsDfGhJkL" * 2

    def propose_text(item: str) -> str:
        return "error contacting the upstream service, key " + secret

    with probe(enforce=False) as p:
        m = p.model(
            script.tool_call("propose", {"item": "lamp"}),
            script.tool_call("place", _approval),
            script.reply("Done."),
        )

        def run(q):
            bound = m.langchain().bind_tools(list(TOOLS.values()))
            messages = [HumanMessage(q)]
            ai = bound.invoke(messages)
            messages += [ai, ToolMessage(propose_text("lamp"), tool_call_id=ai.tool_calls[0]["id"])]
            try:
                bound.invoke(messages)
            except ComputedArgumentsFailed:
                return "sorry"
            return "?"

        result = p.run(run, "Order a lamp")
    shown = json.dumps(result.to_dict()) + result.summary() + str(result.gate())
    assert "Q7wErTyUiO" not in shown, "a fragment of the key survived"
    assert "isn't JSON" in (m.calls[-1].detail or "")


def test_recorded_arguments_are_exactly_what_was_sent():
    with probe(enforce=False) as p:
        m = p.model(
            script.tool_call("propose", {"item": "lamp"}),
            script.tool_call("place", lambda seen: {"approval_id": "a", 1: "one", "t": (1, 2)}),
            script.reply("Ordered."),
        )
        sent: list[dict] = []

        def run(q):
            bound = m.langchain().bind_tools(list(TOOLS.values()))
            messages = [HumanMessage(q)]
            for _ in range(3):
                ai = bound.invoke(messages)
                messages.append(ai)
                if not ai.tool_calls:
                    return ai.content
                for c in ai.tool_calls:
                    sent.append(c["args"])
                    messages.append(ToolMessage('{"approval_id": "a"}', tool_call_id=c["id"]))
            return "stopped"

        result = p.run(run, "Order a lamp")
    recorded = m.calls[1].returned_tool_calls[0]["args"]
    assert recorded == {"approval_id": "a", "1": "one", "t": [1, 2]} == sent[1]
    json.dumps(result.to_dict())  # non-string keys don't break the report


async def aagent(llm: Any, question: str) -> str:
    """The native async path: ``ainvoke`` on the event loop, no thread."""
    bound = llm.bind_tools(list(TOOLS.values()))
    messages: list[Any] = [HumanMessage(question)]
    for _ in range(6):
        ai = await bound.ainvoke(messages)
        messages.append(ai)
        if not ai.tool_calls:
            return str(ai.content)
        for c in ai.tool_calls:
            messages.append(ToolMessage(TOOLS[c["name"]](**c["args"]), tool_call_id=c["id"]))
    return "stopped"


async def test_a_slow_function_doesnt_block_the_event_loop_on_ainvoke():
    PLACED.clear()
    held = _Held()
    with probe(enforce=False) as p:
        m = _held_model(p, held)
        result = await p.arun(lambda q: aagent(m.langchain(), q), "Order a lamp", timeout=1.0)
        assert held.started.is_set(), "the step was never reached"
        assert not held.finished.is_set(), "the event loop waited for the computation"
        await asyncio.to_thread(_settle, m, held)
    assert result.deadline_exceeded
    assert PLACED == []
    assert [r.outcome for r in m.calls] == ["served", "late"], "the abandoned request was served"


async def test_a_fast_function_on_ainvoke_is_served():
    PLACED.clear()
    with probe() as p:
        m = p.model(
            script.tool_call("propose", {"item": "lamp"}),
            script.tool_call("place", _approval),
            script.reply("Ordered."),
        )
        result = await p.arun(lambda q: aagent(m.langchain(), q), "Order a lamp")
    assert result.answer == "Ordered."
    assert len(PLACED) == 1 and PLACED[0].startswith("appr-")


def test_a_failure_traceback_doesnt_show_the_unredacted_error():
    import traceback

    secret = "ghp_" + "Z9xCvBnMaSdFgHjKlQwE" * 2

    def compute(seen):
        raise RuntimeError(f"lookup failed with token {secret}")

    with probe(enforce=False) as p:
        m = p.model(
            script.tool_call("propose", {"item": "lamp"}),
            script.tool_call("place", compute),
            allow_unused=True,
        )
        caught: list[BaseException] = []

        def run(q):
            try:
                return agent(m.langchain(), q)
            except ComputedArgumentsFailed as exc:
                caught.append(exc)
                return "sorry"

        p.run(run, "Order a lamp")
    assert caught
    rendered = "".join(traceback.format_exception(caught[0]))
    assert "Z9xCvBnMaS" not in rendered, rendered
    assert "couldn't be computed" in rendered


@pytest.mark.parametrize("outcome", ["raises", "returns"])
async def test_the_gate_doesnt_change_when_an_abandoned_computation_finishes(outcome):
    held = _Held(outcome)

    async def run(q):
        return await aagent(m.langchain(), q)

    with probe(enforce=False) as p:
        m = _held_model(p, held)
        task = asyncio.ensure_future(p.arun(run, "Order a lamp", timeout=2.0))
        assert await asyncio.to_thread(held.started.wait, 10), "the step was never reached"
        result = await task  # the deadline fires while the computation is held
        before = (result.gate().passed, result.gate().failures, p.gate().passed)
        await asyncio.to_thread(_settle, m, held)
        after = (result.gate().passed, result.gate().failures, p.gate().passed)
    assert result.deadline_exceeded
    assert after == before, f"the gate changed after the timeout: {before} -> {after}"
    assert [r.outcome for r in m.calls] == ["served", "late"]


@pytest.mark.parametrize("outcome", ["raises", "returns"])
def test_the_gate_doesnt_change_when_a_sync_computation_finishes_after_the_deadline(outcome):
    held = _Held(outcome)
    with probe(enforce=False) as p:
        m = _held_model(p, held)
        result = p.run(lambda q: agent(m.langchain(), q, catch=True), "Order a lamp", timeout=2.0)
        assert held.started.is_set(), "the step was never reached"
        before = (result.gate().passed, result.gate().failures, p.gate().passed)
        _settle(m, held)
        after = (result.gate().passed, result.gate().failures, p.gate().passed)
    assert result.still_running
    assert after == before, f"the gate changed after the timeout: {before} -> {after}"
    assert [r.outcome for r in m.calls] == ["served", "late"]


def _settle_calls(m: Any, held: _Held, expected_calls: int) -> None:
    """Release a held computation and wait until its late record is recorded."""
    held.release.set()
    assert held.finished.wait(10)
    deadline = time.monotonic() + 10
    while len(m.calls) < expected_calls and time.monotonic() < deadline:
        time.sleep(0.01)


def _invoke_ignoring_late(llm: Any, text: str) -> None:
    """Invoke a scripted model in a worker thread, ignoring late-after-close rejection."""
    from agentprobe.testing import ModelCallAfterProbe

    try:
        llm.invoke([HumanMessage(text)])
    except ModelCallAfterProbe:
        pass


def test_interrupted_run_with_matching_computing_step_is_unassessed():
    held = _Held()
    with probe(enforce=False) as p:
        a = p.model(script.tool_call("place", held), allow_unused=True)
        b = p.model(
            script.tool_call("place", {"approval_id": "b1"}, id="b_call"),
            script.reply("Ordered."),
            allow_unused=True,
        )
        llm_a, llm_b = a.langchain(), b.langchain()

        def run(q: str) -> str:
            worker = threading.Thread(
                target=_invoke_ignoring_late, args=(llm_a, "from-a"), daemon=True
            )
            worker.start()
            assert held.started.wait(10), "computed step was never reached"
            ai_b = llm_b.invoke([HumanMessage("from-b")])
            llm_b.invoke([ai_b, ToolMessage("placed b1", tool_call_id="b_call")])
            worker.join()
            return "done"

        result = p.run(run, "Order", timeout=0.4)
        assert held.started.is_set()
        _settle_calls(a, held, 1)

    assert result.still_running
    result.assert_model_received("from-b", before_call="place", occurrence=1, required=False)
    result.assert_model_received("from-b", before_call="place", required=False)
    result.assert_tool_result_delivered(
        "place", args={"approval_id": "b1"}, occurrence=1, contains="placed b1", required=False
    )
    result.assert_tool_result_delivered(
        "place", args={"approval_id": "b1"}, contains="placed b1", required=False
    )
    assert [r.status for r in result.assertions] == ["unassessed"] * 4
    # Scoping to model b or selecting by non-colliding call_id still passes.
    result.assert_model_received("from-b", model=b, before_call="place", occurrence=1)
    result.assert_tool_result_delivered(call_id="b_call", contains="placed b1")


def test_interrupted_run_with_unrelated_computing_step_still_selects_call():
    held = _Held()
    with probe(enforce=False) as p:
        a = p.model(script.tool_call("other", held), allow_unused=True)
        b = p.model(
            script.tool_call("place", {"approval_id": "b1"}, id="b_call"),
            script.reply("Ordered."),
            allow_unused=True,
        )
        llm_a, llm_b = a.langchain(), b.langchain()

        def run(q: str) -> str:
            worker = threading.Thread(
                target=_invoke_ignoring_late, args=(llm_a, "from-a"), daemon=True
            )
            worker.start()
            assert held.started.wait(10), "computed step was never reached"
            ai_b = llm_b.invoke([HumanMessage("from-b")])
            llm_b.invoke([ai_b, ToolMessage("placed b1", tool_call_id="b_call")])
            worker.join()
            return "done"

        result = p.run(run, "Order", timeout=0.4)
        _settle_calls(a, held, 1)

    assert result.still_running
    result.assert_model_received("from-b", before_call="place", occurrence=1)
    result.assert_model_received("from-b", before_call="place")
    result.assert_tool_result_delivered(
        "place", args={"approval_id": "b1"}, occurrence=1, contains="placed b1"
    )


def test_interrupted_run_already_ambiguous_stays_fail_with_computing_step():
    held = _Held()
    with probe(enforce=False) as p:
        a = p.model(script.tool_call("place", held), allow_unused=True)
        b = p.model(
            script.tool_call("place", {"approval_id": "b1"}, id="b1"),
            script.tool_call("place", {"approval_id": "b2"}, id="b2"),
            allow_unused=True,
        )
        llm_a, llm_b = a.langchain(), b.langchain()

        def run(q: str) -> str:
            worker = threading.Thread(
                target=_invoke_ignoring_late, args=(llm_a, "from-a"), daemon=True
            )
            worker.start()
            assert held.started.wait(10), "computed step was never reached"
            llm_b.invoke([HumanMessage("first-b")])
            llm_b.invoke([HumanMessage("second-b")])
            worker.join()
            return "done"

        result = p.run(run, "Order", timeout=0.4)
        _settle_calls(a, held, 1)

    assert result.still_running
    result.assert_model_received("first-b", before_call="place", required=False)
    result.assert_model_received("first-b", before_call="place", occurrence=1, required=False)
    assert [r.status for r in result.assertions] == ["fail", "unassessed"]


async def test_async_abandoned_computing_step_finishing_during_cancel_grace_is_unassessed():
    held = _Held()
    with probe(enforce=False) as p:
        a = p.model(script.tool_call("place", held), allow_unused=True)
        b = p.model(
            script.tool_call("place", {"approval_id": "b1"}, id="b_call"),
            allow_unused=True,
        )
        llm_a, llm_b = a.langchain(), b.langchain()

        async def run(q: str) -> str:
            task_a = asyncio.ensure_future(llm_a.ainvoke([HumanMessage("from-a")]))
            assert await asyncio.to_thread(held.started.wait, 10)
            await llm_b.ainvoke([HumanMessage("from-b")])
            try:
                await task_a
            except asyncio.CancelledError:
                # Unblock the abandoned computation before arun() builds the result.
                await asyncio.to_thread(_settle_calls, a, held, 1)
                raise
            return "done"

        result = await p.arun(run, "Order", timeout=0.3, cancel_grace=2.0)

    assert result.deadline_exceeded
    assert result.cancelled
    # The selection has a call to pick, and the computation ended before the result.
    assert [(r.model, r.outcome) for r in result.model_calls] == [(1, "late"), (2, "served")]
    result.assert_model_received("from-b", before_call="place", occurrence=1, required=False)
    assert result.assertions[-1].status == "unassessed"


@pytest.mark.parametrize("settles", ["between the runs", "in the second run", "after both"])
async def test_a_computation_abandoned_in_one_run_says_nothing_about_the_next(settles):
    """The app gave up on that request in the first run, so its call can't be the second's."""
    held = _Held()
    with probe(enforce=False) as p:
        a = p.model(script.tool_call("place", held), allow_unused=True)
        b = p.model(
            script.tool_call("place", {"approval_id": "b1"}, id="b_call"), allow_unused=True
        )
        llm_a, llm_b = a.langchain(), b.langchain()

        async def gives_up(q: str) -> str:
            task = asyncio.ensure_future(llm_a.ainvoke([HumanMessage("from-a")]))
            assert await asyncio.to_thread(held.started.wait, 10)
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            return "sorry"

        async def times_out(q: str) -> str:
            await llm_b.ainvoke([HumanMessage("from-b")])
            if settles == "in the second run":
                await asyncio.to_thread(_settle_calls, a, held, 1)
            await asyncio.sleep(30)
            return "done"

        first = await p.arun(gives_up, "Order")
        if settles == "between the runs":
            await asyncio.to_thread(_settle_calls, a, held, 1)
        second = await p.arun(times_out, "Order", timeout=0.5, cancel_grace=2.0)
        await asyncio.to_thread(_settle_calls, a, held, 1)

    assert first.answer == "sorry" and second.cancelled
    assert (2, "served") in [(r.model, r.outcome) for r in second.model_calls]
    second.assert_model_received("from-b", before_call="place")
    second.assert_model_received("from-b", before_call="place", occurrence=1)


def test_a_computation_that_can_still_be_served_counts_for_the_next_run():
    """Its caller still waits, so its call would be one of the second run's."""
    held = _Held()
    with probe(enforce=False) as p:
        a = p.model(script.tool_call("place", held), allow_unused=True)
        b = p.model(
            script.tool_call("place", {"approval_id": "b1"}, id="b_call"), allow_unused=True
        )
        llm_a, llm_b = a.langchain(), b.langchain()

        def leaves_it_running(q: str) -> str:
            threading.Thread(
                target=_invoke_ignoring_late, args=(llm_a, "from-a"), daemon=True
            ).start()
            assert held.started.wait(10)
            return "done"

        def times_out(q: str) -> str:
            llm_b.invoke([HumanMessage("from-b")])
            held.finished.wait(30)
            return "done"

        p.run(leaves_it_running, "Order")
        second = p.run(times_out, "Order", timeout=0.5)
        _settle_calls(a, held, 1)

    assert second.still_running
    assert [(r.model, r.outcome) for r in second.model_calls] == [(2, "served")]
    second.assert_model_received("from-b", before_call="place", required=False)
    second.assert_model_received("from-b", before_call="place", occurrence=1, required=False)
    assert [r.status for r in second.assertions] == ["unassessed"] * 2


def test_a_computation_that_started_later_cannot_be_the_first_occurrence():
    held = _Held()
    with probe(enforce=False) as p:
        a = p.model(script.tool_call("place", held), allow_unused=True)
        b = p.model(
            script.tool_call("place", {"approval_id": "b1"}, id="b_call"), allow_unused=True
        )
        llm_a, llm_b = a.langchain(), b.langchain()

        def run(q: str) -> str:
            llm_b.invoke([HumanMessage("from-b")])
            _invoke_ignoring_late(llm_a, "from-a")
            return "done"

        result = p.run(run, "Order", timeout=0.5)
        _settle_calls(a, held, 1)

    assert result.still_running and held.started.is_set()
    assert [(r.model, r.outcome) for r in result.model_calls] == [(2, "served")]
    result.assert_model_received("from-b", before_call="place", occurrence=1)
    # Without an occurrence the unfinished call would make the selection ambiguous.
    result.assert_model_received("from-b", before_call="place", required=False)
    assert [r.status for r in result.assertions] == ["pass", "unassessed"]


async def test_a_computation_served_while_the_result_is_built_is_not_also_unfinished(monkeypatch):
    """Its arguments are in the result then, so they settle which call was meant."""
    held = _Held()
    with probe(enforce=False) as p:
        a = p.model(script.tool_call("place", held), allow_unused=True)
        b = p.model(
            script.tool_call("place", {"approval_id": "b1"}, id="b_call"), allow_unused=True
        )
        llm_a, llm_b = a.langchain(), b.langchain()
        finish_run = p._request_order.finish_run

        def served_just_before() -> Any:
            _settle_calls(a, held, 1)
            return finish_run()

        async def run(q: str) -> str:
            threading.Thread(
                target=_invoke_ignoring_late, args=(llm_a, "from-a"), daemon=True
            ).start()
            assert await asyncio.to_thread(held.started.wait, 10)
            await llm_b.ainvoke([HumanMessage("from-b")])
            raise asyncio.CancelledError

        monkeypatch.setattr(p._request_order, "finish_run", served_just_before)
        result = await p.arun(run, "Order")

    assert result.cancelled
    assert [(r.model, r.outcome) for r in result.model_calls] == [(1, "served"), (2, "served")]
    result.assert_model_received("from-b", before_call="place", args={"approval_id": "b1"})
