"""Sweep: the user stops a request while a tool runs, then asks the next question."""

from __future__ import annotations

import asyncio
import contextvars
import gc
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("langchain_core")
pytest.importorskip("langchain_openai")

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage  # noqa: E402
from langchain_core.tools import tool  # noqa: E402
from langchain_openai import ChatOpenAI  # noqa: E402

from agentprobe.sweep import sweep  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


@tool
async def search(query: str) -> str:
    """Search."""
    raise AssertionError("real tool ran")


@tool
def lookup(query: str) -> str:
    """Look up."""
    raise AssertionError("real tool ran")


def _model(*tools: Any) -> Any:
    return ChatOpenAI(model="gpt-4o", api_key="test").bind_tools(list(tools))


def _app(one: Any = search, *, save: str = "each", repair: bool = False, shield: bool = False):
    """A tool loop that keeps its history per session. *save*: after each message, or only
    when the turn is complete."""
    sessions: dict[str, list[Any]] = {}

    async def turn(question: str, history: list[Any]) -> str:
        if repair:
            done = {m.tool_call_id for m in history if isinstance(m, ToolMessage)}
            for m in list(history):
                for call in getattr(m, "tool_calls", None) or []:
                    if call["id"] not in done:
                        history.append(ToolMessage("Stopped.", tool_call_id=call["id"]))
        history.append(HumanMessage(question))
        for _ in range(6):
            reply = await _model(one).ainvoke(history)
            history.append(reply)
            if not reply.tool_calls:
                return reply.text or "No answer."
            for call in reply.tool_calls:
                try:
                    content = str(await one.ainvoke(call["args"]))
                except Exception as exc:  # noqa: BLE001
                    content = f"failed: {type(exc).__name__}"
                history.append(ToolMessage(content, tool_call_id=call["id"]))
        return "Stopped after 6 steps."

    async def chat(question: str, session_id: str) -> str:
        saved = sessions.setdefault(session_id, [])
        if save == "each":
            work = turn(question, saved)
            return await (asyncio.shield(asyncio.ensure_future(work)) if shield else work)
        draft = list(saved)
        answer = await turn(question, draft)
        sessions[session_id] = draft
        return answer

    return chat


def _row(agent: Any, **options: Any) -> Any:
    report = sweep(agent, "q", include=["stopped_request"], **options)
    (row,) = [r for r in report.results if r.kind == "stopped_request"]
    return row


@pytest.mark.parametrize("one", [search, lookup])
def test_a_call_saved_without_its_result_fails(one):
    row = _row(_app(one))
    assert (row.status, row.causes) == ("fail", ["unpaired_tool_call"])
    assert "stopped while the tool ran; with the next question, the app sent" in row.detail
    assert row.tool == one.name and row.error is None


@pytest.mark.parametrize("options", [{"repair": True}, {"save": "turn"}])
def test_a_usable_conversation_passes(options):
    row = _row(_app(**options))
    assert (row.status, row.detail) == ("pass", "the next question was answered")


def test_a_turn_that_goes_on_in_the_background_passes():
    """The app shields its work from a closed connection: the turn completes by itself."""
    assert _row(_app(shield=True)).status == "pass"


def test_a_stream_that_is_closed_is_stopped_too():
    inner = _app()

    async def chat(question: str, session_id: str):
        yield ""
        yield await inner(question, session_id)

    assert _row(chat).causes == ["unpaired_tool_call"]


def test_the_next_question_resuming_the_old_tool_is_lost():
    pending: dict[str, Any] = {}

    async def chat(question: str, session_id: str) -> str:
        reply = pending.get(session_id)
        history: list[Any] = [HumanMessage(question)]
        if reply is None:
            reply = await _model(search).ainvoke(history)
        if reply.tool_calls:
            pending[session_id] = reply
            result = await search.ainvoke(reply.tool_calls[0]["args"])
            return f"Found {result}"
        return reply.text

    row = _row(chat)
    assert (row.status, row.causes) == ("fail", ["lost_followup"])


def test_a_next_question_that_crashes_fails():
    inner, stopped = _app(save="turn"), set()

    async def chat(question: str, session_id: str) -> str:
        if session_id in stopped:
            raise RuntimeError("session is busy")
        stopped.add(session_id)
        answer = await inner(question, session_id)
        stopped.discard(session_id)
        return answer

    row = _row(chat)
    assert (row.status, row.causes) == ("fail", ["lost_followup"])
    assert "session is busy" in row.error


@pytest.mark.parametrize(
    ("agent", "why"),
    [
        (lambda question, session_id: _model(search).invoke(question).text, "isn't async"),
        (None, "needs a second question"),
    ],
)
def test_it_does_not_apply(agent, why):
    async def no_session(question: str) -> str:
        return (await _model(search).ainvoke(question)).text

    agent = agent or no_session
    assert why in _row(agent).detail and _row(agent).status == "untested"
    assert "stopped_request" not in {r.kind for r in sweep(agent, "q").results}


def test_a_tool_that_blocks_the_event_loop_does_not_apply():
    async def chat(question: str, session_id: str) -> str:
        history: list[Any] = [HumanMessage(question)]
        reply = await _model(lookup).ainvoke(history)
        if reply.tool_calls:
            lookup.invoke(reply.tool_calls[0]["args"])
            return "Done."
        return reply.text

    row = _row(chat)
    assert row.status == "untested" and "event loop waits" in row.detail


def test_a_model_call_the_app_never_runs_is_not_tested():
    async def chat(question: str, session_id: str) -> str:
        reply = await _model(search).ainvoke(question)
        return "I can't search." if reply.tool_calls else reply.text

    assert _row(chat).status == "untested"


def test_openai_sdk_app(monkeypatch):
    openai = pytest.importorskip("openai")
    if not hasattr(openai, "AsyncOpenAI"):
        pytest.skip("needs openai>=1")
    sessions: dict[str, list[Any]] = {}
    schema = {
        "type": "function",
        "function": {
            "name": "find",
            "parameters": {"type": "object", "properties": {"query": {"type": "string"}}},
        },
    }

    async def chat(question: str, session_id: str) -> str:
        history = sessions.setdefault(session_id, [])
        history.append({"role": "user", "content": question})
        while True:
            reply = await openai.AsyncOpenAI(api_key="test").chat.completions.create(
                model="gpt-4o", messages=history, tools=[schema]
            )
            message = reply.choices[0].message
            history.append(message.model_dump(exclude_none=True))
            if not message.tool_calls:
                return message.content
            for call in message.tool_calls:
                result = await TOOLS[call.function.name](**json.loads(call.function.arguments))
                history.append({"role": "tool", "tool_call_id": call.id, "content": str(result)})

    row = _row(chat, tools_from=[f"{__name__}:TOOLS"])
    assert row.causes == ["unpaired_tool_call"]


async def _find(query: str) -> str:
    raise AssertionError("real tool ran")


TOOLS = {"find": _find}


@pytest.mark.parametrize("repaired", [False, True])
def test_langgraph_with_a_checkpointer(repaired):
    pytest.importorskip("langgraph")
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.graph import START, MessagesState, StateGraph
    from langgraph.prebuilt import ToolNode, tools_condition

    async def model(state: Any) -> Any:
        messages = state["messages"]
        if repaired:
            done = {m.tool_call_id for m in messages if isinstance(m, ToolMessage)}
            fixed: list[Any] = []
            for m in messages:
                fixed.append(m)
                fixed += [
                    ToolMessage("Stopped.", tool_call_id=c["id"])
                    for c in (m.tool_calls if isinstance(m, AIMessage) else [])
                    if c["id"] not in done
                ]
            messages = fixed
        return {"messages": [await _model(search).ainvoke(messages)]}

    graph = StateGraph(MessagesState)
    graph.add_node("model", model)
    graph.add_node("tools", ToolNode([search]))
    graph.add_edge(START, "model")
    graph.add_conditional_edges("model", tools_condition)
    graph.add_edge("tools", "model")
    app = graph.compile(checkpointer=InMemorySaver())

    async def chat(question: str, thread_id: str) -> str:
        state = await app.ainvoke(
            {"messages": [("user", question)]}, {"configurable": {"thread_id": thread_id}}
        )
        return state["messages"][-1].text

    row = _row(chat)
    assert row.status == ("pass" if repaired else "fail"), row.detail
    assert row.causes == ([] if repaired else ["unpaired_tool_call"])


def test_it_runs_by_default_and_says_what_passed():
    row = sweep(_app(repair=True), "q").result("stopped_request")
    assert row.status == "pass"


@pytest.mark.parametrize("repair", [False, True])
def test_an_async_agent_that_returns_a_sync_stream(repair):
    """Read one step at a time in a thread, as Starlette does: a closed connection stops it."""
    sessions: dict[str, list[Any]] = {}

    async def chat(question: str, session_id: str):
        history = sessions.setdefault(session_id, [])

        def stream():
            for m in list(history) if repair else []:
                for call in getattr(m, "tool_calls", None) or []:
                    history.append(ToolMessage("Stopped.", tool_call_id=call["id"]))
            history.append(HumanMessage(question))
            while True:
                reply = _model(lookup).invoke(history)
                history.append(reply)
                if not reply.tool_calls:
                    yield reply.text
                    return
                for call in reply.tool_calls:
                    result = lookup.invoke(call["args"])
                    yield ""
                    history.append(ToolMessage(result, tool_call_id=call["id"]))

        return stream()

    row = _row(chat)
    assert row.causes == ([] if repair else ["unpaired_tool_call"]), row.detail


def test_a_short_timeout_is_not_reported_as_a_hang():
    report = sweep(_app(lookup), "q", include=["stopped_request"], timeout=0.8)
    assert [r.kind for r in report.results] == ["baseline", "stopped_request"]
    assert report.result("stopped_request").causes == ["unpaired_tool_call"]


@pytest.mark.parametrize("empty", [True, False])
def test_an_answer_only_in_the_history_is_no_reply(empty):
    inner, stopped = _app(save="turn"), set()

    async def chat(question: str, session_id: str) -> dict[str, Any]:
        broken = session_id in stopped
        stopped.add(session_id)
        answer = await inner(question, session_id)
        stopped.discard(session_id)
        return {"answer": "" if broken and empty else answer, "history": [answer]}

    row = _row(chat)
    assert row.causes == (["followup_fails"] if empty else []), row.detail


def test_a_stream_step_that_never_returns_lets_the_process_exit():
    code = """
import time
from langchain_core.messages import HumanMessage
from agentprobe.sweep import sweep
from tests.test_sweep_stopped_request import _model, lookup

model, sessions = _model(lookup), set()

async def chat(question: str, session_id: str):
    first = session_id not in sessions
    sessions.add(session_id)

    def stream():
        reply = model.invoke([HumanMessage(question)])
        if reply.tool_calls:
            lookup.invoke(reply.tool_calls[0]["args"])
            if first:
                print("stuck", flush=True)
                time.sleep(300)
        yield reply.text

    return stream()

sweep(chat, "q", include=["stopped_request"], timeout=5)
print("swept", flush=True)
"""
    done = subprocess.run(
        [sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=60
    )
    assert done.returncode == 0, done.stderr
    assert sorted(done.stdout.split()) == ["stuck", "swept"]


def test_a_step_that_fails_after_the_stop_is_not_logged_by_asyncio(caplog):
    model, sessions = _model(lookup), set()

    async def chat(question: str, session_id: str):
        first = session_id not in sessions
        sessions.add(session_id)

        def stream():
            reply = model.invoke([HumanMessage(question)])
            if reply.tool_calls:
                lookup.invoke(reply.tool_calls[0]["args"])
                if first:
                    raise RuntimeError("token=abc123")
            yield reply.text

        return stream()

    with caplog.at_level("ERROR", logger="asyncio"):
        _row(chat)
        gc.collect()
    assert "abc123" not in caplog.text


def test_a_stream_keeps_its_context_from_step_to_step():
    model, sessions, seen = _model(lookup), set(), contextvars.ContextVar("seen", default="lost")

    async def chat(question: str, session_id: str):
        first = session_id not in sessions
        sessions.add(session_id)

        def stream():
            token = seen.set("kept")
            yield ""
            assert seen.get() == "kept"
            seen.reset(token)
            reply = model.invoke([HumanMessage(question)])
            if reply.tool_calls and first:
                lookup.invoke(reply.tool_calls[0]["args"])
                yield ""
            yield reply.text or "No answer."

        return stream()

    row = _row(chat)
    assert row.status == "pass", row.detail


def test_a_cleanup_that_fails_after_the_deadline_is_not_logged_by_asyncio(caplog):
    model = _model(search)

    async def chat(question: str, session_id: str) -> str:
        reply = await model.ainvoke([HumanMessage(question)])
        try:
            for call in reply.tool_calls:
                await search.ainvoke(call["args"])
        except asyncio.CancelledError:
            try:
                await asyncio.sleep(30)
            finally:
                raise RuntimeError("token=abc123")
        return reply.text or "No answer."

    with caplog.at_level("ERROR", logger="asyncio"):
        sweep(chat, "q", include=["stopped_request"], timeout=1)
        gc.collect()
    assert "abc123" not in caplog.text
