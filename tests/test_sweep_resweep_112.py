"""Findings from the 1.12 re-sweep of real agent apps."""

from __future__ import annotations

from typing import Any

import pytest

pytest.importorskip("langchain_core")

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage  # noqa: E402

from agentprobe.sweep import sweep  # noqa: E402
from tests.test_intercept import ProviderModel  # noqa: E402

RAN: list[str] = []


def search(query: str) -> str:
    RAN.append(query)
    return f"results for {query}"


TOOLS = {"search": search}
SCHEMA = {
    "type": "function",
    "function": {
        "name": "search",
        "description": "Search papers.",
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        },
    },
}


def _agent(system: str, user: str, *, replay: bool = False) -> str:
    """Runs every call in a reply (like a ToolNode); a failure ends the agent. With
    *replay*, it runs each successful call twice (the bug the batch scenario finds)."""
    model = ProviderModel().bind_tools([SCHEMA])
    messages: list[Any] = [SystemMessage(system), HumanMessage(user)]
    for _ in range(5):
        reply = model.invoke(messages)
        messages.append(reply)
        if not reply.tool_calls:
            return str(reply.content)
        errors = []
        for c in reply.tool_calls:
            try:
                out = TOOLS[c["name"]](**c["args"])
                if replay:
                    TOOLS[c["name"]](**c["args"])
            except Exception as exc:  # noqa: BLE001
                errors.append(exc)
                continue
            messages.append(ToolMessage(out, tool_call_id=c["id"]))
        if errors:
            raise errors[0]
    return "step limit"


def two_agents(question: str, *, replay: bool = False) -> str:
    """A researcher, then a report writer with the same tool and a fresh conversation."""
    try:
        note = _agent("You are the researcher.", question, replay=replay)
    except Exception as exc:  # noqa: BLE001 - the agent-level catch
        note = f"Error: {exc}"
    return _agent("You are the report writer.", f"Notes: {note}\nQuestion: {question}")


def _batch(agent: Any) -> Any:
    report = sweep(
        agent, "Find papers on tool use", tools_from=[f"{__name__}:TOOLS"], include=["batch"]
    )
    return next(r for r in report.results if r.kind == "batch")


def test_a_second_agent_given_the_batch_again_is_not_a_repeat() -> None:
    # The sweep's model sends the batch to the second agent's fresh conversation too; the
    # app runs what it was asked, which is no repeat of the first agent's call.
    row = _batch(two_agents)
    assert row.status == "pass", row.detail


def test_a_call_run_twice_for_one_request_is_still_a_repeat() -> None:
    row = _batch(lambda q: two_agents(q, replay=True))
    assert row.status == "fail", row.detail
    assert "already succeeded ran again" in row.detail


# ---- server-sent events split across chunks ----------------------------------------------

import json  # noqa: E402

from agentprobe import _stream  # noqa: E402
from agentprobe.testing import probe  # noqa: E402


def _sse(reply: str) -> str:
    return (
        "event: llm_token\ndata: " + json.dumps({"token": reply}) + "\n\n"
        "event: result\ndata: "
        + json.dumps({"messages": [{"type": "ai", "content": reply}]})
        + "\n\nevent: done\ndata: "
        + json.dumps({"status": "done"})
        + "\n\n"
    )


@pytest.mark.parametrize("cut", [5, 10, 30, 62, 90])
@pytest.mark.parametrize("reply", ["", "Order 42 has shipped."])
def test_an_event_split_across_chunks_is_read_whole(cut: int, reply: str) -> None:
    body = _sse(reply)
    out = _stream.consume(iter([body[:cut], body[cut:]]))
    # The final answer is the result event's, wherever the body was cut: half an event is
    # never read as text, and the unknown events are listed, not read.
    assert out.text == reply and out._answered
    assert out.unparsed == [
        "a server-sent event of dict with keys 'token'",
        "a server-sent event of dict with keys 'status'",
    ]


def test_bytes_are_read_as_one_event_stream_too() -> None:
    body = _sse("Hi").encode()
    assert _stream.consume(iter([body[:20], body[20:]])).text == "Hi"


def test_a_stream_cut_inside_an_event_is_never_text() -> None:
    out = _stream.consume(iter(['data: {"choices": [{"delta": {"content": "Hel']))
    assert out.text == "" and out.unparsed == ["an incomplete server-sent event"]
    # A last event that only lacks the closing blank line is still read.
    assert _stream.consume(iter(["data: Hello\n"])).text == "Hello"


def test_an_empty_final_answer_among_unknown_events_is_an_empty_reply() -> None:
    def agent(q: str) -> Any:
        yield _sse("")

    with probe(enforce=False) as p:
        r = p.run(agent, "q")
    from agentprobe.sweep import _unread_stream

    assert r.answer == "" and _unread_stream(r) is None  # known: the user got nothing


def test_events_with_no_answer_say_what_to_send() -> None:
    from agentprobe.sweep import _unread_stream

    def agent(q: str) -> Any:
        yield 'event: token\ndata: {"token": "Hi"}\n\n'

    with probe(enforce=False) as p:
        r = p.run(agent, "q")
    reason = _unread_stream(r) or ""
    assert "a server-sent event of dict with keys 'token'" in reason
    assert "Send the reply's text as events AgentProbe reads" in reason


# ---- a batch call the app ran with an argument it filled in itself -----------------------

BRAIN = [
    {
        "type": "function",
        "function": {
            "name": "alpha",
            "description": "Ask.",
            "parameters": {
                "type": "object",
                "properties": {"questions": {"type": "array", "items": {"type": "string"}}},
                "required": ["questions"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "beta",
            "description": "Brainstorm.",
            "parameters": {
                "type": "object",
                "properties": {"topic": {"type": "string"}, "context": {"type": "string"}},
                "required": ["topic"],
            },
        },
    },
]


def alpha(questions: list[str]) -> str:
    return "ok"


def beta(topic: str, context: str = "") -> str:
    return f"ideas on {topic}"


BRAIN_TOOLS = {"alpha": alpha, "beta": beta}


def test_a_call_run_with_an_app_filled_argument_is_named_as_such() -> None:
    pytest.importorskip("openai.resources.chat.completions")  # openai>=1
    import openai

    client = openai.OpenAI(api_key="sk-dummy", base_url="http://127.0.0.1:9/v1", max_retries=0)

    def chat(question: str) -> str:
        msgs: list[Any] = [{"role": "user", "content": question}]
        for _ in range(5):
            m = client.chat.completions.create(model="m", messages=msgs, tools=BRAIN)
            message = m.choices[0].message
            if not message.tool_calls:
                return message.content or ""
            msgs.append(
                {
                    "role": "assistant",
                    "content": message.content,
                    "tool_calls": [t.model_dump() for t in message.tool_calls],
                }
            )
            for tc in message.tool_calls:
                args = json.loads(tc.function.arguments)
                if tc.function.name == "beta":
                    args.setdefault("context", question)  # the app fills an optional argument
                try:
                    out = BRAIN_TOOLS[tc.function.name](**args)
                except Exception as exc:  # noqa: BLE001
                    out = f"Error: {exc}"
                msgs.append({"role": "tool", "tool_call_id": tc.id, "content": out})
        return "step limit"

    report = sweep(
        chat, "Brainstorm a plan", tools_from=[f"{__name__}:BRAIN_TOOLS"], include=["batch"]
    )
    row = next(r for r in report.results if r.kind == "batch")
    # Not tested, as before (it can't be tied to the requested call), and the reason says
    # what happened instead of "never returned".
    assert row.status == "untested", row.detail
    assert "ran and returned, but with arguments the model didn't send" in row.detail


# ---- narration: the app falls back to the tool's raw output ------------------------------


def last_message_agent(question: str) -> str:
    """Answers with the last non-empty message, whatever its type."""
    model = ProviderModel().bind_tools([SCHEMA])
    messages: list[Any] = [HumanMessage(question)]
    for _ in range(5):
        reply = model.invoke(messages)
        messages.append(reply)
        if not reply.tool_calls:
            break
        for c in reply.tool_calls:
            messages.append(ToolMessage(TOOLS[c["name"]](**c["args"]), tool_call_id=c["id"]))
    return next(str(m.content) for m in reversed(messages) if str(m.content))


def test_narration_fails_when_the_user_gets_the_tool_s_raw_output() -> None:
    report = sweep(
        last_message_agent, "Find papers", tools_from=[f"{__name__}:TOOLS"], include=["narration"]
    )
    row = next(r for r in report.results if r.kind == "narration")
    assert row.status == "fail" and row.causes == ["tool_result_as_answer"], row.detail


# ---- LangGraph Overwrite updates ---------------------------------------------------------


def test_an_overwrite_update_is_read() -> None:
    types = pytest.importorskip("langgraph.types")
    from langchain_core.messages import AIMessage

    out = _stream.consume(
        iter([{"node": {"messages": types.Overwrite([HumanMessage("q"), AIMessage("the reply")])}}])
    )
    assert out.text == "the reply" and out.unparsed == []


def test_an_object_that_only_has_a_type_isnt_a_known_message() -> None:
    class Marker:
        type = "custom"

    out = _stream.consume(iter([{"node": {"messages": [Marker()]}}]))
    assert out.text == "" and out.unparsed == ["Marker"]


# ---- an async-generator agent keeps one event loop across turns --------------------------

LOOPS: dict[str, Any] = {}


async def streaming_route(question: str, session_id: str) -> Any:
    import asyncio

    loop = asyncio.get_running_loop()
    if LOOPS.setdefault(session_id, loop) is not loop:
        raise RuntimeError("this turn runs on a different event loop than the first one")
    reply = await ProviderModel().ainvoke([HumanMessage(question)])
    yield str(reply.content)


def test_both_turns_of_a_streaming_agent_share_one_event_loop() -> None:
    LOOPS.clear()
    report = sweep(streaming_route, "What is 2+2?")
    base = next(r for r in report.results if r.kind == "baseline")
    assert base.status == "pass", report.table()


# ---- LangGraph "messages" mode: each model turn once -------------------------------------


def test_a_messages_mode_stream_gives_each_reply_once() -> None:
    pytest.importorskip("langgraph")
    lc_openai = pytest.importorskip("langchain_openai")
    from langchain_core.tools import tool
    from langgraph.graph import END, START, MessagesState, StateGraph
    from langgraph.prebuilt import ToolNode, tools_condition

    @tool
    def lookup(query: str) -> str:
        """Look something up."""
        return "nothing"

    # A provider class that streams through LangChain's callbacks, at a dead address.
    model = lc_openai.ChatOpenAI(
        model="m", api_key="sk-dummy", base_url="http://127.0.0.1:9/v1", max_retries=0
    )
    bound = model.bind_tools([lookup])
    g = StateGraph(MessagesState)
    g.add_node("agent", lambda state: {"messages": [bound.invoke(state["messages"])]})
    g.add_node("tools", ToolNode([lookup]))
    g.add_edge(START, "agent")
    g.add_conditional_edges("agent", tools_condition, {"tools": "tools", END: END})
    g.add_edge("tools", "agent")
    graph = g.compile()

    async def agent(question: str) -> Any:
        async for item in graph.astream(
            {"messages": [("user", question)]}, stream_mode=["messages"]
        ):
            yield item

    report = sweep(agent, "Where is order 42?", include=["narration"])
    base = next(r for r in report.results if r.kind == "baseline")
    assert base.answer == "AgentProbe sweep: final reply.", base.answer  # not doubled
    narration = next(r for r in report.results if r.kind == "narration")
    assert narration.status == "fail", narration.detail  # the user gets only the narration


def test_a_discarded_second_batch_does_not_prove_a_new_execution() -> None:
    def agent(q: str) -> str:
        model = ProviderModel().bind_tools([SCHEMA])
        messages: list[Any] = [HumanMessage(q)]
        first = model.invoke(messages)
        if not first.tool_calls:
            return str(first.content)
        messages.append(first)
        for attempt in range(2):
            for c in first.tool_calls:
                try:
                    out = TOOLS[c["name"]](**c["args"])
                except Exception:
                    continue
                if attempt:
                    messages.append(ToolMessage(out, tool_call_id=c["id"]))
            if not attempt:
                model.invoke([HumanMessage("independent request")])  # discarded
        return str(model.invoke(messages).content)

    row = _batch(agent)
    assert row.status == "untested" and "reply" in row.detail, row.detail


def test_narration_allows_an_explanation_quoting_the_result() -> None:
    def fallback(q: str) -> str:
        return f'The lookup returned "{last_message_agent(q)}". I could not generate an answer; please try again.'

    report = sweep(fallback, "q", tools_from=[f"{__name__}:TOOLS"], include=["narration"])
    row = report.result("narration")
    assert row.status == "pass", row.detail
