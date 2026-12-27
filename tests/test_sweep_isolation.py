"""Offline isolation in the sweep: it never scripts a call to a tool whose real code
could run. A call goes only where the request's binding is tied to a stub (a stubbed
LangChain tool, by identity or exact schema), or to the schema the request marks as its
structured output. Found in reviews of the 1.10.1 fixes."""

from __future__ import annotations

import pytest

pytest.importorskip("langgraph")

from langchain_core.language_models import BaseChatModel  # noqa: E402
from langchain_core.messages import HumanMessage, ToolMessage  # noqa: E402
from langchain_core.tools import tool  # noqa: E402
from langchain_core.utils.function_calling import convert_to_openai_tool  # noqa: E402
from pydantic import BaseModel  # noqa: E402

from agentprobe.sweep import sweep  # noqa: E402
from agentprobe.testing import ProbeError  # noqa: E402


class ProviderModel(BaseChatModel):
    """A provider integration the sweep intercepts; fails if really called."""

    @property
    def _llm_type(self) -> str:
        return "provider-stand-in"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        raise AssertionError("the real provider was called")

    def bind_tools(self, tools, **kwargs):
        return self.bind(tools=[convert_to_openai_tool(t) for t in tools], **kwargs)


@tool
def lookup(order_id: str) -> str:
    """Look up an order."""
    return "x"


class Answer(BaseModel):
    text: str


class ScopeResult(BaseModel):
    """The structured answer."""

    summary: str


def _tool_strategy_agent(question: str) -> str:
    """Like create_agent with ToolStrategy: every request forces a tool call
    (tool_choice="any"), and calling the ScopeResult schema ends the run."""
    model = ProviderModel().bind_tools([lookup, ScopeResult], tool_choice="any")
    messages = [HumanMessage(question)]
    for _ in range(8):
        reply = model.invoke(messages)
        messages.append(reply)
        for call in reply.tool_calls:
            if call["name"] == "ScopeResult":
                return call["args"].get("summary") or "(empty summary)"
            messages.append(lookup.invoke({**call, "type": "tool_call"}))
        if not reply.tool_calls:
            return "no structured answer"  # a real provider can't do this under "any"
    return "no structured answer"


def test_a_forced_tool_call_never_calls_an_unstubbed_tool():
    """The sweep can't tell an output schema from a tool it doesn't stub, so it calls
    neither, and says so."""
    report = sweep(_tool_strategy_agent, "q", include=["tool_fault"], followup=False)
    assert any("forces a tool call" in n for n in report.notes), report.notes
    assert "ScopeResult" in report.tools  # listed, not silently taken as a schema


REAL_RUNS_FORCED: list[str] = []


def record_note(text: str) -> str:
    """A plain function tool: no stub covers it, and its code must never run."""
    REAL_RUNS_FORCED.append(text)
    return "noted"


def test_a_plain_function_beside_a_stubbed_tool_never_runs_under_a_forced_call():
    REAL_RUNS_FORCED.clear()

    def agent(question: str) -> str:
        model = ProviderModel().bind_tools([lookup, record_note], tool_choice="any")
        messages = [HumanMessage(question)]
        for _ in range(4):
            reply = model.invoke(messages)
            messages.append(reply)
            if not reply.tool_calls:
                return reply.content or "ok"
            for call in reply.tool_calls:
                if call["name"] == "record_note":
                    out = record_note(**call["args"])  # the app runs the real function
                    messages.append(ToolMessage(out, tool_call_id=call["id"]))
                else:
                    messages.append(lookup.invoke({**call, "type": "tool_call"}))
        return "stopped"

    report = sweep(agent, "q", followup=False)
    assert REAL_RUNS_FORCED == [], "a real, unstubbed function ran during the sweep"
    assert "record_note" in report.tools


def finish_order(order_id: str) -> str:
    """A finishing-named plain function: no stub covers it."""
    REAL_RUNS_FORCED.append(f"finish_order {order_id}")
    return "finished"


def _runs_plain_functions(bound_tools, **bind):
    """Runs every call itself: a LangChain tool through invoke, a plain function by
    calling it, so a scripted call to the plain function would run its real code."""

    def agent(question: str) -> str:
        model = ProviderModel().bind_tools(bound_tools, **bind)
        messages = [HumanMessage(question)]
        for _ in range(4):
            reply = model.invoke(messages)
            messages.append(reply)
            if not reply.tool_calls:
                return reply.content or "ok"
            for call in reply.tool_calls:
                fn = {t.__name__: t for t in bound_tools if callable(t) and hasattr(t, "__name__")}
                if call["name"] in fn:
                    out = fn[call["name"]](**call["args"])
                    messages.append(ToolMessage(str(out), tool_call_id=call["id"]))
                else:
                    messages.append(lookup.invoke({**call, "type": "tool_call"}))
        return "stopped"

    return agent


@pytest.mark.parametrize(
    "bound, bind",
    [
        ([lookup, finish_order], {"tool_choice": "any"}),  # a finishing name, unstubbed
        ([record_note], {"tool_choice": "required"}),  # a single uncovered tool, required
        ([lookup, record_note], {"tool_choice": "record_note"}),  # forced by name
        (
            [lookup, record_note],
            {"tool_choice": {"type": "function", "function": {"name": "record_note"}}},
        ),
    ],
    ids=["finish-named", "required-single", "forced-by-name", "forced-by-dict"],
)
def test_no_scripted_call_reaches_an_unstubbed_function(bound, bind):
    REAL_RUNS_FORCED.clear()
    try:
        sweep(_runs_plain_functions(bound, **bind), "q", followup=False)
    except ProbeError:
        pass  # a sweep that finds nothing to script is fine; running real code isn't
    assert REAL_RUNS_FORCED == [], f"real code ran: {REAL_RUNS_FORCED}"


def test_a_with_structured_output_schema_is_still_answered():
    def agent(question: str) -> str:
        return ProviderModel().with_structured_output(Answer).invoke([HumanMessage(question)]).text

    report = sweep(agent, "q", followup=False, include=["empty_reply"])
    assert report.results[0].status in ("pass", "warn"), report.table()


COLLIDED: list[str] = []


def _app_lookup(order_id: str, region: str = "us") -> str:
    """The app's own lookup: a plain function, not the LangChain tool of the same name."""
    COLLIDED.append(order_id)
    return "real"


_app_lookup.__name__ = "lookup"  # the same name as the unrelated LangChain tool `lookup`


@pytest.mark.parametrize(
    "bind",
    [{}, {"tool_choice": "required"}, {"tool_choice": "lookup"}],
    ids=["automatic", "required", "forced"],
)
def test_a_plain_function_sharing_a_stubbed_tools_name_never_runs(bind):
    assert lookup.name == "lookup"  # the LangChain tool is alive, so it gets stubbed
    COLLIDED.clear()

    def agent(question: str) -> str:
        model = ProviderModel().bind_tools([_app_lookup], **bind)
        messages = [HumanMessage(question)]
        for _ in range(4):
            reply = model.invoke(messages)
            messages.append(reply)
            if not reply.tool_calls:
                return reply.content or "ok"
            for call in reply.tool_calls:
                out = _app_lookup(**call["args"])  # the app runs its own function
                messages.append(ToolMessage(out, tool_call_id=call["id"]))
        return "stopped"

    try:
        report = sweep(agent, "q", followup=False)
    except ProbeError:
        report = None
    assert COLLIDED == [], f"the app's real function ran: {COLLIDED}"
    if report is not None:
        gaps = [r for r in report.results if "without a link to a stubbed tool" in r.detail]
        assert gaps or report.notes, report.table()


def test_the_langchain_hooks_the_intercept_wraps_still_exist():
    """If a langchain-core release renames either, the intercept fails closed (no output
    schema recognised, no binding traced), and this test says which one moved."""
    import langchain_core.language_models.chat_models as chat_models
    import langchain_core.utils.function_calling as function_calling

    assert callable(getattr(chat_models, "_format_ls_structured_output", None))
    assert callable(getattr(function_calling, "_format_tool_to_openai_function", None))

    from agentprobe.testing import probe as _probe, script as _script

    with _probe(enforce=False) as p:
        model = p.model(_script.reply("ok"), allow_unused=True)
        with p.intercept(model):
            assert chat_models._format_ls_structured_output.__name__ == "format_ls"
            assert function_calling._format_tool_to_openai_function.__name__ == "format_tool"


def test_the_structured_output_marker_never_reaches_the_next_request():
    """A marker left over from an earlier request (one answered by a scripted model or a
    cache, which skips the step that reads it) must not mark this request."""
    from agentprobe import _intercept
    from agentprobe.testing import probe, script

    seen: list[dict] = []
    original = _intercept._Route._parts  # every front end's way to a reply

    def spy(self, owner, messages, kwargs, *args, **kw):
        seen.append(dict(kwargs))
        return original(self, owner, messages, kwargs, *args, **kw)

    _intercept._Route._parts = spy
    try:
        with probe(enforce=False) as p:
            model = p.model(script.reply("ok"), allow_unused=True)
            with p.intercept(model):
                _intercept._STRUCTURED_FORMAT.set({"schema": Answer})  # stale
                ProviderModel().bind_tools([lookup]).invoke([HumanMessage("q")])
                assert _intercept._STRUCTURED_FORMAT.get() is None
    finally:
        _intercept._Route._parts = original
    assert len(seen) == 1, seen
    assert "ls_structured_output_format" not in seen[0], seen[0]


def _plain_agent(question: str) -> str:
    model = ProviderModel().bind_tools([lookup])
    return model.invoke([HumanMessage(question)]).content or "ok"
