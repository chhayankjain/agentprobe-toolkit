"""Probe.intercept(): LangChain models and tools are routed through the probe wherever
the app created them, and everything is put back afterwards."""

from __future__ import annotations

import pytest

pytest.importorskip("langgraph")

from langchain_core.language_models.chat_models import BaseChatModel  # noqa: E402
from langchain_core.tools import BaseTool, tool  # noqa: E402
from langchain_core.utils.function_calling import convert_to_openai_tool  # noqa: E402
from langgraph.graph import START, MessagesState, StateGraph  # noqa: E402
from langgraph.prebuilt import ToolNode, tools_condition  # noqa: E402

from agentprobe.testing import ProbeError, ToolCallTimeout, probe, script  # noqa: E402

REAL_RUNS: list[str] = []


class ProviderModel(BaseChatModel):
    """Stands in for a provider integration (ChatOpenAI, ...): fails if really called."""

    @property
    def _llm_type(self) -> str:
        return "provider-stand-in"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        raise AssertionError("the real provider was called")

    def bind_tools(self, tools, **kwargs):
        return self.bind(tools=[convert_to_openai_tool(t) for t in tools], **kwargs)


@tool
def payment_status(order_id: str) -> str:
    """Payment status for an order."""
    REAL_RUNS.append(order_id)
    return f"order {order_id}: paid"


def _build_graph():
    model = ProviderModel().bind_tools([payment_status])

    def call_model(state):
        return {"messages": [model.invoke(state["messages"])]}

    g = StateGraph(MessagesState)
    g.add_node("agent", call_model)
    g.add_node("tools", ToolNode([payment_status]))
    g.add_edge(START, "agent")
    g.add_conditional_edges("agent", tools_condition)
    g.add_edge("tools", "agent")
    return g.compile()


# Built at import time, as many apps do: no way to pass a model or tools in.
GRAPH = _build_graph()


def answer(question: str) -> str:
    return GRAPH.invoke({"messages": [("user", question)]})["messages"][-1].content


def _script(p):
    return p.model(
        script.tool_call("payment_status", {"order_id": "42"}),
        script.reply("Order 42 is pending."),
    )


def test_models_and_tools_built_at_import_are_intercepted():
    REAL_RUNS.clear()
    with probe() as p:
        with p.intercept(_script(p)):
            p.on("payment_status").returns("pending")
            result = p.run(answer, "Did order 42 go through?")
    result.assert_no_crash()
    result.assert_answer_contains("pending")
    assert [(c.tool, c.kwargs, c.outcome) for c in result.calls] == [
        ("payment_status", {"order_id": "42"}, "returned")
    ]
    assert REAL_RUNS == []  # the substituted call never ran the tool


def test_the_real_tool_runs_in_probe_mode_without_a_rule():
    REAL_RUNS.clear()
    with probe() as p:
        with p.intercept(_script(p)):
            result = p.run(answer, "Did order 42 go through?")
    result.assert_no_crash()
    assert REAL_RUNS == ["42"]
    assert result.calls[0].outcome == "returned"


def test_stub_mode_never_runs_the_real_tool():
    REAL_RUNS.clear()
    with probe() as p:
        with p.intercept(_script(p), tools="stub", stub_result="stubbed"):
            result = p.run(answer, "Did order 42 go through?")
    result.assert_no_crash()
    assert REAL_RUNS == []
    assert result.calls[0].value == "'stubbed'" or "stubbed" in str(result.calls[0].value)


def test_faults_apply_to_intercepted_tools():
    with probe(enforce=False) as p:  # the run ends at the fault, so the reply step goes unused
        with p.intercept(_script(p)):
            p.on("payment_status").always_fail()
            result = p.run(answer, "Did order 42 go through?")
    # LangGraph's ToolNode re-raises tool errors by default (langgraph-prebuilt >= 1.0.2).
    assert isinstance(result.exception, ToolCallTimeout)


def test_everything_is_restored_after_the_block():
    before = (
        BaseChatModel._generate_with_cache,
        BaseChatModel._agenerate_with_cache,
        BaseChatModel.stream,
        BaseChatModel.astream,
        BaseTool.run,
        BaseTool.arun,
    )
    keys_before = set(payment_status.__dict__)
    with probe() as p:
        with p.intercept(_script(p)):
            p.on("payment_status").returns("pending")
            p.run(answer, "Did order 42 go through?")
    after = (
        BaseChatModel._generate_with_cache,
        BaseChatModel._agenerate_with_cache,
        BaseChatModel.stream,
        BaseChatModel.astream,
        BaseTool.run,
        BaseTool.arun,
    )
    assert before == after
    assert set(payment_status.__dict__) == keys_before


def test_restored_even_when_the_block_raises():
    before = BaseChatModel._generate_with_cache
    with probe(enforce=False) as p:
        with pytest.raises(RuntimeError, match="boom"):
            with p.intercept(_script(p)):
                raise RuntimeError("boom")
    assert BaseChatModel._generate_with_cache is before


def test_a_tool_wrapped_with_p_wrap_is_recorded_once():
    with probe() as p:
        wrapped = p.wrap(payment_status)
        with p.intercept(None):
            p.on("payment_status").returns("pending")
            result = p.run(lambda: wrapped.invoke({"order_id": "7"}))
    assert result.answer == "pending"
    assert len(result.calls) == 1


def test_streaming_calls_are_served_too():
    chunks: list = []
    with probe() as p:
        model = p.model(script.reply("streamed"))
        with p.intercept(model):
            p.run(lambda: chunks.extend(ProviderModel().stream("hi")))
    assert "".join(c.content for c in chunks) == "streamed"


def test_intercept_needs_an_entered_probe_and_cannot_nest():
    p = probe()
    with pytest.raises(ProbeError, match="entered probe"):
        with p.intercept(None):
            pass
    with probe(enforce=False) as p:
        with p.intercept(None):
            with pytest.raises(ProbeError, match="already active"):
                with p.intercept(None):
                    pass


def test_intercept_rejects_an_unknown_model_or_mode():
    with probe(enforce=False) as p:
        with pytest.raises(ProbeError, match="scripted model"):
            with p.intercept(object()):
                pass
        with pytest.raises(ProbeError, match="tools must be"):
            with p.intercept(None, tools="sometimes"):
                pass
