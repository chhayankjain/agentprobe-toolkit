"""run()/arun(): an omitted input and an explicit None are different.

Before 1.8 an explicit None was dropped, so ``p.run(agent, None)`` called
``agent()``. Now None is passed like any other input. The only exception is a
call whose signature proves it can't take None but can run without it; that
keeps the old behaviour with a DeprecationWarning. The agent is never called
twice to find out.
"""

from __future__ import annotations

import asyncio
import warnings
from typing import Any

import pytest

from agentprobe.testing import probe


def _run(agent: Any, *args: Any, use_async: bool = False, **kwargs: Any):
    with probe(enforce=False) as p:
        if use_async:
            return asyncio.run(_arun(p, agent, *args, **kwargs))
        return p.run(agent, *args, **kwargs)


async def _arun(p: Any, agent: Any, *args: Any, **kwargs: Any):
    return await p.arun(agent, *args, **kwargs)


both = pytest.mark.parametrize("use_async", [False, True], ids=["run", "arun"])


@both
def test_omitted_input_calls_the_agent_with_no_argument(use_async, recwarn):
    result = _run(lambda: "no input", use_async=use_async)
    assert result.answer == "no input"
    assert not [w for w in recwarn if issubclass(w.category, DeprecationWarning)]


@both
def test_explicit_none_is_passed_to_the_agent(use_async, recwarn):
    result = _run(lambda value: f"got {value!r}", None, use_async=use_async)
    assert result.exception is None
    assert result.answer == "got None"
    assert not [w for w in recwarn if issubclass(w.category, DeprecationWarning)]


@both
def test_explicit_none_keeps_its_position_before_other_arguments(use_async):
    result = _run(lambda a, b: f"{a!r},{b!r}", None, 2, use_async=use_async)
    assert result.answer == "None,2"


@both
def test_explicit_none_with_keyword_arguments(use_async):
    def agent(value, *, config):
        return f"{value!r} {config}"

    result = _run(agent, None, config="cfg", use_async=use_async)
    assert result.answer == "None cfg"


@both
def test_zero_argument_agent_keeps_the_old_behaviour_with_a_warning(use_async):
    calls = []

    def agent():
        calls.append(1)
        return "ran"

    with pytest.warns(DeprecationWarning, match="takes no input"):
        result = _run(agent, None, use_async=use_async)
    assert result.answer == "ran"
    assert calls == [1]


def test_the_warning_points_at_the_callers_line():
    with probe(enforce=False) as p:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            p.run(lambda: "ran", None)
    (warning,) = [w for w in caught if issubclass(w.category, DeprecationWarning)]
    assert warning.filename == __file__


@both
def test_fallback_considers_keyword_arguments(use_async):
    # Can't bind None positionally (only keyword-only parameters), can bind
    # without it: the old behaviour, with a warning.
    def agent(*, config):
        return f"config={config}"

    with pytest.warns(DeprecationWarning):
        result = _run(agent, None, config="cfg", use_async=use_async)
    assert result.answer == "config=cfg"


@both
def test_a_call_that_binds_neither_way_gets_none_and_reports_the_error(use_async):
    calls = []

    def agent(a, b):
        calls.append((a, b))
        return "unreachable"

    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        result = _run(agent, None, use_async=use_async)
    assert isinstance(result.exception, TypeError)
    assert calls == []


class _Uninspectable:
    __signature__ = (
        "not a signature"  # inspect.signature() raises (TypeError or ValueError, by Python version)
    )

    def __call__(self, *args: Any) -> str:
        return f"args={args!r}"


@both
def test_an_uninspectable_callable_receives_none(use_async):
    with pytest.raises((TypeError, ValueError)):
        import inspect

        inspect.signature(_Uninspectable())
    result = _run(_Uninspectable(), None, use_async=use_async)
    assert result.answer == "args=(None,)"


@both
def test_an_internal_type_error_runs_the_agent_once(use_async):
    calls = []

    def agent(value):
        calls.append(value)
        raise TypeError("a bug inside the agent")

    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        result = _run(agent, None, use_async=use_async)
    assert isinstance(result.exception, TypeError)
    assert "a bug inside the agent" in str(result.exception)
    assert calls == [None]  # called once, with None; never retried without it


@both
def test_an_internal_type_error_in_a_zero_argument_agent_runs_it_once(use_async):
    calls = []

    def agent():
        calls.append(1)
        raise TypeError("a bug inside the agent")

    with pytest.warns(DeprecationWarning):
        result = _run(agent, None, use_async=use_async)
    assert isinstance(result.exception, TypeError)
    assert calls == [1]


@both
def test_an_omitted_input_is_reported_as_none(use_async):
    result = _run(lambda: "ok", use_async=use_async)
    assert result.input is None
    assert result.to_dict()["input"] is None


@both
def test_an_explicit_none_input_is_reported_as_none(use_async):
    result = _run(lambda value: "ok", None, use_async=use_async)
    assert result.input is None
    assert result.to_dict()["input"] is None


@both
def test_a_given_input_is_reported_unchanged(use_async):
    result = _run(lambda value: "ok", "order 42", use_async=use_async)
    assert result.input == "order 42"
    assert result.to_dict()["input"] == "order 42"


class _InvokeAgent:
    def __init__(self) -> None:
        self.received: list[Any] = []

    def invoke(self, input: Any, config: Any = None) -> str:
        self.received.append((input, config))
        return "invoked"


def test_invoke_objects_receive_explicit_none():
    agent = _InvokeAgent()
    result = _run(agent, None, config={"k": 1})
    assert result.answer == "invoked"
    assert agent.received == [(None, {"k": 1})]


def test_resuming_a_langgraph_graph_from_a_static_breakpoint():
    """The workflow this supports: a graph compiled with ``interrupt_before`` and
    a checkpointer stops before a node; ``graph.invoke(None, config)`` resumes it
    from the checkpoint. (A dynamic ``interrupt()`` resumes with
    ``Command(resume=...)`` instead, which was never affected.)"""
    pytest.importorskip("langgraph")
    from typing import TypedDict

    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.graph import END, START, StateGraph

    class State(TypedDict):
        order: str
        status: str

    def charge(order_id: str) -> str:
        return f"charged {order_id}"

    with probe() as p:
        tools = p.wrap({"charge": charge})

        def plan(state: State) -> dict[str, str]:
            return {"status": "planned"}

        def act(state: State) -> dict[str, str]:
            return {"status": tools["charge"](state["order"])}

        builder = StateGraph(State)
        builder.add_node("plan", plan)
        builder.add_node("act", act)
        builder.add_edge(START, "plan")
        builder.add_edge("plan", "act")
        builder.add_edge("act", END)
        graph = builder.compile(checkpointer=InMemorySaver(), interrupt_before=["act"])
        config = {"configurable": {"thread_id": "t1"}}

        paused = p.run(graph, {"order": "42", "status": ""}, config=config)
        paused.assert_no_crash()
        paused.assert_not_called("charge")  # stopped before "act"

        resumed = p.run(graph, None, config=config)
        resumed.assert_no_crash()
        resumed.assert_called_times("charge", 1)
        assert graph.get_state(config).values["status"] == "charged 42"
