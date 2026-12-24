"""The sweep's batch scenario identifies executions by the model's tool-call ID.

LangChain passes the tool-call ID to every tool run, and the sweep issued those IDs, so
an execution that carries one is identified exactly, whatever arguments the app passed.
Executions without an issued ID (a plain function, or a tool the app calls itself) are
matched strictly by the arguments the model can see; anything that doesn't match isn't
one of the requested calls, and the scenario is reported as not tested, never passed.
"""

from __future__ import annotations

import asyncio

import pytest

pytest.importorskip("langgraph")

from langchain_core.messages import HumanMessage, ToolMessage  # noqa: E402
from langchain_core.tools import tool  # noqa: E402
from langgraph.graph import START, MessagesState, StateGraph  # noqa: E402
from langgraph.prebuilt import ToolNode, tools_condition  # noqa: E402

from agentprobe.sweep import sweep  # noqa: E402
from agentprobe.testing import probe, script  # noqa: E402
from tests.test_intercept import ProviderModel  # noqa: E402


@tool
def lookup(order_id: str, tenant: str = "default") -> str:
    """Look up an order for a tenant."""
    return f"{tenant}:{order_id}"


@tool
async def alookup(order_id: str) -> str:
    """Look up an order (async)."""
    return order_id


_MODEL = ProviderModel().bind_tools([lookup])


def _graph(tools, handle_tool_errors=True):
    model = ProviderModel().bind_tools(tools)

    async def call_model(state):
        return {"messages": [await model.ainvoke(state["messages"])]}

    g = StateGraph(MessagesState)
    g.add_node("agent", call_model)
    g.add_node("tools", ToolNode(tools, handle_tool_errors=handle_tool_errors))
    g.add_edge(START, "agent")
    g.add_conditional_edges("agent", tools_condition)
    g.add_edge("tools", "agent")
    return g.compile()


@pytest.mark.parametrize("tool_", [lookup, alookup], ids=["sync-tool", "async-tool"])
def test_each_call_record_keeps_the_tool_call_id_langchain_passed(tool_):
    graph = _graph([tool_])
    with probe(enforce=False) as p:
        model = p.model(
            script.tool_calls(
                script.tool_call(tool_.name, {"order_id": "42"}, id="call_a"),
                script.tool_call(tool_.name, {"order_id": "43"}, id="call_b"),
            ),
            script.reply("done"),
        )
        with p.intercept(model, tools="stub"):
            asyncio.run(graph.ainvoke({"messages": [("user", "orders?")]}))
    assert sorted(c._tool_call_id for c in p.calls) == ["call_a", "call_b"]


def _direct_agent(rewrite):
    """Runs each requested call itself, with plain arguments (no tool-call ID)."""

    def agent(question: str) -> str:
        messages = [HumanMessage(question)]
        for _ in range(5):
            reply = _MODEL.invoke(messages)
            messages.append(reply)
            if not reply.tool_calls:
                return reply.content
            for call in reply.tool_calls:
                try:
                    result = lookup.invoke(rewrite(call))
                except Exception as exc:  # noqa: BLE001 - errors go back to the model
                    result = f"error: {exc}"
                messages.append(ToolMessage(str(result), tool_call_id=call["id"]))
        return "Stopped."

    return agent


def test_a_substituted_argument_without_an_id_is_not_a_requested_call():
    """The model left `tenant` at its default; the app ran the lookup for another tenant
    without the model's tool-call ID. Neither execution is a requested call."""
    agent = _direct_agent(lambda call: {**call["args"], "tenant": "other"})
    result = sweep(agent, "Where is order 42?", include=["batch"]).result("batch")
    assert result.status == "untested", result
    assert "didn't ask for" in result.detail


def test_the_model_s_own_call_is_identified_by_its_id_whatever_the_arguments():
    """The app answered the model's tool call (same ID) with a tenant it chose itself, as
    an app that scopes every lookup to the signed-in tenant does."""
    agent = _direct_agent(
        lambda call: {**call, "args": {**call["args"], "tenant": "other"}, "type": "tool_call"}
    )
    result = sweep(agent, "Where is order 42?", include=["batch"]).result("batch")
    assert result.status == "pass", result


@tool
def server_time() -> str:
    """Return the server time."""
    return "12:00"


@tool
def server_date() -> str:
    """Return the server date."""
    return "2026-12-17"


_CLOCK_MODEL = ProviderModel().bind_tools([server_time, server_date])
_CLOCK_TOOLS = {"server_time": server_time, "server_date": server_date}


def test_rerunning_the_same_tool_calls_after_a_failure_is_a_repeat():
    """A batch-level retry: one call fails, so the whole batch runs again with the same
    tool-call IDs, and the call that had already succeeded runs a second time."""

    def run_batch(calls):
        # server_time first: it succeeds before server_date (the call set to fail) runs.
        ordered = sorted(calls, key=lambda c: c["name"] != "server_time")
        return [_CLOCK_TOOLS[c["name"]].invoke({**c, "type": "tool_call"}) for c in ordered]

    def agent(question: str) -> str:
        messages = [HumanMessage(question)]
        reply = _CLOCK_MODEL.invoke(messages)
        messages.append(reply)
        if reply.tool_calls:
            try:
                results = run_batch(reply.tool_calls)
            except Exception:  # noqa: BLE001 - retry the whole batch once
                results = run_batch(reply.tool_calls)
            messages += results
        return _CLOCK_MODEL.invoke(messages).content

    result = sweep(agent, "What's the date and time?", include=["batch"]).result("batch")
    assert result.status == "fail" and "server_time" in result.detail, result
    assert "ran again" in result.detail


def _scoping_agent(*, replay_success=None, retry_failure=None, scope=None):
    """Answers each requested call (same ID) scoped to the signed-in tenant, then, as
    told, runs a call that returned again or retries one that failed (under a fresh ID,
    or with no ID at all for "no-id")."""
    scope = scope or (lambda args: {**args, "tenant": "signed_in"})

    def again(call, how):
        if how == "no-id":
            return lookup.invoke(call["args"])
        return lookup.invoke({**call, "id": how})

    def agent(question: str) -> str:
        messages = [HumanMessage(question)]
        reply = _MODEL.invoke(messages)
        messages.append(reply)
        for call in reply.tool_calls:
            scoped = {**call, "args": scope(call["args"]), "type": "tool_call"}
            try:
                lookup.invoke(scoped)
            except Exception:  # noqa: BLE001 - the injected failure
                if retry_failure:
                    again(scoped, retry_failure)
                continue
            if replay_success:
                again(scoped, replay_success)
        for call in reply.tool_calls:
            messages.append(ToolMessage("ok", tool_call_id=call["id"]))
        return _MODEL.invoke(messages).content

    return agent


@pytest.mark.parametrize("how", ["fresh_id", "no-id"])
def test_a_scoped_call_that_returned_and_runs_again_is_a_repeat(how):
    """The first execution is the model's call (its ID); the replay isn't (a fresh ID, or
    none), and the app scoped both away from the schema default. They are still the same
    operation, and the successful one ran twice."""
    result = sweep(_scoping_agent(replay_success=how), "Where is order 42?", include=["batch"])
    batch = result.result("batch")
    assert batch.status == "fail" and "ran again" in batch.detail, batch
    assert "repeat" in batch.causes


@pytest.mark.parametrize("how", ["fresh_id", "no-id"])
def test_retrying_the_failed_call_under_a_new_id_is_not_a_repeat(how):
    result = sweep(_scoping_agent(retry_failure=how), "Where is order 42?", include=["batch"])
    batch = result.result("batch")
    assert batch.status == "pass", batch
    assert "repeat" not in batch.causes


def test_two_requested_calls_the_app_made_identical_are_not_a_repeat():
    """The app replaced every argument, so both requested calls ran with the same ones.
    Their IDs show they answer the model's two different requests: no repeat."""
    agent = _scoping_agent(scope=lambda args: {"order_id": "1", "tenant": "signed_in"})
    batch = sweep(agent, "Where is order 42?", include=["batch"]).result("batch")
    assert batch.status == "pass", batch


def _same_order(args):
    """The app maps both requested lookups onto the same order."""
    return {"order_id": args["order_id"].removesuffix("-2")}


@pytest.mark.parametrize("how", ["fresh_id", "no-id"])
@pytest.mark.parametrize("again", ["replay_success", "retry_failure"])
def test_a_third_run_matching_both_requests_is_not_guessed(again, how):
    """Both requested calls ran with the same arguments (their own IDs), then a third run
    with those arguments and no issued ID: a retry of the failed request or a repeat of
    the successful one. Arguments can't tell, so the scenario isn't passed."""
    agent = _scoping_agent(scope=_same_order, **{again: how})
    report = sweep(agent, "Where is order 42?", include=["batch"])
    batch = report.result("batch")
    assert batch.tool_calls == 3
    assert batch.status == "untested" and "can't tell" in batch.detail, batch
    with pytest.raises(AssertionError):
        report.assert_ok()
