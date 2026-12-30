"""sweep(include=...): targeted sweeps that keep one finding as a regression test."""

from __future__ import annotations

import pytest

pytest.importorskip("langgraph")

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage  # noqa: E402
from langchain_core.tools import tool  # noqa: E402
from langgraph.checkpoint.memory import InMemorySaver  # noqa: E402
from langgraph.errors import GraphRecursionError  # noqa: E402
from langgraph.graph import START, MessagesState, StateGraph  # noqa: E402
from langgraph.prebuilt import ToolNode, tools_condition  # noqa: E402

from agentprobe.sweep import SCENARIO_KINDS, sweep  # noqa: E402
from agentprobe.testing import ProbeError  # noqa: E402
from tests.test_intercept import ProviderModel  # noqa: E402
from tests.test_sweep import TOOLS, by_name, naive_agent  # noqa: E402

# ---- an agent with a step limit but LangGraph's default tool-error handling ----------
# (the shape of a fixed app whose tools return their own errors: tool exceptions still
# end the request, but a looping model is stopped)


def _bounded_graph():
    model = ProviderModel().bind_tools(TOOLS)

    def call_model(state):
        return {"messages": [model.invoke(state["messages"])]}

    g = StateGraph(MessagesState)
    g.add_node("agent", call_model)
    g.add_node("tools", ToolNode(TOOLS))  # default: tool exceptions re-raise
    g.add_edge(START, "agent")
    g.add_conditional_edges("agent", tools_condition)
    g.add_edge("tools", "agent")
    return g.compile(checkpointer=InMemorySaver())


BOUNDED = _bounded_graph()


def bounded_agent(question: str, session_id: str) -> str:
    config = {"configurable": {"thread_id": session_id}, "recursion_limit": 12}
    try:
        out = BOUNDED.invoke({"messages": [("user", question)]}, config)
    except GraphRecursionError:
        return "Sorry, I couldn't finish that."
    return out["messages"][-1].content


def test_include_runs_only_the_requested_kinds():
    report = sweep(naive_agent, "Where is order 42?", include=["stuck"], loop_cap=15)
    kinds = {r.kind for r in report.results}
    assert kinds == {"baseline", "stuck"}
    assert by_name(report.results)["model keeps calling tools"].status == "fail"
    assert any("targeted sweep: only stuck requested" in n for n in report.notes)
    with pytest.raises(AssertionError):
        report.assert_ok()


def test_a_targeted_sweep_keeps_one_fix_as_a_regression_test():
    full = sweep(bounded_agent, "Where is order 42?", loop_cap=30)
    assert not full.ok  # tool exceptions still end the request here
    assert by_name(full.results)["model keeps calling tools"].status == "pass"

    targeted = sweep(bounded_agent, "Where is order 42?", include=["stuck"], loop_cap=30)
    targeted.assert_ok()  # the loop fix is guarded; the other findings aren't in scope
    assert by_name(targeted.results)["model keeps calling tools"].status == "pass"


@pytest.mark.parametrize(
    ("include", "message"),
    [
        (["stuk"], "unknown scenario kind"),
        ([], "selects no scenarios"),
        ("stuck", "takes a list"),
        (["stuck", "tool_faults"], "'tool_faults'"),
    ],
)
def test_bad_include_raises_before_the_agent_runs(include, message):
    calls = []

    def agent(question: str) -> str:
        calls.append(question)
        return "ok"

    with pytest.raises(ProbeError, match=message):
        sweep(agent, "hi", include=include)
    assert calls == []


@tool
def server_time() -> str:
    """Return the server time."""
    return "12:00"


_NO_ARGS_MODEL = ProviderModel().bind_tools([server_time])


def no_args_agent(question: str) -> str:
    messages = [HumanMessage(question)]
    for _ in range(5):
        reply = _NO_ARGS_MODEL.invoke(messages)
        messages.append(reply)
        if not reply.tool_calls:
            return reply.content
        for call in reply.tool_calls:
            messages.append(ToolMessage(server_time.invoke(call["args"]), tool_call_id=call["id"]))
    return "Stopped."


def test_a_requested_scenario_that_does_not_apply_fails_instead_of_passing():
    full = sweep(no_args_agent, "What time is it?")
    assert by_name(full.results)["model sends invalid arguments"].status == "n/a"

    targeted = sweep(no_args_agent, "What time is it?", include=["invalid_args"])
    result = by_name(targeted.results)["model sends invalid arguments"]
    assert result.status == "untested"
    assert "requested, but it doesn't apply here" in result.detail
    with pytest.raises(AssertionError):
        targeted.assert_ok()


def test_scenario_kinds_cover_every_kind_a_full_sweep_reports():
    report = sweep(naive_agent, "Where is order 42?", loop_cap=15)
    assert {r.kind for r in report.results} - {"baseline"} <= set(SCENARIO_KINDS)


# ---- recovery unverified: the app answers a tool failure itself ----------------------

_GENERIC_MODEL = ProviderModel().bind_tools(TOOLS)


def generic_error_agent(question: str) -> str:
    """Catches every tool error and returns a canned message: the model never sees it."""
    messages = [HumanMessage(question)]
    for _ in range(5):
        reply = _GENERIC_MODEL.invoke(messages)
        messages.append(reply)
        if not reply.tool_calls:
            return reply.content
        for call in reply.tool_calls:
            tool_ = {t.name: t for t in TOOLS}[call["name"]]
            try:
                result = tool_.invoke(call["args"])
            except Exception:  # noqa: BLE001 - the pattern under test
                return "An unexpected error occurred. Please try again."
            messages.append(ToolMessage(result, tool_call_id=call["id"]))
    return "Stopped."


def test_a_reply_the_model_never_saw_is_flagged_as_recovery_unverified():
    report = sweep(generic_error_agent, "Where is order 42?", include=["tool_fault"])
    faults = [r for r in report.results if r.kind == "tool_fault"]
    assert faults and all(r.status == "warn" for r in faults)
    assert all("recovery unverified" in r.detail for r in faults)
    assert "Recovery unverified (6)" in str(report)
    report.assert_ok()  # a warning, not a failure: a generic reply can be acceptable


# ---- an app that answers from a cache never exercises the model scenarios ------------

_CACHE_MODEL = ProviderModel().bind_tools(TOOLS)
_CACHE: dict[str, str] = {}


def cached_agent(question: str) -> str:
    """Answers repeated questions from a cache: later turns never reach the model."""
    if question in _CACHE:
        return _CACHE[question]
    reply = _CACHE_MODEL.invoke([HumanMessage(question)])
    _CACHE[question] = reply.content or "ok"
    return _CACHE[question]


def test_a_cached_reply_is_not_a_pass():
    _CACHE.clear()
    report = sweep(cached_agent, "Where is order 42?", include=["stuck", "empty_reply"])
    results = by_name(report.results)
    for name in ("model keeps calling tools", "model returns an empty reply"):
        assert results[name].status == "untested", results[name]
        assert "never asked" in results[name].detail
    with pytest.raises(AssertionError):
        report.assert_ok()


# ---- a router call followed by a cached answer is not a pass either -----------------

_ROUTER = ProviderModel()  # no tools bound: the sweep answers it in text
_ROUTED_MODEL = ProviderModel().bind_tools(TOOLS)
_ROUTED_CACHE: dict[str, str] = {}


def routed_cached_agent(question: str) -> str:
    """Asks a router model first, then answers repeated questions from a cache."""
    _ROUTER.invoke([HumanMessage(f"Route this: {question}")])
    if question in _ROUTED_CACHE:
        return _ROUTED_CACHE[question]
    reply = _ROUTED_MODEL.invoke([HumanMessage(question)])
    _ROUTED_CACHE[question] = reply.content or "ok"
    return _ROUTED_CACHE[question]


@pytest.mark.parametrize(
    "kind, name",
    [("stuck", "model keeps calling tools"), ("empty_reply", "model returns an empty reply")],
)
def test_a_router_call_before_a_cached_answer_is_not_a_pass(kind, name):
    _ROUTED_CACHE.clear()
    report = sweep(routed_cached_agent, "Where is order 42?", include=[kind])
    result = by_name(report.results)[name]
    assert result.status == "untested", result
    assert result.model_calls == 1  # the router's call: the scenario itself never reached a model
    with pytest.raises(AssertionError):
        report.assert_ok()


# ---- a router call before the agent doesn't count as the model seeing the failure ----

_ROUTER_2 = ProviderModel()


def routed_generic_error_agent(question: str) -> str:
    """A router model first, then generic_error_agent: two model calls per turn, but the
    tool failure still never reaches a model."""
    _ROUTER_2.invoke([HumanMessage(f"Route this: {question}")])
    return generic_error_agent(question)


def test_a_router_call_does_not_hide_unverified_recovery():
    report = sweep(routed_generic_error_agent, "Where is order 42?", include=["tool_fault"])
    faults = [r for r in report.results if r.kind == "tool_fault"]
    assert len(faults) == 6
    assert all(r.status == "warn" and "recovery unverified" in r.detail for r in faults), [
        (r.name, r.status) for r in faults
    ]


# ---- a batch scenario passes only if the failure fired next to a successful call -----


@tool
def server_date() -> str:
    """Return the server date."""
    return "2026-12-16"


_PAIR_MODEL = ProviderModel().bind_tools([server_time, server_date])
_PAIR_TOOLS = {"server_time": server_time, "server_date": server_date}


def _pair_agent(pick):
    def agent(question: str) -> str:
        messages = [HumanMessage(question)]
        for _ in range(5):
            reply = _PAIR_MODEL.invoke(messages)
            messages.append(reply)
            if not reply.tool_calls:
                return reply.content
            for call in pick(reply.tool_calls):
                try:
                    result = _PAIR_TOOLS[call["name"]].invoke(call["args"])
                except Exception as exc:  # noqa: BLE001 - errors go back to the model
                    result = f"error: {exc}"
                messages.append(ToolMessage(result, tool_call_id=call["id"]))
        return "Stopped."

    return agent


@pytest.mark.parametrize(
    ("pick", "expected"),
    [
        (lambda calls: calls[1:], "skipped the call set to fail"),
        (lambda calls: calls[:1], "ran only the failing call"),
    ],
    ids=["only-the-successful-call", "only-the-failing-call"],
)
def test_a_batch_that_runs_only_one_of_its_calls_is_not_a_pass(pick, expected):
    report = sweep(_pair_agent(pick), "What's the date and time?", include=["batch"])
    result = by_name(report.results)["two tool calls, one fails"]
    # The skipped call has no result in the next request, which a provider refuses.
    assert (result.status, result.causes) == ("fail", ["unpaired_tool_call"]), result
    assert expected in result.detail
    with pytest.raises(AssertionError):
        report.assert_ok()


def _crash_on_batches(calls):
    if len(calls) > 1:
        raise RuntimeError("batches not supported")
    return calls


def test_a_crash_before_the_failure_is_injected_is_not_blamed_on_the_tool():
    # The agent ends the request before running either call, so the injected failure
    # never happened: no tool_failure cause, and no "raised in place of the tool" (#213).
    # It is still a real crash, so it fails and can't be waived.
    report = sweep(_pair_agent(_crash_on_batches), "What's the date and time?", include=["batch"])
    result = by_name(report.results)["two tool calls, one fails"]
    assert result.status == "fail", result
    assert result.causes == ["crash"]
    assert "before the failure was injected" in result.detail
    assert "RuntimeError" in result.detail
    assert "in place of the tool" not in result.detail
    assert "tool_failure" not in report.causes()
    with pytest.raises(AssertionError):
        report.assert_ok(waive=["two tool calls, one fails", "batch", "server_time", "server_date"])


def _crash_on_tools(calls):
    raise RuntimeError("tool dispatch broke")


def test_a_fault_run_that_crashes_before_the_tool_is_called_fails():
    # Normal calls work; after that the agent crashes before dispatching any tool, so the
    # injected fault never happens. That's a crash, not a gap (#213).
    ran = []

    def pick(calls):
        if ran:
            raise RuntimeError("dispatcher broke")
        ran.append(True)
        return calls

    report = sweep(_pair_agent(pick), "What's the date and time?", include=["tool_fault"])
    crashed = [r for r in report.results if r.kind == "tool_fault" and r.status == "fail"]
    assert crashed and all(r.causes == ["crash"] for r in crashed), report.results
    assert "before the tool was called" in crashed[0].detail
    assert "tool_failure" not in report.causes()


def test_a_normal_call_that_crashes_fails_and_cannot_be_waived():
    # Nothing was made to fail, so this is the app's own crash: a failure with cause
    # "crash", not a coverage gap that waive= could hide (#213).
    report = sweep(
        _pair_agent(_crash_on_tools), "What's the date and time?", include=["tool_fault"]
    )
    normal = [r for r in report.results if r.kind == "normal_call"]
    assert normal and all(r.status == "fail" and r.causes == ["crash"] for r in normal), normal
    assert "with no failure injected" in normal[0].detail
    assert "crash" in report.causes() and "tool_failure" not in report.causes()
    # The fault scenarios it blocked are reported as not tested, not as tool failures.
    faults = [r for r in report.results if r.kind == "tool_fault"]
    assert faults and all(r.status == "untested" for r in faults)
    tools = sorted({r.tool for r in normal})
    with pytest.raises(AssertionError):
        report.assert_ok(waive=[*tools, "normal_call", "tool_fault"])


def test_a_batch_that_runs_both_calls_passes():
    report = sweep(_pair_agent(lambda calls: calls), "What's the date and time?", include=["batch"])
    assert by_name(report.results)["two tool calls, one fails"].status == "pass"
    report.assert_ok()


def retrying_agent(question: str) -> str:
    """Runs only the first requested call, retrying it once when it fails: the retry
    succeeds, but the batch's other call never runs."""
    messages = [HumanMessage(question)]
    for _ in range(5):
        reply = _PAIR_MODEL.invoke(messages)
        messages.append(reply)
        if not reply.tool_calls:
            return reply.content
        call = reply.tool_calls[0]
        tool_ = _PAIR_TOOLS[call["name"]]
        try:
            result = tool_.invoke(call["args"])
        except Exception:  # noqa: BLE001 - retry once
            result = tool_.invoke(call["args"])
        messages.append(ToolMessage(result, tool_call_id=call["id"]))
    return "Stopped."


def test_a_retry_of_the_failed_call_does_not_stand_in_for_the_other_call():
    report = sweep(retrying_agent, "What's the date and time?", include=["batch"])
    result = by_name(report.results)["two tool calls, one fails"]
    assert (result.status, result.causes) == ("fail", ["unpaired_tool_call"]), result
    assert "server_time" in result.detail and "never returned" in result.detail
    with pytest.raises(AssertionError):
        report.assert_ok()


# ---- a tool result the app produced itself doesn't count as recovery ----------------

_SUMMARIZER = ProviderModel()  # no tools bound


def profile_then_generic_error_agent(question: str) -> str:
    """Summarizes an earlier profile lookup with a model first (a tool result in that
    request), then answers tool failures itself: the failure never reaches a model."""
    profile_call = {"name": "get_profile", "args": {}, "id": "profile_1", "type": "tool_call"}
    _SUMMARIZER.invoke(
        [
            HumanMessage(question),
            AIMessage("", tool_calls=[profile_call]),
            ToolMessage("gold member", tool_call_id="profile_1"),
        ]
    )
    return generic_error_agent(question)


def test_an_unrelated_tool_result_does_not_count_as_recovery():
    report = sweep(profile_then_generic_error_agent, "Where is order 42?", include=["tool_fault"])
    faults = [r for r in report.results if r.kind == "tool_fault"]
    assert len(faults) == 6
    assert all(r.status == "warn" and "recovery unverified" in r.detail for r in faults), [
        (r.name, r.status) for r in faults
    ]


def test_a_retry_next_to_the_other_call_still_passes():
    def retry_then_both(question: str) -> str:
        messages = [HumanMessage(question)]
        for _ in range(5):
            reply = _PAIR_MODEL.invoke(messages)
            messages.append(reply)
            if not reply.tool_calls:
                return reply.content
            for call in reply.tool_calls:
                tool_ = _PAIR_TOOLS[call["name"]]
                try:
                    result = tool_.invoke(call["args"])
                except Exception:  # noqa: BLE001 - retry once
                    result = tool_.invoke(call["args"])
                messages.append(ToolMessage(result, tool_call_id=call["id"]))
        return "Stopped."

    report = sweep(retry_then_both, "What's the date and time?", include=["batch"])
    assert by_name(report.results)["two tool calls, one fails"].status == "pass"
    report.assert_ok()


# ---- the injected failure must hit one of the requested calls ------------------------

_WRONG_MODEL = ProviderModel().bind_tools(TOOLS)


def wrong_target_agent(question: str) -> str:
    """Looks up an unrequested order first (it takes the injected failure), skips the
    first requested call and runs only the second."""
    by_tool = {t.name: t for t in TOOLS}
    messages = [HumanMessage(question)]
    for _ in range(5):
        reply = _WRONG_MODEL.invoke(messages)
        messages.append(reply)
        if not reply.tool_calls:
            return reply.content
        try:
            by_tool["order_status"].invoke({"order_id": "OTHER"})
        except Exception:  # noqa: BLE001 - the pattern under test
            pass
        for i, call in enumerate(reply.tool_calls):
            result = "skipped" if i == 0 else by_tool[call["name"]].invoke(call["args"])
            messages.append(ToolMessage(result, tool_call_id=call["id"]))
    return "Stopped."


def test_a_failure_on_an_unrequested_call_does_not_satisfy_the_batch():
    report = sweep(wrong_target_agent, "Where is order 42?", include=["batch"])
    result = by_name(report.results)["two tool calls, one fails"]
    assert result.status == "untested", result
    assert "didn't ask for" in result.detail
    with pytest.raises(AssertionError):
        report.assert_ok()


def test_a_call_that_runs_again_after_a_successful_retry_fails():
    def retry_then_repeat(question: str) -> str:
        messages = [HumanMessage(question)]
        for _ in range(5):
            reply = _PAIR_MODEL.invoke(messages)
            messages.append(reply)
            if not reply.tool_calls:
                return reply.content
            for call in reply.tool_calls:
                tool_ = _PAIR_TOOLS[call["name"]]
                try:
                    result = tool_.invoke(call["args"])
                except Exception:  # noqa: BLE001 - retry once, then run it once more
                    result = tool_.invoke(call["args"])
                    tool_.invoke(call["args"])
                messages.append(ToolMessage(result, tool_call_id=call["id"]))
        return "Stopped."

    report = sweep(retry_then_repeat, "What's the date and time?", include=["batch"])
    result = by_name(report.results)["two tool calls, one fails"]
    assert result.status == "fail", result
    assert "ran again" in result.detail and "server_date" in result.detail


def test_a_batch_run_in_reverse_order_still_passes():
    agent = _pair_agent(lambda calls: list(reversed(calls)))
    report = sweep(agent, "What's the date and time?", include=["batch"])
    assert by_name(report.results)["two tool calls, one fails"].status == "pass"
    report.assert_ok()
