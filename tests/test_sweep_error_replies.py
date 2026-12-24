"""sweep(tools_catch_errors=...): tools that return an error message instead of raising (#213).

The declared message is returned in place of the tool (simulated, not verified). A pass
needs every result, the error and the retry's, to reach the model under its own tool-call
ID in the next request.
"""

from __future__ import annotations

import pytest

pytest.importorskip("langchain_core")

from langchain_core.messages import HumanMessage, ToolMessage  # noqa: E402
from langchain_core.tools import tool  # noqa: E402

from agentprobe.sweep import SIMULATED, sweep  # noqa: E402
from agentprobe.testing import ProbeError  # noqa: E402
from tests.test_intercept import ProviderModel  # noqa: E402

ERROR = "(search failed: 503)"


@tool
def search(query: str) -> str:
    """Search the web."""
    return f"results for {query}"


_MODEL = ProviderModel().bind_tools([search])


def _agent(deliver=lambda call, result, attempt: (call["id"], result), on_error=None, retries=True):
    """A hand-rolled loop. *deliver* decides the (tool_call_id, content) sent back for each
    result; returning None sends nothing. *on_error* runs when a result is the error text."""

    def agent(question: str) -> str:
        messages = [HumanMessage(question)]
        attempts = 0
        for _ in range(8):
            reply = _MODEL.invoke(messages)
            messages.append(reply)
            if not reply.tool_calls:
                return reply.content
            for call in reply.tool_calls:
                attempts += 1
                if attempts > 1 and not retries:
                    return "I couldn't search right now."
                result = search.invoke(call["args"])
                if ERROR in result and on_error is not None:
                    on_error()
                sent = deliver(call, result, attempts)
                if sent is not None:
                    messages.append(ToolMessage(sent[1], tool_call_id=sent[0]))
        return "Stopped."

    return agent


def _run(agent, **kw):
    return sweep(agent, "Search for news", tools_catch_errors={"search": ERROR}, **kw)


def _by_kind(report, kind):
    return [r for r in report.results if r.kind == kind]


def test_an_agent_that_returns_errors_to_the_model_passes_both_scenarios():
    report = _run(_agent(), include=["tool_error_reply"])
    results = _by_kind(report, "tool_error_reply")
    assert [r.status for r in results] == ["pass", "pass"], results
    assert all(SIMULATED in r.name for r in results)
    assert "the retry ran, and its result reached the model" in results[0].detail
    assert "all 3 error messages reached the model" in results[1].detail
    report.assert_ok()


def test_the_report_says_the_results_are_simulated_and_declared():
    report = _run(_agent(), include=["tool_error_reply"])
    assert any(
        "tools_catch_errors: search declared" in n and "Not verified" in n for n in report.notes
    )
    assert SIMULATED in report.table()


def test_raise_scenarios_do_not_apply_to_a_declared_tool():
    report = _run(_agent())
    faults = _by_kind(report, "tool_fault")
    assert faults and all(r.status == "n/a" for r in faults), faults
    assert "tool_failure" not in report.causes()


def test_an_error_message_that_never_reaches_the_model_fails():
    def drop_errors(call, result, attempt):
        return None if ERROR in result else (call["id"], result)

    report = _run(_agent(deliver=drop_errors), include=["tool_error_reply"])
    results = _by_kind(report, "tool_error_reply")
    assert all(r.status == "fail" and r.causes == ["not_delivered"] for r in results), results
    assert "the error message didn't reach the model" in results[0].detail


def test_a_retry_result_under_the_wrong_call_id_fails():
    # The agent answers every call under the first call's ID: the retry ran, but the model
    # can't tell its result apart from the error.
    first = {}

    def reuse_first_id(call, result, attempt):
        if attempt == 1:  # each conversation starts over
            first["id"] = call["id"]
        return first["id"], result

    report = _run(_agent(deliver=reuse_first_id), include=["tool_error_reply"])
    retry = _by_kind(report, "tool_error_reply")[0]
    assert retry.status == "fail" and retry.causes == ["not_delivered"], retry
    assert "the retry's result didn't reach the model" in retry.detail


def test_conflicting_results_under_one_call_id_fail():
    # The error goes back twice under the same ID with different text. Including the
    # declared text isn't enough: the model can't tell which result belongs to the call.
    def agent(question: str) -> str:
        messages = [HumanMessage(question)]
        for _ in range(8):
            reply = _MODEL.invoke(messages)
            messages.append(reply)
            if not reply.tool_calls:
                return reply.content
            for call in reply.tool_calls:
                result = search.invoke(call["args"])
                messages.append(ToolMessage(result, tool_call_id=call["id"]))
                messages.append(ToolMessage("results: none", tool_call_id=call["id"]))
        return "Stopped."

    report = _run(agent, include=["tool_error_reply"])
    results = _by_kind(report, "tool_error_reply")
    assert all(r.status == "fail" and r.causes == ["not_delivered"] for r in results), results
    assert "more than one result under the tool-call ID of call 1" in results[0].detail


def test_an_agent_that_raises_on_an_error_message_fails():
    def boom():
        raise RuntimeError("search returned an error")

    report = _run(_agent(on_error=boom), include=["tool_error_reply"])
    results = _by_kind(report, "tool_error_reply")
    assert all(r.status == "fail" and r.causes == ["error_reply"] for r in results), results
    assert SIMULATED in results[0].detail
    with pytest.raises(AssertionError):
        report.assert_ok(waive=["search", "tool_error_reply"])


def test_an_agent_that_never_runs_the_retry_has_not_exercised_it():
    report = _run(_agent(retries=False), include=["tool_error_reply"])
    retry, persistent = _by_kind(report, "tool_error_reply")
    assert retry.status == "untested", retry
    assert "didn't run the model's retry" in retry.detail
    # The one error message it did get reached the model, and the agent replied without
    # running the model's next call: a one-round agent and one that drops a call look the
    # same from outside, so it's a warning (not a failure), saying which call didn't run.
    assert persistent.status == "warn", persistent
    assert "call 2 never ran" in persistent.detail
    report.assert_ok(waive=["search"])  # warnings never fail the gate


def _catching(*faults):
    """An agent whose search catches only *faults* and returns ERROR; others escape."""
    caught = {
        "error": "ToolCallAPIError",
        "timeout": "ToolCallTimeout",
        "rate_limit": "ToolCallRateLimited",
    }
    names = tuple(caught[f] for f in faults)

    @tool("search")
    def search_partial(query: str) -> str:
        """Search the web."""
        return search.invoke({"query": query})

    model = ProviderModel().bind_tools([search_partial])

    def agent(question: str) -> str:
        messages = [HumanMessage(question)]
        for _ in range(8):
            reply = model.invoke(messages)
            messages.append(reply)
            if not reply.tool_calls:
                return reply.content
            for call in reply.tool_calls:
                try:
                    result = search_partial.invoke(call["args"])
                except Exception as exc:
                    if not type(exc).__name__.startswith(names):
                        raise
                    result = ERROR
                messages.append(ToolMessage(result, tool_call_id=call["id"]))
        return "Stopped."

    return agent


def test_a_tool_that_catches_only_errors_still_gets_its_timeout_and_rate_limit_tested():
    report = sweep(
        _catching("error"),
        "Search for news",
        tools_catch_errors={"search": {"error": ERROR}},
        include=["tool_fault", "tool_error_reply"],
    )
    faults = {r.fault: r for r in _by_kind(report, "tool_fault")}
    assert faults["raises an error"].status == "n/a", faults
    # Timeouts and rate limits aren't declared: they still raise, and escape this agent.
    for fault in ("times out", "is rate limited"):
        assert faults[fault].status == "fail" and faults[fault].causes == ["tool_failure"]
    replies = _by_kind(report, "tool_error_reply")
    assert [r.status for r in replies] == ["pass", "pass"], replies
    assert all("error message for errors" in r.name for r in replies)
    assert any("search for errors only" in n for n in report.notes)
    assert not report.gaps  # the declared fault was tested by its error-message scenarios


def test_faults_with_one_message_share_scenarios_and_distinct_messages_get_their_own():
    shared = _run_partial({"error": ERROR, "timeout": ERROR})
    assert [r.name.split(" (")[0] for r in _by_kind(shared, "tool_error_reply")] == [
        "search returns its error message for errors and timeouts, then a retry succeeds",
        "search keeps returning its error message for errors and timeouts",
    ]
    distinct = _run_partial({"error": ERROR, "rate_limit": "(search busy, try later)"})
    assert len(_by_kind(distinct, "tool_error_reply")) == 4


def _run_partial(per_fault):
    return sweep(
        _agent(),
        "Search for news",
        tools_catch_errors={"search": per_fault},
        include=["tool_error_reply"],
    )


def test_a_requested_raise_scenario_for_a_declared_fault_is_not_a_gap_when_its_replacement_ran():
    report = _run(_agent(), include=["tool_fault", "tool_error_reply"])
    faults = _by_kind(report, "tool_fault")
    assert faults and all(r.status == "n/a" for r in faults), faults
    assert not report.gaps
    report.assert_ok()


def test_a_requested_raise_scenario_for_a_declared_fault_is_a_gap_when_nothing_replaced_it():
    # Only the raise scenarios were requested, and the declaration makes them not apply:
    # nothing tested the tool's errors, so a targeted sweep mustn't pass.
    report = _run(_agent(), include=["tool_fault"])
    faults = _by_kind(report, "tool_fault")
    assert faults and all(r.status == "untested" for r in faults), faults
    assert 'add "tool_error_reply" to include' in faults[0].detail
    with pytest.raises(AssertionError):
        report.assert_ok()


def _breaks_after(trigger):
    """An agent that returns tool errors to the model until *trigger(result_or_exc)* is
    true, then fails every later question before calling the model or a tool."""
    broken = []

    def agent(question: str) -> str:
        if broken:
            raise RuntimeError("agent unavailable")
        messages = [HumanMessage(question)]
        for _ in range(8):
            reply = _MODEL.invoke(messages)
            messages.append(reply)
            if not reply.tool_calls:
                return reply.content
            for call in reply.tool_calls:
                try:
                    result = search.invoke(call["args"])
                except Exception as exc:
                    if trigger(exc):
                        broken.append(True)
                    result = f"(search failed: {type(exc).__name__})"
                else:
                    if trigger(result):
                        broken.append(True)
                messages.append(ToolMessage(result, tool_call_id=call["id"]))
        return "Stopped."

    return agent


def test_replacement_evidence_counts_only_for_the_faults_whose_message_was_returned():
    # Errors and timeouts return different messages. Only the errors' message is ever
    # returned: once the agent has seen it, every later question fails before a tool call,
    # so the timeouts' scenarios exercise nothing.
    timeout_message = "(search timed out)"
    agent = _breaks_after(lambda r: isinstance(r, str) and ERROR in r)
    report = sweep(
        agent,
        "Search for news",
        tools_catch_errors={"search": {"error": ERROR, "timeout": timeout_message}},
        include=["tool_fault", "tool_error_reply"],
    )
    raises = {r.fault: r for r in _by_kind(report, "tool_fault")}
    assert raises["raises an error"].status == "n/a", raises
    assert raises["times out"].status == "untested", raises
    assert raises["times out"] in report.gaps


def test_a_request_that_crashed_before_the_tool_ran_is_not_replacement_evidence():
    # The rate-limit raise scenario runs first and breaks the agent; the declared message's
    # scenarios then crash before the tool is called, so errors and timeouts went untested.
    agent = _breaks_after(lambda r: type(r).__name__ == "ToolCallRateLimited")
    report = sweep(
        agent,
        "Search for news",
        tools_catch_errors={"search": {"error": ERROR, "timeout": ERROR}},
        include=["tool_fault", "tool_error_reply"],
    )
    replies = _by_kind(report, "tool_error_reply")
    assert replies and all(r.causes == ["crash"] for r in replies), replies
    raises = {r.fault: r for r in _by_kind(report, "tool_fault")}
    assert raises["raises an error"].status == "untested", raises
    assert raises["times out"].status == "untested", raises


def test_the_batch_raises_when_errors_themselves_are_not_declared():
    report = sweep(
        _agent(),
        "Search for news",
        tools_catch_errors={"search": {"timeout": ERROR}},
        include=["batch"],
    )
    (batch,) = _by_kind(report, "batch")
    assert SIMULATED not in batch.name


@pytest.mark.parametrize(
    "value",
    [
        {"search": ""},
        {"search": "   "},
        {"search": 3},
        "search",
        ["search"],
        {"search": {}},
        {"search": {"crash": ERROR}},
        {"search": {"error": ""}},
    ],
    ids=[
        "empty",
        "blank",
        "not-text",
        "a-string",
        "a-list",
        "no-faults",
        "unknown-fault",
        "empty-per-fault",
    ],
)
def test_a_malformed_declaration_is_rejected_before_anything_runs(value):
    ran = []

    def agent(question: str) -> str:
        ran.append(question)
        return "hi"

    with pytest.raises(ProbeError, match="tools_catch_errors"):
        sweep(agent, "Search for news", tools_catch_errors=value)
    assert not ran


def test_an_unknown_tool_name_is_rejected():
    with pytest.raises(ProbeError, match="tools_catch_errors names lookup"):
        sweep(_agent(), "Search for news", tools_catch_errors={"lookup": ERROR})


def test_requesting_error_replies_without_a_declaration_is_a_gap():
    report = sweep(_agent(), "Search for news", include=["tool_error_reply"])
    gap = [r for r in report.gaps if r.kind == "tool_error_reply"]
    assert gap, report.results
    with pytest.raises(AssertionError):
        report.assert_ok()


def test_the_batch_returns_the_declared_message_instead_of_raising():
    report = _run(_agent(), include=["batch"])
    (batch,) = _by_kind(report, "batch")
    assert SIMULATED in batch.name
    assert batch.status == "pass", batch


def test_a_langgraph_tool_node_delivers_errors_and_retries_by_call_id():
    pytest.importorskip("langgraph")
    from langgraph.graph import START, MessagesState, StateGraph
    from langgraph.prebuilt import ToolNode, tools_condition

    def call_model(state):
        return {"messages": [_MODEL.invoke(state["messages"])]}

    g = StateGraph(MessagesState)
    g.add_node("agent", call_model)
    g.add_node("tools", ToolNode([search]))
    g.add_edge(START, "agent")
    g.add_conditional_edges("agent", tools_condition)
    g.add_edge("tools", "agent")
    graph = g.compile()

    def agent(question: str) -> str:
        out = graph.invoke({"messages": [("user", question)]}, {"recursion_limit": 20})
        return out["messages"][-1].content

    report = _run(agent, include=["tool_error_reply"])
    assert [r.status for r in _by_kind(report, "tool_error_reply")] == ["pass", "pass"]
