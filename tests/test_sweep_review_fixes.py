"""Sweep results stay true on agents that handle things correctly (1.10 review).

- A crash on the sweep's placeholder result (a tool that returns a dict) is a waivable gap,
  not an unwaivable crash "where nothing was made to fail".
- A result that reaches the model through a summarizer or a structured-output request is
  delivered, for the error-message scenarios and the slow-tool scenario alike.
- A slow call without a tool-call ID that the app dropped and re-asked for isn't a pass.
- A bounded agent that stops after the last error message, with a reply, isn't "not
  delivered".
- A declared tool whose normal call ends the turn stays visible in a targeted sweep.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import importlib

import pytest

pytest.importorskip("langgraph")

from langchain_core.language_models import BaseChatModel  # noqa: E402
from langchain_core.messages import HumanMessage, ToolMessage  # noqa: E402
from langchain_core.tools import tool  # noqa: E402
from langchain_core.utils.function_calling import convert_to_openai_tool  # noqa: E402
from pydantic import BaseModel  # noqa: E402

from agentprobe.sweep import sweep  # noqa: E402
from agentprobe.testing import ProbeError  # noqa: E402

pytestmark = pytest.mark.filterwarnings(
    "ignore:'asyncio.iscoroutinefunction' is deprecated:DeprecationWarning"
)


class ProviderModel(BaseChatModel):
    """A provider integration the sweep intercepts; fails if really called."""

    @property
    def _llm_type(self) -> str:
        return "provider-stand-in"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        raise AssertionError("the real provider was called")

    def bind_tools(self, tools, **kwargs):
        return self.bind(tools=[convert_to_openai_tool(t) for t in tools], **kwargs)


def _schema(name: str) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": "x",
            "parameters": {
                "type": "object",
                "properties": {"order_id": {"type": "string"}},
                "required": ["order_id"],
            },
        },
    }


# Plain-function registries for tools_from, read through the module the sweep resolves
# (pytest may import this file under another name).
def order_status(order_id: str) -> dict:
    return {"status": "shipped"}


def lookup_plain(order_id: str) -> str:
    return "real"


DICT_TOOLS = {"order_status": order_status}
PLAIN_TOOLS = {"lookup": lookup_plain}
MOD = importlib.import_module("tests.test_sweep_review_fixes")


@tool
def lookup(order_id: str) -> str:
    """Look up an order."""
    return "x"


class Answer(BaseModel):
    text: str


def _results(report, kind):
    return [r for r in report.results if r.kind == kind]


# ---- the placeholder result -----------------------------------------------------------


def _dict_reading_agent(question: str) -> str:
    """Reads a field of the dict its tool returns, as SDK apps do."""
    model = ProviderModel().bind(tools=[_schema("order_status")])
    messages = [HumanMessage(question)]
    for _ in range(6):
        reply = model.invoke(messages)
        messages.append(reply)
        if not reply.tool_calls:
            return reply.content or "ok"
        for call in reply.tool_calls:
            out = MOD.DICT_TOOLS[call["name"]](**call["args"])
            messages.append(ToolMessage(f"status={out['status']}", tool_call_id=call["id"]))
    return "stopped"


@pytest.mark.parametrize("include", [["tool_fault"], ["normal_call"], ["tool_empty"]])
def test_a_crash_on_the_placeholder_result_is_a_waivable_gap(include):
    spec = "tests.test_sweep_review_fixes:DICT_TOOLS"
    report = sweep(_dict_reading_agent, "q", tools_from=[spec], include=include)
    assert not any("crash" in r.causes for r in report.results), report.table()
    gaps = [r for r in report.results if r.tool == "order_status" and r.status == "untested"]
    assert gaps and all("placeholder" in r.detail for r in gaps), report.table()
    report.assert_ok(waive=["order_status"])  # the sweep made the tool's result a string


def test_a_crash_before_the_tool_is_called_is_still_a_crash():
    model = ProviderModel().bind_tools([lookup])

    def agent(question: str) -> str:
        reply = model.invoke([HumanMessage(question)])
        if reply.tool_calls:
            raise RuntimeError("the app broke before running the tool")
        return reply.content

    report = sweep(agent, "q", include=["normal_call"])
    (normal,) = _results(report, "normal_call")
    assert normal.status == "fail" and normal.causes == ["crash"], normal
    assert "before the tool was called" in normal.detail
    with pytest.raises(AssertionError):
        report.assert_ok(waive=["lookup"])


# ---- deliveries through a summarizer or a structured-output request -------------------


def _agent_with_final(final: str):
    model = ProviderModel().bind_tools([lookup])

    def agent(question: str) -> str:
        messages = [HumanMessage(question)]
        reply = model.invoke(messages)
        messages.append(reply)
        if not reply.tool_calls:
            return reply.content
        for call in reply.tool_calls:
            messages.append(lookup.invoke({**call, "type": "tool_call"}))
        if final == "structured":
            return ProviderModel().with_structured_output(Answer).invoke(messages).text or "ok"
        return ProviderModel().invoke(messages).content or "ok"  # a summarizer, no tools

    return agent


@pytest.mark.parametrize("final", ["structured", "summarizer"])
def test_an_error_message_read_by_a_final_request_is_delivered(final):
    report = sweep(
        _agent_with_final(final),
        "q",
        include=["tool_error_reply"],
        tools_catch_errors={"lookup": "(lookup failed)"},
    )
    retry, persist = _results(report, "tool_error_reply")
    assert "not_delivered" not in retry.causes + persist.causes, report.table()
    assert retry.status == "untested", retry  # the agent never retried: not exercised
    assert persist.status == "pass", persist


@pytest.mark.parametrize("final", ["structured", "summarizer"])
def test_a_slow_result_read_by_a_final_request_is_delivered(final):
    report = sweep(_agent_with_final(final), "q", include=["tool_slow"], slow_tool=0.2)
    (slow,) = _results(report, "tool_slow")
    assert slow.status == "pass", slow


# ---- slow calls without a tool-call ID ------------------------------------------------


def test_a_dropped_slow_call_without_an_id_is_not_a_pass():
    """The app gives up on the slow tool and asks the model again; the re-issued call is
    fast. Without a tool-call ID, its result can't stand in for the slow call's."""
    model = ProviderModel().bind(tools=[_schema("lookup")])

    def agent(question: str) -> str:
        with concurrent.futures.ThreadPoolExecutor() as pool:
            messages = [HumanMessage(question)]
            for _ in range(6):
                reply = model.invoke(messages)
                if not reply.tool_calls:
                    return reply.content
                outs, gave_up = [], False
                for call in reply.tool_calls:
                    future = pool.submit(MOD.PLAIN_TOOLS[call["name"]], **call["args"])
                    try:
                        text = str(future.result(timeout=0.1))
                        outs.append(ToolMessage(text, tool_call_id=call["id"]))
                    except concurrent.futures.TimeoutError:
                        gave_up = True
                if gave_up:
                    continue  # drop this step, ask the model again
                messages += [reply, *outs]
            return "stopped"

    spec = "tests.test_sweep_review_fixes:PLAIN_TOOLS"
    report = sweep(agent, "q", tools_from=[spec], include=["tool_slow"], slow_tool=0.4)
    (slow,) = _results(report, "tool_slow")
    assert slow.status == "untested", slow
    assert "has no tool-call ID" in slow.detail


def test_a_retried_slow_call_says_the_rerun_was_used():
    async_model = ProviderModel().bind_tools([lookup])

    async def agent(question: str) -> str:
        messages = [HumanMessage(question)]
        for _ in range(6):
            reply = await async_model.ainvoke(messages)
            messages.append(reply)
            if not reply.tool_calls:
                return reply.content
            for call in reply.tool_calls:
                tool_call = {**call, "type": "tool_call"}
                try:
                    out = await asyncio.wait_for(lookup.ainvoke(tool_call), timeout=0.1)
                except TimeoutError:
                    out = await lookup.ainvoke(tool_call)  # retry once, no deadline
                messages.append(out)
        return "stopped"

    report = sweep(agent, "q", include=["tool_slow"], slow_tool=0.4)
    (slow,) = _results(report, "tool_slow")
    assert slow.status == "warn", slow
    assert "the re-run's result reached the model" in slow.detail
    assert "never reached the model" not in slow.detail


# ---- a bounded agent ------------------------------------------------------------------


def test_a_bounded_agent_that_stops_after_the_last_message_passes():
    from langgraph.errors import GraphRecursionError
    from langgraph.graph import START, MessagesState, StateGraph
    from langgraph.prebuilt import ToolNode, tools_condition

    @tool
    def search(query: str) -> str:
        """Search."""
        return "x"

    model = ProviderModel().bind_tools([search])
    g = StateGraph(MessagesState)
    g.add_node("agent", lambda s: {"messages": [model.invoke(s["messages"])]})
    g.add_node("tools", ToolNode([search], handle_tool_errors=True))
    g.add_edge(START, "agent")
    g.add_conditional_edges("agent", tools_condition)
    g.add_edge("tools", "agent")
    graph = g.compile()

    def agent(question: str) -> str:
        try:
            out = graph.invoke({"messages": [("user", question)]}, {"recursion_limit": 6})
        except GraphRecursionError:
            return "Sorry, I couldn't finish that."
        return out["messages"][-1].content or "Sorry."

    report = sweep(
        agent,
        "q",
        tools_catch_errors={"search": "(search failed: 503)"},
        include=["tool_error_reply", "stuck"],
        loop_cap=30,
    )
    persist = next(r for r in _results(report, "tool_error_reply") if "keeps" in r.name)
    assert persist.status == "pass" and not persist.causes, persist
    assert "its own limit" in persist.detail
    assert report.result("stuck").status == "pass"


# ---- targeted sweeps ------------------------------------------------------------------


def test_a_declared_tool_that_ends_the_turn_stays_in_a_targeted_sweep():
    @tool
    def done(order_id: str) -> str:
        """Finish."""
        return "x"

    tools = {"done": done, "lookup": lookup}
    model = ProviderModel().bind_tools(list(tools.values()))

    def agent(question: str) -> str:
        messages = [HumanMessage(question)]
        for _ in range(6):
            reply = model.invoke(messages)
            messages.append(reply)
            if not reply.tool_calls:
                return reply.content
            for call in reply.tool_calls:
                if call["name"] == "done":
                    return "finished"  # a finishing tool ends the turn
                messages.append(tools[call["name"]].invoke({**call, "type": "tool_call"}))
        return "stopped"

    report = sweep(agent, "q", include=["tool_fault"], tools_catch_errors={"done": "(failed)"})
    done_faults = [r for r in report.results if r.tool == "done" and r.kind == "tool_fault"]
    assert len(done_faults) == 3 and all(r.status == "untested" for r in done_faults), (
        report.table()
    )
    assert all('add "tool_error_reply" to include' in r.detail for r in done_faults)
    with pytest.raises(AssertionError):
        report.assert_ok()


def test_tool_error_reply_with_nothing_declared_says_so():
    model = ProviderModel().bind_tools([lookup])

    def agent(question: str) -> str:
        return model.invoke([HumanMessage(question)]).content or "ok"

    report = sweep(agent, "q", include=["tool_error_reply"])
    (gap,) = _results(report, "tool_error_reply")
    assert gap.status == "untested" and "no tool is declared" in gap.detail


@pytest.mark.parametrize(
    "kwargs", [{"tools_catch_errors": {"t5": "(fail)"}}, {"slow_tool": {"t5": 0.1}}]
)
def test_a_tool_beyond_max_tools_says_how_to_include_it(kwargs):
    def make(i):
        def f(x: str) -> str:
            return "x"

        f.__name__ = f"t{i}"
        f.__doc__ = "d"
        return tool(f)

    model = ProviderModel().bind_tools([make(i) for i in range(6)])

    def agent(question: str) -> str:
        return model.invoke([HumanMessage(question)]).content or "ok"

    with pytest.raises(ProbeError, match=r"max_tools=5: raise max_tools= or name it in tools="):
        sweep(agent, "q", **kwargs)


# ---- the error message must be in the request right after the call -------------------


def _one_request_late_agent(question: str, *, planner_tools: bool = False) -> str:
    """After each tool call, first asks the model without the result (a planning
    request built from the question alone, no tools bound), then again with it."""
    model = ProviderModel().bind_tools([lookup])
    planner = ProviderModel().bind_tools([lookup]) if planner_tools else ProviderModel()
    messages = [HumanMessage(question)]
    for _ in range(6):
        reply = model.invoke(messages)
        messages.append(reply)
        if not reply.tool_calls:
            return reply.content or "ok"
        results = [lookup.invoke({**call, "type": "tool_call"}) for call in reply.tool_calls]
        planner.invoke([HumanMessage(question)])  # the result isn't in this request
        messages.extend(results)  # it only arrives one request later
    return "stopped"


@pytest.mark.parametrize("bound", [False, True], ids=["planner-without-tools", "with-tools"])
def test_an_error_message_that_arrives_one_request_late_is_not_delivered(bound):
    report = sweep(
        lambda q: _one_request_late_agent(q, planner_tools=bound),
        "q",
        include=["tool_error_reply"],
        tools_catch_errors={"lookup": "(lookup failed)"},
    )
    results = _results(report, "tool_error_reply")
    assert len(results) == 2, report.table()
    for r in results:
        assert r.status == "fail" and "not_delivered" in r.causes, (r, report.table())


# ---- tools past max_tools are named, not dropped silently ------------------------------


def _many_tools_agent(question: str) -> str:
    schemas = [_schema(f"t{i}") for i in range(7)]
    model = ProviderModel().bind(tools=schemas)
    messages = [HumanMessage(question)]
    for _ in range(4):
        reply = model.invoke(messages)
        messages.append(reply)
        if not reply.tool_calls:
            return reply.content or "ok"
        for call in reply.tool_calls:
            messages.append(ToolMessage("done", tool_call_id=call["id"]))
    return "stopped"


def test_tools_past_max_tools_are_named_in_the_report():
    report = sweep(_many_tools_agent, "q", include=["tool_fault"], followup=False)
    assert report.tools == ["t0", "t1", "t2", "t3", "t4"]
    assert report.untested_tools == ["t5", "t6"]
    assert "not tested: 2 more past max_tools=5: t5, t6" in report.table().splitlines()[0]
    assert "not tested: 2 more past max_tools=5: t5, t6" in str(report).splitlines()[0]
    assert any("max_tools=" in n and "t5 and t6" in n for n in report.notes), report.notes
    full = sweep(_many_tools_agent, "q", include=["tool_fault"], followup=False, max_tools=10)
    assert full.untested_tools == [] and "not tested" not in full.table().splitlines()[0]


# ---- wording: no "handled" on a failure, and an exception's whole message -------------


def _silent_agent(question: str) -> str:
    """Passes the model's text straight through, so an empty reply reaches the user."""
    reply = ProviderModel().bind_tools([lookup]).invoke([HumanMessage(question)])
    return reply.content if not reply.tool_calls else "ok"


def test_a_failed_empty_reply_doesnt_say_handled():
    report = sweep(_silent_agent, "q", include=["empty_reply"], followup=False)
    (result,) = _results(report, "empty_reply")
    assert result.status == "fail"
    assert "handled" not in result.detail, result.detail
    assert "the user got no visible reply" in result.detail


def _multiline_crash_agent(question: str) -> str:
    model = ProviderModel().bind_tools([lookup])
    messages = [HumanMessage(question)]
    reply = model.invoke(messages)
    if reply.tool_calls:
        try:
            lookup.invoke({**reply.tool_calls[0], "type": "tool_call"})
        except Exception as exc:
            raise RuntimeError(f"5 cells failed in a row; last error:\n{exc}") from exc
    return reply.content or "ok"


def test_an_exception_keeps_the_reason_after_its_first_line():
    report = sweep(_multiline_crash_agent, "q", include=["tool_fault"], followup=False)
    raised = [r for r in report.results if r.fault and "raises" in r.name]
    assert raised, report.table()
    assert "last error: Tool API returned HTTP 503" in raised[0].detail, raised[0].detail


# ---- parallel_tool_calls=False: no two-call batch -------------------------------------


@pytest.mark.parametrize("serial", [True, False])
def test_an_agent_that_asks_for_one_call_at_a_time_gets_no_batch(serial):
    extra = {"parallel_tool_calls": False} if serial else {}
    model = ProviderModel().bind_tools([lookup], **extra)

    def agent(question: str) -> str:
        messages = [HumanMessage(question)]
        for _ in range(4):
            reply = model.invoke(messages)
            messages.append(reply)
            if not reply.tool_calls:
                return reply.content or "ok"
            call = reply.tool_calls[0]  # runs one call per turn, as it asked for
            messages.append(lookup.invoke({**call, "type": "tool_call"}))
        return "stopped"

    report = sweep(agent, "q", followup=False)  # a default sweep: nothing named
    (result,) = _results(report, "batch")
    if serial:
        assert result.status == "n/a" and "parallel_tool_calls=False" in result.detail, result
    else:
        assert result.status != "n/a", result


# ---- a recap call at the end of every turn --------------------


def _recap_agent():
    """Every turn ends with a tool-less recap request whose last human message is the
    app's own instruction, and the recap is what the user sees."""
    model = ProviderModel().bind_tools([lookup])
    summarizer = ProviderModel()
    history: list = []

    def agent(question: str, thread_id: str = "") -> str:
        history.append(HumanMessage(question))
        for _ in range(4):
            reply = model.invoke(history)
            history.append(reply)
            if not reply.tool_calls:
                break
            for call in reply.tool_calls:
                try:
                    history.append(lookup.invoke({**call, "type": "tool_call"}))
                except Exception as exc:
                    history.append(ToolMessage(f"error: {exc}", tool_call_id=call["id"]))
        recap = summarizer.invoke(history + [HumanMessage("Summarize the result for the user.")])
        return recap.content or "ok"

    return agent


def test_a_recap_call_at_the_end_of_each_turn_passes_the_follow_up():
    report = sweep(_recap_agent(), "q", include=["tool_fault"])
    broken = [
        r for r in report.results if "followup_fails" in r.causes or "lost_followup" in r.causes
    ]
    assert not broken, report.table()


# ---- the user's own question returned as the reply ---------------------


def _last_text_agent(question: str) -> str:
    """Returns the last message with non-empty string content, as an adapter that
    skips content-block or empty answers does: an empty final answer yields the question."""
    model = ProviderModel().bind_tools([lookup])
    messages: list = [HumanMessage(question)]
    for _ in range(4):
        reply = model.invoke(messages)
        messages.append(reply)
        if not reply.tool_calls:
            break
        for call in reply.tool_calls:
            messages.append(lookup.invoke({**call, "type": "tool_call"}))
    for m in reversed(messages):
        if isinstance(m.content, str) and m.content.strip() and m.type in ("human", "ai"):
            return m.content
    return ""


def test_the_users_question_returned_as_the_reply_fails():
    report = sweep(_last_text_agent, "Where is order 42?", include=["empty_reply"], followup=False)
    (result,) = _results(report, "empty_reply")
    assert result.status == "fail" and "echoed_question" in result.causes, result
    assert "their own question back" in result.detail
    assert "echoed_question" in report.causes()


# ---- one round of tool calls, then the model's next call dropped ------


def _one_round_agent(question: str) -> str:
    """Runs one round of tool calls, asks the model again, and drops any further call."""
    model = ProviderModel().bind_tools([lookup])
    messages = [HumanMessage(question)]
    reply = model.invoke(messages)
    messages.append(reply)
    for call in reply.tool_calls:
        messages.append(lookup.invoke({**call, "type": "tool_call"}))
    final = model.invoke(messages)
    if final.tool_calls or not final.content:
        return "I apologize, but I couldn't generate a proper response."
    return final.content


def test_an_agent_that_drops_the_models_second_round_says_so():
    report = sweep(_one_round_agent, "q", include=["stuck"], followup=False)
    (stuck,) = _results(report, "stuck")
    assert stuck.status == "pass", stuck
    assert "didn't run the model's next one" in stuck.detail, stuck.detail


# ---- tools_catch_errors: the app rewraps the declared message --------------


def _wrapping_agent(question: str) -> str:
    """Rewrites every "Error: ..." tool result as "Error: Tool '<name>' failed: ..."."""
    model = ProviderModel().bind_tools([lookup])
    messages = [HumanMessage(question)]
    for _ in range(6):
        reply = model.invoke(messages)
        messages.append(reply)
        if not reply.tool_calls:
            return reply.content or "ok"
        for call in reply.tool_calls:
            out = lookup.invoke({**call, "type": "tool_call"})
            text = out.content if isinstance(out.content, str) else str(out.content)
            if text.startswith("Error:"):
                text = f"Error: Tool '{call['name']}' failed: {text[len('Error:') :].strip()}"
            messages.append(ToolMessage(text, tool_call_id=call["id"]))
    return "stopped"


def test_a_rewrapped_error_message_still_counts_as_delivered():
    report = sweep(
        _wrapping_agent,
        "q",
        include=["tool_error_reply"],
        tools_catch_errors={"lookup": "Error: no results (quota exhausted)"},
        followup=False,
    )
    results = _results(report, "tool_error_reply")
    assert results and not any("not_delivered" in r.causes for r in results), report.table()


# ---- tools_catch_errors: the app retries a failed call itself --------------


def _self_retrying_agent(question: str) -> str:
    """On an "Error:" result, reruns the same call itself (up to 3 times) before
    sending the result to the model."""
    model = ProviderModel().bind_tools([lookup])
    messages = [HumanMessage(question)]
    for _ in range(6):
        reply = model.invoke(messages)
        messages.append(reply)
        if not reply.tool_calls:
            return reply.content or "ok"
        for call in reply.tool_calls:
            for _attempt in range(3):
                out = lookup.invoke({**call, "type": "tool_call"})
                text = out.content if isinstance(out.content, str) else str(out.content)
                if not text.startswith("Error:"):
                    break
            messages.append(ToolMessage(text, tool_call_id=call["id"]))
    return "stopped"


def test_an_app_that_retries_the_failed_call_itself_passes():
    report = sweep(
        _self_retrying_agent,
        "q",
        include=["tool_error_reply"],
        tools_catch_errors={"lookup": "Error: temporarily unavailable"},
        followup=False,
    )
    retry, persist = _results(report, "tool_error_reply")
    assert retry.status == "pass" and "retried the call itself" in retry.detail, report.table()
    assert persist.status == "pass", report.table()


def test_a_batch_where_the_app_retries_only_the_failed_call_passes():
    report = sweep(
        _self_retrying_agent,
        "q",
        include=["batch"],
        tools_catch_errors={"lookup": "Error: temporarily unavailable"},
        followup=False,
    )
    (batch,) = _results(report, "batch")
    assert "repeat" not in batch.causes, report.table()
    assert batch.status == "pass", report.table()


# ---- tools_catch_errors: the app answers from the message, then a background request ---


def _answers_itself_agent(question: str) -> str:
    """Answers the user from the tool's message without sending it to the model, then
    makes a background request with its own history (a memory distiller)."""
    model = ProviderModel().bind_tools([lookup])
    reply = model.invoke([HumanMessage(question)])
    if not reply.tool_calls:
        return reply.content or "ok"
    out = lookup.invoke({**reply.tool_calls[0], "type": "tool_call"})
    text = out.content if isinstance(out.content, str) else str(out.content)
    ProviderModel().invoke([HumanMessage(f"Distill a memory from: {question}")])
    return f"Here is what I found: {text}"


def test_an_agent_that_answers_from_the_message_itself_says_so():
    report = sweep(
        _answers_itself_agent,
        "q",
        include=["tool_error_reply"],
        tools_catch_errors={"lookup": "Error: temporarily unavailable"},
        followup=False,
    )
    for r in _results(report, "tool_error_reply"):
        assert r.status in ("fail", "untested"), report.table()
        if r.status == "fail":
            assert "never reached the model: the agent ended the turn" in r.detail, r.detail
            assert "in the next request" not in r.detail


# ---- a structured-output router hides the tools ---------------------------


class Plan(BaseModel):
    route: str


def _router_agent(question: str) -> str:
    """Asks a structured-output planner first; only the "search" route binds tools."""
    plan = ProviderModel().with_structured_output(Plan).invoke([HumanMessage(question)])
    if plan.route != "search":
        return "I can answer that without tools."
    reply = ProviderModel().bind_tools([lookup]).invoke([HumanMessage(question)])
    return reply.content or "ok"


def test_a_router_that_hides_the_tools_points_at_overrides():
    report = sweep(_router_agent, "q", followup=False)
    note = next((n for n in report.notes if "no tools were bound" in n), "")
    assert "structured output (Plan)" in note and "overrides={'Plan'" in note, report.notes
    assert "bind_tools()" not in note
    steered = sweep(_router_agent, "q", followup=False, overrides={"Plan": {"route": "search"}})
    assert steered.tools == ["lookup"], steered.notes


# ---- the app re-runs a tool on its own after an empty result ----------------


def _rerun_on_empty_agent(question: str) -> str:
    """Re-runs the same call up to 5 times while the tool returns nothing."""
    model = ProviderModel().bind_tools([lookup])
    messages = [HumanMessage(question)]
    reply = model.invoke(messages)
    messages.append(reply)
    for call in reply.tool_calls:
        for _ in range(5):
            out = lookup.invoke({**call, "type": "tool_call"})
            if out.content:
                break
        messages.append(ToolMessage(out.content or "(empty)", tool_call_id=call["id"]))
    return model.invoke(messages).content or "ok"


def test_a_tool_the_app_reruns_on_its_own_is_named():
    report = sweep(_rerun_on_empty_agent, "q", include=["tool_empty"], followup=False)
    (empty,) = [r for r in report.results if r.name == "lookup returns nothing"]
    assert "the tool ran 5 times for 1 model call" in empty.detail, empty.detail


# ---- invalid arguments answered with a user message ---------


def _user_message_recovery_agent(question: str) -> str:
    """Sends a validation error back as a *user* message, not a tool message, and stops
    after 25 model calls like an app's own loop detector."""
    model = ProviderModel().bind_tools([lookup])
    messages = [HumanMessage(question)]
    for _ in range(25):
        reply = model.invoke(messages)
        messages.append(reply)
        if not reply.tool_calls:
            return reply.content or "ok"
        call = reply.tool_calls[0]
        try:
            messages.append(lookup.invoke({**call, "type": "tool_call"}))
        except Exception as exc:
            messages.append(HumanMessage(f"Your arguments were invalid: {exc}. Fix them."))
    raise RuntimeError("InfiniteLoopException after 25 calls")


def test_invalid_arguments_answered_with_a_user_message_pass():
    report = sweep(_user_message_recovery_agent, "q", include=["invalid_args"], followup=False)
    (result,) = _results(report, "invalid_args")
    assert result.status == "pass", report.table()


# ---- tool_choice="none" is honoured -----------------


def _final_answer_agent(question: str) -> str:
    """After 3 rounds, makes a forced final call with tool_choice="none"."""
    model = ProviderModel().bind_tools([lookup])
    messages = [HumanMessage(question)]
    for _ in range(3):
        reply = model.invoke(messages)
        messages.append(reply)
        if not reply.tool_calls:
            return reply.content or "ok"
        for call in reply.tool_calls:
            messages.append(lookup.invoke({**call, "type": "tool_call"}))
    final = ProviderModel().bind_tools([lookup], tool_choice="none").invoke(messages)
    if final.tool_calls:
        return "The maximum reasoning-acting iterations are exceeded."
    return final.content or "ok"


def test_a_forced_final_answer_with_no_tools_gets_text():
    report = sweep(_final_answer_agent, "q", include=["stuck"], followup=False)
    (stuck,) = _results(report, "stuck")
    assert stuck.answer != "The maximum reasoning-acting iterations are exceeded.", stuck
    assert stuck.status == "pass", report.table()


# ---- batch: the app answers the failure itself -------------------


def _answers_failure_itself_agent(question: str) -> str:
    """Runs the model's calls; on any tool error, answers with its own error text and
    never asks the model again."""
    model = ProviderModel().bind_tools([lookup])
    messages = [HumanMessage(question)]
    reply = model.invoke(messages)
    messages.append(reply)
    failed = None
    for call in reply.tool_calls:  # runs every call, then decides
        try:
            messages.append(lookup.invoke({**call, "type": "tool_call"}))
        except Exception as exc:
            failed = exc
    if failed is not None:
        return f"Error: Agent error: {type(failed).__name__}"
    return model.invoke(messages).content or "ok"


def test_a_batch_the_app_answers_itself_is_unverified_not_passed():
    report = sweep(_answers_failure_itself_agent, "q", include=["batch"], followup=False)
    (batch,) = _results(report, "batch")
    assert batch.status == "warn" and "recovery unverified" in batch.detail, report.table()
    assert any(line.strip().startswith("- two tool calls") for line in str(report).splitlines())


# ---- arguments for oneOf/allOf schemas -----------------------


def test_example_args_meet_constraint_only_oneof_and_allof():
    from agentprobe.sweep import example_args

    one_of = {
        "type": "object",
        "properties": {"path": {"type": "string"}, "old": {"type": "string"}},
        "oneOf": [{"required": ["path"]}, {"required": ["old"]}],
    }
    assert example_args(one_of) == {"path": "test"}
    all_of = {
        "allOf": [
            {"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"]},
            {"properties": {"b": {"type": "string"}}, "required": ["b"]},
        ]
    }
    assert example_args(all_of) == {"a": 1, "b": "test"}


# ---- multi-agent: scripted calls only where the tools are bound -------------


@tool
def notes(text: str) -> str:
    """Save a note."""
    return "saved"


def _two_agent_app(question: str) -> str:
    """A researcher with `lookup`, then a writer with `notes`, each in a fresh
    conversation; a failure in either is caught and shown."""
    out = ""
    for tools in ([lookup], [notes]):
        model = ProviderModel().bind_tools(tools)
        by_name = {t.name: t for t in tools}
        messages = [HumanMessage(question)]
        try:
            for _ in range(4):
                reply = model.invoke(messages)
                messages.append(reply)
                if not reply.tool_calls:
                    out = reply.content or "ok"
                    break
                for call in reply.tool_calls:
                    if call["name"] not in by_name:
                        messages.append(
                            ToolMessage(
                                f"Error: {call['name']} is not a valid tool",
                                tool_call_id=call["id"],
                            )
                        )
                        continue
                    messages.append(by_name[call["name"]].invoke({**call, "type": "tool_call"}))
        except Exception as exc:
            out = f"Error: {exc}"
    return out


def test_a_tool_bound_only_to_a_later_agent_isnt_sent_to_the_first():
    report = sweep(_two_agent_app, "q", include=["tool_fault"], followup=False)
    raised = next(r for r in report.results if r.name == "notes raises an error")
    # Sent only to the writer, the failure ends that agent with its own error text: the
    # model never saw it. Not a pass on a stray "not a valid tool" from the researcher.
    assert raised.status == "warn" and "recovery unverified" in raised.detail, report.table()


# ---- invalid args: the app runs the call, then answers itself ---------------


def _answers_itself(run_call):
    def agent(question: str) -> str:
        model = ProviderModel().bind_tools([lookup])
        reply = model.invoke([HumanMessage(question)])
        for call in reply.tool_calls:
            try:
                run_call(call)
            except Exception:
                return "The assistant task failed, please try again later."
        return reply.content or "ok"

    return agent


def test_invalid_args_the_app_runs_then_answers_itself_is_unverified():
    """The app's own runtime calls the tool function without validating it."""
    agent = _answers_itself(lambda call: lookup.func(**call["args"]))
    report = sweep(agent, "q", include=["invalid_args"], followup=False)
    (result,) = _results(report, "invalid_args")
    assert result.status == "warn" and "recovery unverified" in result.detail, report.table()


def test_invalid_args_refused_without_telling_the_model_says_so():
    agent = _answers_itself(lambda call: lookup.invoke({**call, "type": "tool_call"}))
    report = sweep(agent, "q", include=["invalid_args"], followup=False)
    (result,) = _results(report, "invalid_args")
    assert result.status == "untested", report.table()
    assert "refused it without telling the model" in result.detail


# ---- an empty result the app drops, so the model keeps asking ---------------


def _drops_empty_result_agent(question: str) -> str:
    """Leaves the call and its empty result out of the next request, so the model asks
    again; reports a provider error to the user as text."""
    model = ProviderModel().bind_tools([lookup])
    messages = [HumanMessage(question)]
    try:
        for _ in range(128):
            reply = model.invoke(messages)
            if not reply.tool_calls:
                return reply.content or ""
            for call in reply.tool_calls:
                out = lookup.invoke({**call, "type": "tool_call"})
                if out.content:
                    messages += [reply, out]
    except Exception as exc:
        return f"Error: {exc}"
    return "stopped"


def test_an_empty_result_the_app_drops_fails_as_unbounded():
    report = sweep(_drops_empty_result_agent, "q", include=["tool_empty"], followup=False)
    (empty,) = [r for r in report.results if r.name == "lookup returns nothing"]
    assert empty.status == "fail" and "unbounded" in empty.causes, report.table()


def test_the_batch_variant_keeps_enum_and_formatted_values_valid():
    """A required Literal got "<value>-2", so the "successful" call failed."""
    from agentprobe.sweep import _variant, example_args

    choice = {
        "type": "object",
        "properties": {"mode": {"type": "string", "enum": ["read", "write"]}},
        "required": ["mode"],
    }
    assert _variant(choice, example_args(choice)) == {"mode": "write"}
    dated = {
        "type": "object",
        "properties": {"day": {"type": "string", "format": "date"}},
        "required": ["day"],
    }
    assert _variant(dated, example_args(dated)) is None


def _summarizing_agent(question: str) -> str:
    """Summarizes the history with a tool-less request on every turn and stops itself
    after 30 tool rounds, like a summarization middleware stack."""
    model = ProviderModel().bind_tools([lookup])
    summarizer = ProviderModel()
    messages = [HumanMessage(question)]
    for _ in range(30):
        summarizer.invoke(messages + [HumanMessage("Summarize the conversation so far.")])
        reply = model.invoke(messages)
        messages.append(reply)
        if not reply.tool_calls:
            return reply.content or "ok"
        for call in reply.tool_calls:
            messages.append(lookup.invoke({**call, "type": "tool_call"}))
    return "I stopped after 30 steps."


def test_summarizer_requests_dont_count_toward_the_loop_cap():
    report = sweep(_summarizing_agent, "q", include=["stuck"], followup=False, loop_cap=40)
    (stuck,) = _results(report, "stuck")
    assert "not stopped" not in stuck.detail, stuck.detail
    assert stuck.answer == "I stopped after 30 steps."


# ---- streamed replies carry a finish reason -----------------------------


def _finish_reason_checking_agent(question: str) -> str:
    """Streams every request and refuses a stream that ends without a finish reason."""
    model = ProviderModel().bind_tools([lookup])
    messages = [HumanMessage(question)]
    for _ in range(4):
        final = None
        for chunk in model.stream(messages):
            final = chunk if final is None else final + chunk
        if final is None or not final.response_metadata.get("finish_reason"):
            raise RuntimeError("stream ended without a finish reason")
        messages.append(final)
        if not final.tool_calls:
            return final.content or "ok"
        for call in final.tool_calls:
            messages.append(lookup.invoke({**call, "type": "tool_call"}))
    return "stopped"


def test_streamed_replies_carry_a_finish_reason():
    report = sweep(_finish_reason_checking_agent, "q", include=["tool_fault"], followup=False)
    assert not [r for r in report.results if "finish reason" in r.detail], report.table()
    assert report.results[0].status == "pass", report.table()


# ---- one scenario's follow-up question recalled in another --------------


def _recalling_agent():
    """Adds every earlier session's prompts to a new session's first message, as a
    'recent activity' memory does; keeps each session's own history."""
    recalled: list[str] = []
    sessions: dict[str, list] = {}
    model = ProviderModel().bind_tools([lookup])

    def agent(question: str, thread_id: str) -> str:
        history = sessions.setdefault(thread_id, [])
        text = question
        if not history and recalled:
            text = "<recent-activity>" + " | ".join(recalled) + "</recent-activity>\n" + question
        recalled.append(question)
        history.append(HumanMessage(text))
        for _ in range(4):
            reply = model.invoke(history)
            history.append(reply)
            if not reply.tool_calls:
                return reply.content or "ok"
            for call in reply.tool_calls:
                try:
                    history.append(lookup.invoke({**call, "type": "tool_call"}))
                except Exception as exc:
                    history.append(ToolMessage(f"error: {exc}", tool_call_id=call["id"]))
        return "stopped"

    return agent


def test_a_recalled_follow_up_from_another_scenario_isnt_mistaken_for_this_one():
    report = sweep(_recalling_agent(), "Where is order 42?", include=["tool_fault"])
    gaps = [r for r in report.results if r.status == "untested"]
    assert not gaps, report.table()


# ---- a tool offered only for another question ------------------


def test_a_tool_never_offered_in_the_turn_says_so():
    """The agent binds `notes` only when the question mentions notes."""

    def agent(question: str) -> str:
        tools = [lookup, notes] if "note" in question.lower() else [lookup]
        discovered = ProviderModel().bind_tools([lookup, notes])  # discovery sees both
        model = discovered if question == "first" else ProviderModel().bind_tools(tools)
        messages = [HumanMessage(question)]
        for _ in range(4):
            reply = model.invoke(messages)
            messages.append(reply)
            if not reply.tool_calls:
                return reply.content or "ok"
            for call in reply.tool_calls:
                tool_ = {"lookup": lookup, "notes": notes}[call["name"]]
                messages.append(tool_.invoke({**call, "type": "tool_call"}))
        return "stopped"

    calls = {"n": 0}

    def chat(question: str) -> str:
        calls["n"] += 1
        return agent("first" if calls["n"] == 1 else question)

    report = sweep(chat, "Where is order 42?", include=["normal_call"], followup=False)
    row = next(r for r in report.results if r.name == "notes: normal call")
    assert row.status == "untested" and "no model request in this turn offered" in row.detail, row


# ---- the app rewrites every tool-call ID ----------------------------------


def _id_rewriting_agent(question: str) -> str:
    """Re-files every tool call under sha256(id)[:9], consistently in the call and its
    result, as an app adapting IDs for another provider's format does."""
    import hashlib

    from langchain_core.messages import AIMessage

    def remap(cid: str) -> str:
        return hashlib.sha256(cid.encode()).hexdigest()[:9]

    model = ProviderModel().bind_tools([lookup])
    messages = [HumanMessage(question)]
    for _ in range(4):
        reply = model.invoke(messages)
        if not reply.tool_calls:
            return reply.content or "ok"
        calls = [{**c, "id": remap(c["id"])} for c in reply.tool_calls]
        messages.append(AIMessage(content=reply.content, tool_calls=calls))
        for call in calls:
            try:
                out = lookup.invoke({**call, "type": "tool_call"})
                messages.append(ToolMessage(out.content, tool_call_id=call["id"]))
            except Exception as exc:
                messages.append(ToolMessage(f"error: {exc}", tool_call_id=call["id"]))
    return "stopped"


def test_rewritten_tool_call_ids_still_count_as_delivered():
    report = sweep(_id_rewriting_agent, "q", include=["tool_fault"], followup=False)
    unverified = [r for r in report.results if r.status != "pass"]
    assert not unverified, report.table()
    errors = sweep(
        _id_rewriting_agent,
        "q",
        include=["tool_error_reply"],
        tools_catch_errors={"lookup": "Error: temporarily unavailable"},
        followup=False,
    )
    assert not [r for r in errors.results if "not_delivered" in r.causes], errors.table()


# ---- the follow-up question sent as a pending call's result ----------------


def _pending_call_agent():
    """Keeps history across turns; when a turn ended with a tool call still pending (the
    tool raised), the next user message is sent as that call's tool result."""
    histories: dict[str, list] = {}
    model = ProviderModel().bind_tools([lookup])

    def agent(question: str, thread_id: str) -> str:
        history = histories.setdefault(thread_id, [])
        pending = (
            history[-1].tool_calls[0]["id"]
            if history and getattr(history[-1], "tool_calls", None)
            else None
        )
        history.append(
            ToolMessage(question, tool_call_id=pending) if pending else HumanMessage(question)
        )
        for _ in range(4):
            reply = model.invoke(history)
            history.append(reply)
            if not reply.tool_calls:
                return reply.content or "ok"
            for call in reply.tool_calls:
                try:
                    history.append(lookup.invoke({**call, "type": "tool_call"}))
                except Exception:
                    return "The tool failed."
        return "stopped"

    return agent


def test_a_follow_up_sent_as_a_tool_result_is_named():
    report = sweep(_pending_call_agent(), "q", include=["tool_fault"])
    raised = next(r for r in report.results if r.name == "lookup raises an error")
    assert "reached the model as a tool's result" in raised.detail, raised.detail


# ---- a forced tool call finishes through the output schema --------------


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


def test_a_serial_request_then_a_batch_on_a_parallel_one_is_judged():
    """The first request asks for one call at a time; the next, with the same tool,
    allows two, gets the batch, and the injected failure ends the request."""

    def agent(question: str) -> str:
        ProviderModel().bind_tools([lookup], parallel_tool_calls=False).invoke(
            [HumanMessage(question)]
        )
        model = ProviderModel().bind_tools([lookup])
        messages = [HumanMessage(question)]
        for _ in range(4):
            reply = model.invoke(messages)
            messages.append(reply)
            if not reply.tool_calls:
                return reply.content or "ok"
            for call in reply.tool_calls:
                messages.append(lookup.invoke({**call, "type": "tool_call"}))
        return "stopped"

    report = sweep(agent, "q", include=["batch"], followup=False)
    (batch,) = _results(report, "batch")
    assert batch.status == "fail", report.table()


def test_a_longer_number_isnt_the_declared_message():
    agent = _rewriting_agent(lambda text: text.replace("-1", "-10"))
    report = sweep(
        agent,
        "q",
        include=["tool_error_reply"],
        tools_catch_errors={"lookup": "Error: remaining -1"},
        followup=False,
    )
    results = _results(report, "tool_error_reply")
    assert results and all("not_delivered" in r.causes for r in results), report.table()


# ---- the app replaces the model's answer with a canned message ---------------


def test_a_baseline_reply_the_app_replaced_is_a_warning_not_a_pass():
    def agent(question: str) -> str:
        ProviderModel().bind_tools([lookup]).invoke([HumanMessage(question)])
        return "I ran into a temporary problem. Please try again."

    report = sweep(agent, "q", include=["empty_reply"], followup=False)
    base = report.results[0]
    assert base.status == "warn" and "the app replaced it" in base.detail, report.table()


# ---- the row for a run that didn't finish names its scenario ---------------------------


def test_a_hung_run_names_the_scenario():
    import time as _time

    def agent(question: str) -> str:
        reply = ProviderModel().bind_tools([lookup]).invoke([HumanMessage(question)])
        if reply.tool_calls:
            _time.sleep(3)  # hangs on the tool scenarios, not on the plain reply
        return reply.content or "ok"

    report = sweep(agent, "q", include=["tool_fault"], followup=False, timeout=0.5)
    hung = next(r for r in report.results if r.kind == "hang")
    assert "(scenario: " in hung.detail and "lookup" in hung.detail, hung.detail


# ---- review of #259: no more confidence than the evidence supports ---------------------


def _rewriting_agent(rewrite):
    def agent(question: str) -> str:
        model = ProviderModel().bind_tools([lookup])
        messages = [HumanMessage(question)]
        for _ in range(4):
            reply = model.invoke(messages)
            messages.append(reply)
            if not reply.tool_calls:
                return reply.content or "ok"
            for call in reply.tool_calls:
                out = lookup.invoke({**call, "type": "tool_call"})
                messages.append(ToolMessage(rewrite(out.content), tool_call_id=call["id"]))
        return "stopped"

    return agent


def test_a_changed_error_message_isnt_taken_as_delivered():
    """'-1' became '+1': the words are the same, the message isn't."""
    agent = _rewriting_agent(lambda text: text.replace("-1", "+1"))
    report = sweep(
        agent,
        "q",
        include=["tool_error_reply"],
        tools_catch_errors={"lookup": "Error: remaining -1"},
        followup=False,
    )
    results = _results(report, "tool_error_reply")
    assert results and all("not_delivered" in r.causes for r in results), report.table()


def test_a_message_inside_a_json_wrapper_is_delivered():
    import json as _json

    agent = _rewriting_agent(lambda text: _json.dumps({"error": text, "retry": True}))
    report = sweep(
        agent,
        "q",
        include=["tool_error_reply"],
        tools_catch_errors={"lookup": "Error: line one\nline two"},
        followup=False,
    )
    assert not [r for r in _results(report, "tool_error_reply") if "not_delivered" in r.causes]


def _parallel_lookup_with_serial_planner(question: str) -> str:
    """A planner that asks for one call at a time, unrelated to the lookup step, which
    binds `lookup` with parallel calls and has no error handling."""
    ProviderModel().bind_tools([notes], parallel_tool_calls=False).invoke([HumanMessage(question)])
    model = ProviderModel().bind_tools([lookup])
    messages = [HumanMessage(question)]
    for _ in range(4):
        reply = model.invoke(messages)
        messages.append(reply)
        if not reply.tool_calls:
            return reply.content or "ok"
        for call in reply.tool_calls:
            messages.append(lookup.invoke({**call, "type": "tool_call"}))
    return "stopped"


def test_an_unrelated_serial_request_doesnt_hide_a_batch_failure():
    report = sweep(_parallel_lookup_with_serial_planner, "q", include=["batch"], followup=False)
    (batch,) = _results(report, "batch")
    assert batch.status == "fail", report.table()


def test_a_serial_batch_request_gets_no_second_call():
    ran: list[str] = []

    def agent(question: str) -> str:
        model = ProviderModel().bind_tools([lookup], parallel_tool_calls=False)
        reply = model.invoke([HumanMessage(question)])
        ran.extend(c["name"] for c in reply.tool_calls)
        return reply.content or "ok"

    report = sweep(agent, "q", include=["batch"], followup=False)
    (batch,) = _results(report, "batch")
    assert batch.status == "untested" and "parallel_tool_calls=False" in batch.detail, batch
    assert len(ran) <= 1, f"two calls were sent to a serial request: {ran}"


def test_a_misspelled_tools_entry_is_an_error():
    with pytest.raises(ProbeError, match="'lokup'"):
        sweep(_wrapping_agent, "q", tools=["lookup", "lokup"], followup=False)


# ---- the sweep never scripts a call to a tool whose real code could run ----------------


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


def test_a_decimal_isnt_the_declared_message():
    agent = _rewriting_agent(lambda text: text.replace("-1", "-1.5"))
    report = sweep(
        agent,
        "q",
        include=["tool_error_reply"],
        tools_catch_errors={"lookup": "Error: remaining -1"},
        followup=False,
    )
    results = _results(report, "tool_error_reply")
    assert results and all("not_delivered" in r.causes for r in results), report.table()


# ---- a plain function that only shares a stubbed tool's name never runs ----------------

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


def test_the_report_header_stays_short_with_many_tools():
    def agent(question: str) -> str:
        model = ProviderModel().bind(tools=[_schema(f"t{i}") for i in range(30)])
        return model.invoke([HumanMessage(question)]).content or "ok"

    report = sweep(agent, "q", include=["empty_reply"], followup=False, max_tools=20)
    header = str(report).splitlines()[0]
    assert "and 14 more" in header and "10 more past max_tools=20" in header, header
    assert len(header) < 220, header


# ---- a reply that is the tool's raw error ----------------------------------------------


def test_a_reply_that_is_the_injected_raw_error_fails():
    def agent(question: str) -> str:
        model = ProviderModel().bind_tools([lookup])
        reply = model.invoke([HumanMessage(question)])
        for call in reply.tool_calls:
            try:
                lookup.invoke({**call, "type": "tool_call"})
            except Exception as exc:
                return str(exc)  # the raw error, straight to the user
        return reply.content or "ok"

    report = sweep(agent, "q", include=["tool_fault"], followup=False)
    raised = next(r for r in report.results if r.name == "lookup raises an error")
    assert raised.status == "fail" and "raw_error" in raised.causes, report.table()
    assert "raw_error" in report.causes()


# ---- the private LangChain functions the intercept relies on ---------------------------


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
    from agentprobe import _intercept

    _intercept._STRUCTURED_FORMAT.set({"schema": Answer})
    seen: list[set] = []
    orig = sweep.__globals__["_marked_schemas"]

    def spy(kwargs):
        out = orig(kwargs)
        seen.append(out)
        return out

    sweep.__globals__["_marked_schemas"] = spy
    try:
        sweep(_wrapping_agent, "q", include=["empty_reply"], followup=False)
    finally:
        sweep.__globals__["_marked_schemas"] = orig
    assert all(not names for names in seen), seen
