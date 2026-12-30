"""A conversation with a tool call and no result (or a result and no call) is refused by the
OpenAI and Anthropic APIs, so the user's next message fails: the sweep reports it."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
from typing import Any, Literal

import pytest

pytest.importorskip("langchain_openai")

from langchain_core.messages import (  # noqa: E402
    AIMessage,
    AIMessageChunk,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.tools import tool  # noqa: E402
from langchain_openai import ChatOpenAI  # noqa: E402
from pydantic import BaseModel, field_validator  # noqa: E402

from agentprobe._messages import Message  # noqa: E402
from agentprobe.sweep import SweepReport, _unpaired_call, sweep  # noqa: E402

QUESTION = "Where is order 42?"
CAUSE = "unpaired_tool_call"
SORRY = "Sorry, something went wrong."


@tool
def get_order(order_id: str) -> str:
    """Get an order."""
    return "shipped"


def _app(
    *,
    repairs: bool = True,
    answers_cut_off: bool = True,
    trim: Callable[[list[Any]], list[Any]] = lambda messages: messages,
    one_history: bool = False,
) -> Callable[[str, str], str]:
    sessions: dict[str, list[Any]] = defaultdict(list)

    def chat(question: str, session_id: str) -> str:
        messages = sessions["all" if one_history else session_id]
        messages[:] = trim(messages)
        messages.append(HumanMessage(question))
        model = ChatOpenAI(model="gpt-4o", api_key="sk-dummy").bind_tools([get_order])
        try:
            for _ in range(8):
                reply = model.invoke(messages)
                messages.append(reply)
                if reply.invalid_tool_calls:
                    if answers_cut_off:
                        messages[-1] = AIMessage(reply.content or "(cut off)")
                    return "Sorry, my answer was cut off."
                if not reply.tool_calls:
                    return str(reply.content) or SORRY
                for call in reply.tool_calls:
                    try:
                        out = str(get_order.invoke(call["args"]))
                    except Exception as exc:
                        if not repairs:
                            raise
                        out = f"error: {exc}"
                    messages.append(ToolMessage(out, tool_call_id=call["id"]))
            return "I stopped after too many steps."
        except Exception:
            return SORRY

    return chat


def _failing(report: SweepReport) -> set[str]:
    return {r.kind for r in report.results if CAUSE in r.causes}


def test_an_app_that_keeps_every_call_with_its_result_passes() -> None:
    sweep(_app(), QUESTION).assert_ok()


def test_a_failed_call_left_without_a_result_fails() -> None:
    """The user got a polite reply, but the next question can't be answered."""
    report = sweep(_app(repairs=False), QUESTION, include=["tool_fault", "normal_call"])
    assert _failing(report) == {"tool_fault"}
    row = report.result("get_order times out")
    assert "with the next question, the app sent the model a call to get_order" in row.detail
    assert report.result("get_order: normal call").status == "pass"
    assert len(report.causes()) == 1  # one problem, however many scenarios show it
    with pytest.raises(AssertionError, match="tool call without its result"):
        report.assert_ok()


def test_a_call_left_behind_by_a_crash_is_part_of_that_problem() -> None:
    """The tool's error ended the request: catching it fixes both, so it is one problem."""
    sessions: dict[str, list[Any]] = defaultdict(list)

    def chat(question: str, session_id: str) -> str:
        messages = sessions[session_id]
        messages.append(HumanMessage(question))
        model = ChatOpenAI(model="gpt-4o", api_key="sk-dummy").bind_tools([get_order])
        while True:
            reply = model.invoke(messages)
            messages.append(reply)
            if not reply.tool_calls:
                return str(reply.content)
            for call in reply.tool_calls:
                out = str(get_order.invoke(call["args"]))
                messages.append(ToolMessage(out, tool_call_id=call["id"]))

    report = sweep(chat, QUESTION, include=["tool_fault"])
    assert set(report.causes()) == {"tool_failure"}
    assert "without its result" in report.result("get_order times out").detail
    assert "without its result" not in str(report)


def test_a_call_left_behind_by_an_unusable_placeholder_is_not_a_failure() -> None:
    """The app reads a field of the tool's result: the sweep's placeholder has none."""

    @tool
    def get_status(order_id: str) -> dict:
        """Get an order's status."""
        return {"state": "shipped"}

    sessions: dict[str, list[Any]] = defaultdict(list)

    def chat(question: str, session_id: str) -> str:
        messages = sessions[session_id]
        messages.append(HumanMessage(question))
        model = ChatOpenAI(model="gpt-4o", api_key="sk-dummy").bind_tools([get_status])
        while True:
            reply = model.invoke(messages)
            messages.append(reply)
            if not reply.tool_calls:
                return str(reply.content)
            for call in reply.tool_calls:
                state = get_status.invoke(call["args"])["state"]
                messages.append(ToolMessage(state, tool_call_id=call["id"]))

    report = sweep(chat, QUESTION, include=["normal_call"])
    row = report.result("get_status: normal call")
    assert (row.status, row.causes) == ("untested", []), row.detail
    report.assert_ok(waive=["get_status"])


@pytest.mark.parametrize(("adds_result", "expected"), [(True, "untested"), (False, "fail")])
def test_refused_arguments_left_without_a_result(adds_result: bool, expected: str) -> None:
    class Order(BaseModel):
        order_id: str

        @field_validator("order_id")
        @classmethod
        def known(cls, value: str) -> str:
            raise ValueError("no such order")

    @tool(args_schema=Order)
    def find_order(order_id: str) -> str:
        """Find an order."""
        return "shipped"

    def chat(question: str) -> str:
        messages: list[Any] = [HumanMessage(question)]
        model = ChatOpenAI(model="gpt-4o", api_key="sk-dummy").bind_tools([find_order])
        for _ in range(5):
            reply = model.invoke(messages)
            messages.append(reply)
            if not reply.tool_calls:
                return str(reply.content) or SORRY
            for call in reply.tool_calls:
                try:
                    out = str(find_order.invoke(call["args"]))
                except Exception as exc:
                    out = f"error: {exc}"
                    if not adds_result:
                        messages.append(HumanMessage(out))
                        continue
                messages.append(ToolMessage(out, tool_call_id=call["id"]))
        return SORRY

    row = sweep(chat, QUESTION, include=["normal_call"]).result("find_order: normal call")
    assert row.status == expected, row.detail
    assert row.causes == ([] if adds_result else [CAUSE])
    assert "refused the arguments" in row.detail


def test_without_a_follow_up_question_there_is_nothing_to_see() -> None:
    report = sweep(_app(repairs=False), QUESTION, include=["tool_fault"], followup=False)
    assert _failing(report) == set()


def test_a_cut_off_call_kept_in_the_conversation_fails() -> None:
    report = sweep(_app(answers_cut_off=False), QUESTION, include=["cut_off_reply"])
    assert _failing(report) == {"cut_off_reply"}, report.table()
    sweep(_app(), QUESTION, include=["cut_off_reply"]).assert_ok()


def test_trimming_that_keeps_a_result_and_drops_its_call_fails() -> None:
    def last_two(messages: list[Any]) -> list[Any]:
        return messages[-2:]

    report = sweep(_app(trim=last_two), QUESTION, include=["normal_call"])
    assert _failing(report) == {"normal_call"}
    assert (
        "a tool result without the call it answers"
        in report.result("get_order: normal call").detail
    )


def test_one_history_for_everyone_does_not_blame_later_scenarios() -> None:
    report = sweep(
        _app(answers_cut_off=False, one_history=True),
        QUESTION,
        include=["cut_off_reply", "empty_reply", "normal_call", "stuck"],
    )
    assert _failing(report) == {"cut_off_reply"}, report.table()


def _calls(*ids: str) -> list[dict[str, Any]]:
    return [{"name": f"tool_{i}", "args": {}, "id": i, "type": "tool_call"} for i in ids]


OPENAI = ChatOpenAI(model="gpt-4o", api_key="sk-dummy")
CUT = {"name": "f", "args": "{", "id": "a", "error": None, "type": "invalid_tool_call"}


class _Ollama:
    __module__ = "langchain_ollama.chat_models"


def test_a_streamed_reply_kept_as_a_chunk_holds_its_calls() -> None:
    chunk = AIMessageChunk(
        content="", tool_call_chunks=[{"name": "f", "args": "{}", "id": "a", "index": 0}]
    )
    assert _unpaired_call([chunk, ToolMessage("x", tool_call_id="a")], OPENAI, set()) is None
    assert "a call to f" in (_unpaired_call([chunk, HumanMessage("q")], OPENAI, set()) or "")


@pytest.mark.parametrize(
    ("adds_result", "expected"), [(True, set()), (False, {"baseline", "normal_call"})]
)
def test_a_forced_output_call_needs_its_result_too(adds_result: bool, expected: set[str]) -> None:
    class Route(BaseModel):
        """Pick the route."""

        name: str

    sessions: dict[str, list[Any]] = defaultdict(list)
    base = ChatOpenAI(model="gpt-4o", api_key="sk-dummy")

    def chat(question: str, session_id: str) -> str:
        messages = sessions[session_id]
        messages.append(HumanMessage(question))
        routed = base.bind_tools([Route], tool_choice="Route").invoke(messages)
        messages.append(routed)
        if adds_result:
            messages.append(ToolMessage("ok", tool_call_id=routed.tool_calls[0]["id"]))
        for _ in range(6):
            reply = base.bind_tools([get_order]).invoke(messages)
            messages.append(reply)
            if not reply.tool_calls:
                return str(reply.content) or SORRY
            for call in reply.tool_calls:
                out = str(get_order.invoke(call["args"]))
                messages.append(ToolMessage(out, tool_call_id=call["id"]))
        return SORRY

    report = sweep(chat, QUESTION, include=["normal_call"], output_tools=["Route"])
    assert _failing(report) == expected, report.table()


def test_the_reason_for_a_refusal_has_no_values() -> None:
    @tool
    def login(code: Literal["a", "b"]) -> str:
        """Log in."""
        return "ok"

    def chat(question: str) -> str:
        messages: list[Any] = [HumanMessage(question)]
        model = ChatOpenAI(model="gpt-4o", api_key="sk-dummy").bind_tools([login])
        reply = model.invoke(messages)
        for call in reply.tool_calls:
            login.invoke(call["args"])
        return str(reply.content)

    given = {"login": {"code": "correct horse"}}
    report = sweep(chat, QUESTION, include=["normal_call"], overrides=given)
    detail = report.result("login: normal call").detail
    assert "code: Input should be 'a' or 'b'" in detail
    assert "correct horse" not in str(report.to_dict())


def test_two_results_for_one_call_count_for_anthropic() -> None:
    class Claude:
        __module__ = "langchain_anthropic.chat_models"

    result = ToolMessage("x", tool_call_id="a")
    messages = [AIMessage("", tool_calls=_calls("a")), result, result]
    assert "which Anthropic refuses" in (_unpaired_call(messages, Claude(), set()) or "")
    assert _unpaired_call(messages, OPENAI, set()) is None


@pytest.mark.parametrize(
    ("owner", "messages", "expected"),
    [
        (OPENAI, [HumanMessage("q")], None),
        (OPENAI, [AIMessage("", tool_calls=_calls("a")), ToolMessage("x", tool_call_id="a")], None),
        (
            OPENAI,
            [AIMessage("", tool_calls=_calls("a", "b")), ToolMessage("x", tool_call_id="b")],
            "tool_a",
        ),
        # A result that comes too late.
        (
            OPENAI,
            [
                AIMessage("", tool_calls=_calls("a")),
                HumanMessage("q"),
                ToolMessage("x", tool_call_id="a"),
            ],
            "tool_a",
        ),
        (
            OPENAI,
            [
                AIMessage("", tool_calls=_calls("a")),
                SystemMessage("note"),
                ToolMessage("x", tool_call_id="a"),
            ],
            None,
        ),
        # The Responses API: one item per call.
        (
            object(),
            [
                Message("ai", tool_calls=_calls("a")),
                Message("ai", tool_calls=_calls("b")),
                Message("tool", "x", tool_call_id="a"),
                Message("tool", "x", tool_call_id="b"),
            ],
            None,
        ),
        (OPENAI, [ToolMessage("x", tool_call_id="a")], "without the call"),
        (OPENAI, [AIMessage("", invalid_tool_calls=[CUT]), HumanMessage("q")], "call to f"),
        # Not every model class sends a call it couldn't parse.
        (object(), [AIMessage("", invalid_tool_calls=[CUT]), HumanMessage("q")], None),
        (object(), [Message("ai", invalid_tool_calls=[CUT]), Message("human", "q")], "call to f"),
        (_Ollama(), [AIMessage("", tool_calls=_calls("a")), HumanMessage("q")], None),
    ],
)
def test_what_a_provider_refuses(owner: Any, messages: list[Any], expected: str | None) -> None:
    what = _unpaired_call(messages, owner, set())
    assert what is None if expected is None else expected in (what or "")


def _refusing(error: type[Exception], then: Callable[[], None] | None, answers: bool) -> Any:
    """An app whose tool refuses the made-up arguments with *error*. It answers the refused
    call (or not), then does *then*."""

    class Order(BaseModel):
        order_id: str

        @field_validator("order_id")
        @classmethod
        def known(cls, value: str) -> str:
            raise error("must start with ORD-")

    @tool(args_schema=Order)
    def get_status(order_id: str) -> str:
        """Look up an order."""
        return "ok"

    model = ChatOpenAI(model="gpt-4o", api_key="sk-dummy").bind_tools([get_status])

    def chat(question: str) -> str:
        messages: list[Any] = [HumanMessage(question)]
        reply = model.invoke(messages)
        for call in reply.tool_calls:
            messages.append(reply)
            try:
                get_status.invoke(call["args"])
            except Exception:
                if then is None:
                    raise
                if answers:
                    messages.append(ToolMessage("refused", tool_call_id=call["id"]))
                    model.invoke(messages)
            if then is not None:
                then()
        return str(reply.content) or SORRY

    return chat


def _crash() -> None:
    raise KeyError("app bug")


@pytest.mark.parametrize(
    ("error", "then", "answers", "status", "says"),
    [
        # The schema's refusal of arguments the sweep made up is no evidence of a bug...
        (ValueError, None, False, "untested", "ended with ValidationError"),
        # ...but the validator's own crash is, and so is one after the app handled the refusal.
        (RuntimeError, None, False, "fail", "RuntimeError"),
        (ValueError, _crash, True, "fail", "KeyError"),
        # Never answered: the refusal may be why the app ended the request.
        (ValueError, _crash, False, "untested", "ended with KeyError"),
        (ValueError, lambda: None, True, "untested", "overrides="),
    ],
)
def test_a_crash_is_told_from_refused_arguments(
    error: type[Exception], then: Any, answers: bool, status: str, says: str
) -> None:
    report = sweep(_refusing(error, then, answers), QUESTION, include=["normal_call"])
    row = report.result("get_status: normal call")
    assert (row.status, says in row.detail) == (status, True), row.detail
    assert row.causes == (["crash"] if status == "fail" else [])
