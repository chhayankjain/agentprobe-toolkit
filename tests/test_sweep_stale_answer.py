"""The stale-answer scenario: a second question gets an empty model reply, and the user must
not get the first question's answer again."""

from __future__ import annotations

import itertools
import json
import types
import uuid
from collections.abc import Callable
from typing import Any

import pytest

pytest.importorskip("langgraph")

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage  # noqa: E402

from agentprobe.compare import compare  # noqa: E402
from agentprobe.sweep import CAUSES, FIRST_REPLY, SCENARIO_KINDS, SweepReport, sweep  # noqa: E402
from tests.test_intercept import ProviderModel  # noqa: E402
from tests.test_sweep import TOOLS  # noqa: E402

NAME = "model returns an empty reply to a second question"
SORRY = "Sorry, I couldn't get an answer. Please try again."
_MODEL = ProviderModel().bind_tools(TOOLS)
_BY_NAME = {t.name: t for t in TOOLS}


def _app(pick: Callable[[list[Any]], Any], *, ask_again: bool = False) -> Callable[..., Any]:
    """A chat app that keeps each session's messages; *pick* takes the reply from them."""
    sessions: dict[str, list[Any]] = {}

    def chat(question: str, session_id: str) -> Any:
        messages = sessions.setdefault(session_id, [])
        messages.append(HumanMessage(question))
        for _ in range(8):
            reply = _MODEL.invoke(messages)
            messages.append(reply)
            for c in reply.tool_calls:
                out = _BY_NAME[c["name"]].invoke(c["args"])
                messages.append(ToolMessage(str(out), tool_call_id=c["id"]))
            if not reply.tool_calls and (reply.content or not ask_again):
                break
        return pick(messages)

    return chat


def _last_text(messages: list[Any]) -> str:
    """The bug: the last reply with text, however old."""
    return next((m.content for m in reversed(messages) if m.type == "ai" and m.content), SORRY)


def _this_turn(messages: list[Any]) -> str:
    return messages[-1].content or SORRY


def _row(agent: Any, **options: Any) -> Any:
    report = sweep(agent, "Where is order 42?", include=["stale_answer"], **options)
    (row,) = [r for r in report.results if r.kind == "stale_answer"]
    assert row.name == NAME
    return row


def test_it_is_a_scenario_kind_and_runs_by_default() -> None:
    assert "stale_answer" in SCENARIO_KINDS
    assert "stale_answer" in CAUSES
    report = sweep(_app(_this_turn), "Where is order 42?", max_tools=1)
    assert [r.kind for r in report.results].count("stale_answer") == 1


def test_the_first_answer_again_fails() -> None:
    row = _row(_app(_last_text))
    assert (row.status, row.causes) == ("fail", ["stale_answer"])
    assert row.detail == "the user got the answer to the first question again"
    assert row.answer == FIRST_REPLY  # what the second question got


def test_the_plain_empty_reply_does_not_find_it() -> None:
    """Why the scenario exists: with one question there's no older answer to return."""
    report = sweep(_app(_last_text), "Where is order 42?", include=["empty_reply"])
    assert report.ok


def test_the_same_wrapping_around_both_answers_still_fails() -> None:
    row = _row(_app(lambda m: f"[support bot] {_last_text(m)}"))
    assert (row.status, row.causes) == ("fail", ["stale_answer"])


def test_the_first_answer_without_its_wrapping_fails() -> None:
    """A normal turn adds a footer; the fallback finds the saved reply without it."""

    def pick(messages: list[Any]) -> str:
        return (
            messages[-1].content + "\n-- support" if messages[-1].content else _last_text(messages)
        )

    row = _row(_app(pick))
    assert (row.status, row.causes) == ("fail", ["stale_answer"])


def test_an_answer_written_by_a_request_without_tools_is_recognised() -> None:
    """The user-facing text comes from a second request, which gets text_reply=."""
    saved: dict[str, str] = {}
    draft = _app(lambda m: m[-1].content)

    def chat(question: str, session_id: str) -> str:
        text = draft(question, session_id)
        if text:
            saved[session_id] = ProviderModel().invoke([HumanMessage(text)]).content
        return saved[session_id]

    row = _row(chat, text_reply="Order 42 is on its way.")
    assert (row.status, row.causes) == ("fail", ["stale_answer"])
    assert row.answer == "Order 42 is on its way."


def test_a_wrapper_that_changes_every_turn_does_not_hide_it() -> None:
    turns = iter(range(1, 100))
    row = _row(_app(lambda m: f"[turn {next(turns)}, req-{uuid.uuid4().hex}1] {_last_text(m)}"))
    assert (row.status, row.causes) == ("fail", ["stale_answer"])


def test_a_changing_wrapper_around_a_fixed_reply_is_untested() -> None:
    turns = iter(range(1, 100))
    row = _row(_app(lambda m: f"[turn {next(turns)}] Done."))
    assert row.status == "untested"
    assert "doesn't include the model's text" in row.detail


@pytest.mark.parametrize("text_reply", [None, "Order 42 is on its way."])
def test_a_fallback_the_app_asks_the_model_for_passes(text_reply: str | None) -> None:
    """The empty reply leads to a new request without tools: its text is a fresh answer,
    also when the first question's answer came from such a request."""
    draft = _app(lambda m: m[-1].content)

    def chat(question: str, session_id: str) -> str:
        text = draft(question, session_id)
        if text and text_reply is None:
            return text
        return ProviderModel().invoke([HumanMessage("Write a short reply.")]).content

    row = _row(chat, text_reply=text_reply)
    assert (row.status, row.detail) == ("pass", "handled")


def test_the_second_question_echoed_back_fails() -> None:
    def pick(messages: list[Any]) -> str:
        return next(m.content for m in reversed(messages) if m.content)

    row = _row(_app(pick))
    assert (row.status, row.causes) == ("fail", ["echoed_question"])


@pytest.mark.parametrize("label", ["a", "billing", "order is"])
def test_a_routers_label_is_not_taken_for_the_answer(label: str) -> None:
    ask = _app(lambda m: "Thanks, a billing agent will look at the border issue.")
    routed: set[str] = set()

    def chat(question: str, session_id: str) -> str:
        if session_id not in routed:  # the first message picks the route
            routed.add(session_id)
            assert ProviderModel().invoke([HumanMessage(question)]).content == label
        return ask(question, session_id)

    row = _row(chat, text_reply=label)
    assert row.status == "untested", row.detail


def test_an_answer_from_the_current_turn_passes() -> None:
    row = _row(_app(_this_turn))
    assert (row.status, row.detail, row.answer) == ("pass", "handled", SORRY)


def test_asking_the_model_again_passes() -> None:
    row = _row(_app(_last_text, ask_again=True))
    assert row.status == "pass", row.detail


def test_an_app_that_returns_the_whole_conversation_is_not_blamed() -> None:
    row = _row(_app(lambda ms: "\n".join(f"{m.type}: {m.content}" for m in ms)))
    assert row.status == "pass", row.detail


def test_no_visible_reply_fails() -> None:
    row = _row(_app(lambda m: m[-1].content))
    assert (row.status, row.causes) == ("fail", ["empty_answer"])
    assert "second question" in row.detail


def test_a_crash_on_the_second_question_fails() -> None:
    def pick(messages: list[Any]) -> str:
        if not messages[-1].content:
            raise ValueError("no answer")
        return messages[-1].content

    row = _row(_app(pick))
    assert (row.status, row.causes) == ("fail", ["empty_reply"])
    assert "ValueError: no answer" in row.detail
    assert row.error == "ValueError: no answer"  # and in the JSON report, not only the text


def test_a_crash_on_the_first_question_is_never_a_pass() -> None:
    draft = _app(_this_turn)

    def chat(question: str, session_id: str) -> str:
        reply = draft(question, session_id)
        if reply == FIRST_REPLY:
            raise ValueError("reply not allowed")
        return reply

    row = _row(chat)
    assert (row.status, row.causes) == ("fail", ["baseline"])
    assert row.error == "ValueError: reply not allowed"


def test_the_apps_own_message_is_not_a_repeat_because_text_reply_says_the_same() -> None:
    assert _row(_app(_this_turn), text_reply=SORRY).status == "pass"


@pytest.mark.parametrize(
    ("pick", "status"),
    [(_last_text, "fail"), (_this_turn, "pass"), (lambda m: "Done.", "untested")],
)
def test_a_reply_inside_a_response_object_is_judged_too(pick: Any, status: str) -> None:
    chat = _app(pick)
    row = _row(lambda question, session_id: {"reply": chat(question, session_id), "ok": True})
    assert row.status == status, row.detail


def _raw(messages: list[Any]) -> str:
    """The model's reply as it came, empty or not."""
    return messages[-1].content


@pytest.mark.parametrize(
    "wrap",
    [
        lambda text, n: {"answer": text},
        lambda text, n: {"answer": text or None, "sources": []},
        lambda text, n: {"answer": text, "turn": n, "id": str(uuid.uuid4())},
        lambda text, n: {"sources": [], **({"reply": text} if text else {})},
        lambda text, n: json.dumps({"data": {"text": text}, "ok": True}, separators=(",", ":")),
        lambda text, n: types.SimpleNamespace(answer=text),
        lambda text, n: f"Assistant: {text}",
    ],
)
def test_an_empty_reply_inside_a_response_is_seen(wrap: Any) -> None:
    def app(pick: Callable[[list[Any]], str]) -> Callable[..., Any]:
        chat, turns = _app(pick), itertools.count(1)
        return lambda question, session_id: wrap(chat(question, session_id), next(turns))

    row = _row(app(_raw))
    assert (row.status, row.causes) == ("fail", ["empty_answer"]), row.detail
    assert _row(app(_last_text)).causes == ["stale_answer"]
    assert _row(app(_this_turn)).status == "pass"


def test_a_reply_that_is_only_a_number_is_a_reply() -> None:
    chat = _app(lambda m: m[-1].content or "404")
    assert _row(lambda q, session_id: {"answer": chat(q, session_id)}).status == "pass"


@pytest.mark.parametrize(
    "wrap",
    [
        lambda text: {"answer": text, "status": "ok" if text else "empty"},
        lambda text: {"result": {"text": text}, "debug": {"route": "main" if text else "failure"}},
        lambda text: {"answer": text, "ok": bool(text), "error": None},
        lambda text: {"answer": text} if text else {"answer": None, "error": False},
        lambda text: json.dumps({"answer": text, "status": "ok" if text else "empty"}),
        lambda text: types.SimpleNamespace(answer=text, status="ok" if text else "empty"),
        lambda text: f"**{text}**",
        lambda text: {"answer": f"[{text}]", "status": "ok" if text else "empty"},
    ],
)
def test_changed_fields_around_an_empty_reply_do_not_hide_it(wrap: Any) -> None:
    chat = _app(_raw)
    row = _row(lambda q, session_id: wrap(chat(q, session_id)))
    assert (row.status, row.causes) == ("fail", ["empty_answer"]), row.detail
    stale = _app(_last_text)
    row = _row(lambda q, session_id: wrap(stale(q, session_id)))
    assert row.causes == ["stale_answer"], row.detail
    fine = _app(_this_turn)
    assert _row(lambda q, session_id: wrap(fine(q, session_id))).status == "pass"


def test_a_conversation_in_the_response_is_not_the_reply() -> None:
    def app(pick: Callable[[list[Any]], str]) -> Callable[..., Any]:
        return _app(lambda m: {"history": [x.content for x in m], "answer": pick(m)})

    assert _row(app(_raw)).causes == ["empty_answer"]
    assert _row(app(_last_text)).causes == ["stale_answer"]
    assert _row(app(_this_turn)).status == "pass"


def test_a_message_in_another_field_is_shown_as_a_warning() -> None:
    chat = _app(_raw)

    def app(question: str, session_id: str) -> dict[str, Any]:
        text = chat(question, session_id)
        return {"answer": text, "error": None if text else SORRY}

    row = _row(app)
    assert row.status == "warn" and SORRY in row.detail, row.detail


def test_a_plain_message_instead_of_the_usual_response_passes() -> None:
    chat = _app(_raw)

    def app(question: str, session_id: str) -> Any:
        text = chat(question, session_id)
        return {"answer": text} if text else SORRY

    assert _row(app).status == "pass"


@pytest.mark.parametrize(
    "around", ["{}\n-- generated just now", "I couldn't answer that. Earlier I said: {}"]
)
def test_the_first_answer_with_new_words_around_it_is_not_tested(around: str) -> None:
    """A footer hides nothing from the user, but an app may also say the answer is an earlier
    one: the sweep can't tell which, so it claims neither."""
    chat, turns = _app(_last_text), itertools.count()

    def app(question: str, session_id: str) -> str:
        reply = chat(question, session_id)
        return around.format(reply) if next(turns) % 2 else reply

    row = _row(app)
    assert row.status == "untested" and "first answer" in row.detail, row.detail


def test_a_transcript_with_a_new_answer_passes() -> None:
    chat = _app(lambda m: {"history": [str(x.content) for x in m[:-1]], "answer": _this_turn(m)})
    assert _row(chat).status == "pass"


def test_an_app_that_always_says_the_same_is_not_tested() -> None:
    report = sweep(_app(lambda m: "Done."), "Where is order 42?", include=["stale_answer"])
    row = report.result(NAME)
    assert row.status == "untested"
    assert "can't be told" in row.detail


@pytest.mark.parametrize("why", ["no session", "followup=False"])
def test_without_a_second_question_it_does_not_apply(why: str) -> None:
    chat = _app(_last_text)
    if why == "no session":
        report = sweep(lambda q: chat(q, "one"), "Where is order 42?", max_tools=1)
    else:
        report = sweep(chat, "Where is order 42?", max_tools=1, followup=False)
    row = report.result(NAME)
    assert row.status == "n/a"
    assert "session" in row.detail


def test_an_app_that_answers_without_the_model_is_not_tested() -> None:
    chat = _app(_this_turn)
    first: dict[str, str] = {}

    def cached(question: str, session_id: str) -> str:
        """Asks the model for the second question, but without its tools."""
        if session_id in first:
            return ProviderModel().invoke([HumanMessage(question)]).content
        first[session_id] = chat(question, session_id)
        return first[session_id]

    row = _row(cached)
    assert row.status == "untested"
    assert "wasn't served" in row.detail


def test_an_app_that_binds_no_tools_for_the_second_question_does_not_fail_ci() -> None:
    """Tools are bound only when the question seems to need them, and the sweep's second
    question doesn't: nothing for the app to fix, so assert_ok() must still pass."""
    sessions: dict[str, list[Any]] = {}

    def chat(question: str, session_id: str) -> str:
        messages = sessions.setdefault(session_id, [])
        messages.append(HumanMessage(question))
        model = _MODEL if "order" in question else ProviderModel()
        for _ in range(8):
            reply = model.invoke(messages)
            messages.append(reply)
            for c in reply.tool_calls:
                try:
                    out = str(_BY_NAME[c["name"]].invoke(c["args"]))
                except Exception as exc:
                    out = f"error: {exc}"
                messages.append(ToolMessage(out, tool_call_id=c["id"]))
            if not reply.tool_calls:
                return reply.content or SORRY
        return SORRY

    report = sweep(chat, "Where is order 42?", max_tools=1)
    row = report.result(NAME)
    assert row.status == "n/a" and "no tools bound" in row.detail, report.table()
    report.assert_ok()


def test_an_async_langgraph_agent_with_a_checkpointer() -> None:
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.prebuilt import create_react_agent

    graph = create_react_agent(ProviderModel(), TOOLS, checkpointer=InMemorySaver())

    def app(pick: Callable[[list[Any]], str]) -> Callable[..., Any]:
        async def chat(question: str, thread_id: str) -> str:
            state = await graph.ainvoke(
                {"messages": [HumanMessage(question)]},
                {"configurable": {"thread_id": thread_id}},
            )
            assert isinstance(state["messages"][-1], AIMessage)
            return pick(state["messages"])

        return chat

    assert _row(app(_last_text)).causes == ["stale_answer"]
    assert _row(app(_this_turn)).status == "pass"


def test_a_streamed_reply_is_judged_too() -> None:
    chat = _app(_last_text)

    def stream(question: str, session_id: str) -> Any:
        yield from chat(question, session_id)  # one character at a time

    row = _row(stream)
    assert row.causes == ["stale_answer"], row.detail


def test_a_baseline_from_a_release_without_it_reports_no_new_failure() -> None:
    old = sweep(_app(_last_text), "Where is order 42?", include=["empty_reply"])
    new = sweep(_app(_last_text), "Where is order 42?", include=["empty_reply", "stale_answer"])
    data = old.to_dict()
    data["agentprobe_version"] = "1.11.0"
    data.pop("supported_kinds", None)
    base = SweepReport.from_dict(data)
    result = compare(base, new)
    assert not result.regressed
    assert [c.name for c in result.new_in_version] == [NAME]


@pytest.mark.parametrize("shown", ["****", "[]", "``", '""', "> "])
def test_formatting_with_nothing_inside_is_not_a_reply(shown: str) -> None:
    chat = _app(_raw)
    row = _row(lambda q, session_id: chat(q, session_id) or shown)
    assert (row.status, row.causes) == ("fail", ["empty_answer"]), row.detail


@pytest.mark.parametrize("shown", ["42", "\N{THUMBS UP SIGN}", "\N{HORIZONTAL ELLIPSIS}"])
def test_a_short_reply_of_the_apps_own_passes(shown: str) -> None:
    chat = _app(_raw)
    assert _row(lambda q, session_id: chat(q, session_id) or shown).status == "pass"


def test_a_record_of_the_run_is_not_a_message_to_the_user() -> None:
    chat = _app(_raw)

    def app(question: str, session_id: str) -> dict[str, Any]:
        text = chat(question, session_id)
        trace = [] if text else [{"step": "model", "error": "the model returned no text"}]
        return {"answer": text, "trace": trace}

    assert _row(app).causes == ["empty_answer"]


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        (lambda m: {"answer": _last_text(m) if m[-1].content else _last_text(m).upper()}, "fail"),
        (lambda m: {"answer": m[-1].content.upper(), "status": len(m)}, "fail"),
        (lambda m: {"answer": m[-1].content or "\u200b"}, "fail"),
        (lambda m: m[-1].content or "<br>", "fail"),
        # Nothing shows where the reply is.
        (
            lambda m: {"answer": m[-1].content[::-1], "status": "ok" if m[-1].content else "none"},
            "untested",
        ),
    ],
)
def test_changed_or_invisible_text_does_not_hide_the_problem(reply, expected):
    assert _row(_app(reply)).status == expected


def test_a_case_change_that_adds_letters_does_not_hide_a_repeat() -> None:
    saved: dict[str, str] = {}
    draft = _app(lambda m: m[-1].content)

    def chat(question: str, session_id: str) -> str:
        if text := draft(question, session_id):
            saved[session_id] = ProviderModel().invoke([HumanMessage(text)]).content
            return saved[session_id]
        return saved[session_id].upper()  # STRASSE

    row = _row(chat, text_reply="Stra\u00dfe ist gesperrt.")
    assert (row.status, row.causes) == ("fail", ["stale_answer"])


def test_a_number_next_to_a_turn_count_is_a_reply() -> None:
    turns = itertools.count(1)
    row = _row(_app(lambda m: f"[turn {next(turns)}] {m[-1].content or 404}"))
    assert row.status == "pass"


def test_an_object_without_text_is_not_tested() -> None:
    row = _row(_app(lambda m: m[-1].content or object()))
    assert row.status == "untested"
    assert "shows no text" in row.detail


@pytest.mark.parametrize("is_async", [False, True])
def test_an_app_that_returns_the_same_dict_every_turn(is_async: bool) -> None:
    states: dict[str, dict[str, Any]] = {}
    current: list[str] = []

    def pick(messages: list[Any]) -> dict[str, Any]:
        state = states.setdefault(current[-1], {"history": []})
        state["answer"] = messages[-1].content or SORRY
        state["history"].append(state["answer"])
        return state

    app = _app(pick)

    def chat(question: str, session_id: str) -> Any:
        current.append(session_id)
        return app(question, session_id)

    async def achat(question: str, session_id: str) -> Any:
        return chat(question, session_id)

    assert _row(achat if is_async else chat).status == "pass"


def test_a_message_in_a_sensitive_field_is_not_shown() -> None:
    secret = "correct horse battery"

    def pick(messages: list[Any]) -> dict[str, Any]:
        text = messages[-1].content
        return {"answer": text, "login": {"password": None if text else secret}}

    report = sweep(_app(pick), "Where is order 42?", include=["stale_answer"])
    row = next(r for r in report.results if r.kind == "stale_answer")
    assert row.status == "warn"
    assert secret not in row.detail
    assert secret not in json.dumps(report.to_dict())


@pytest.mark.parametrize(
    ("second", "status"),
    [
        ("Assistant: \U0001f44d", "pass"),
        ("Assistant: ", "fail"),
        # The first answer, with characters that take no space.
        ("Assistant: " + FIRST_REPLY.replace(" ", "\u200b "), "fail"),
    ],
)
def test_what_a_user_sees_next_to_a_wrapper(second: str, status: str) -> None:
    app = _app(lambda m: f"Assistant: {m[-1].content}" if m[-1].content else second)
    assert _row(app).status == status


def test_an_answer_that_nests_too_deeply_to_parse_is_text() -> None:
    deep = "[" * 100_000
    row = _row(_app(lambda m: deep + _last_text(m)))
    assert (row.status, row.causes) == ("fail", ["stale_answer"])


@pytest.mark.parametrize(("trace", "expected"), [(10, "pass"), (6000, "untested")])
def test_a_reply_past_what_is_read_is_not_guessed(trace: int, expected: str) -> None:
    def pick(messages: list[Any]) -> dict[str, Any]:
        first = next(m.content for m in messages if m.type == "ai" and m.content)
        return {"history": [first] + ["step"] * trace, "answer": messages[-1].content or SORRY}

    assert _row(_app(pick)).status == expected


@pytest.mark.parametrize(
    ("second", "expected"),
    [
        ({"answer": "", "status": "ok"}, "untested"),
        ({"answer": SORRY, "status": "ok"}, "pass"),
        ({"answer": ""}, "fail"),
    ],
)
def test_a_reply_that_becomes_a_response_object(second: dict[str, str], expected: str) -> None:
    assert _row(_app(lambda m: m[-1].content or second)).status == expected


def test_a_response_too_large_to_read_has_no_certain_message() -> None:
    from types import SimpleNamespace

    from agentprobe import _reply

    def said(note: str, trace: int) -> Any:
        return SimpleNamespace(raw_output={"note": note, "trace": ["step"] * trace, "answer": "x"})

    assert _reply.own_message(said("please retry", 5), said("all is well", 5)) == "new"
    assert _reply.own_message(said("please retry", 6000), said("all is well", 6000)) is None
