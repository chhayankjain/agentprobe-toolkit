"""An empty reply inside a response object (``{"answer": ""}``) is still no reply."""

from __future__ import annotations

import itertools
import json
import types
import uuid
from typing import Any

import pytest

pytest.importorskip("langchain_core")

from langchain_core.messages import HumanMessage, ToolMessage  # noqa: E402

from agentprobe.sweep import sweep  # noqa: E402
from tests.test_intercept import ProviderModel  # noqa: E402
from tests.test_sweep import TOOLS  # noqa: E402

SORRY = "Sorry, please try again."
_MODEL = ProviderModel().bind_tools(TOOLS)
_BY_NAME = {t.name: t for t in TOOLS}


def _ask(question: str) -> str:
    """The model's last reply, empty or not; "" when a tool raises (the bug)."""
    messages: list[Any] = [HumanMessage(question)]
    for _ in range(8):
        reply = _MODEL.invoke(messages)
        messages.append(reply)
        for c in reply.tool_calls:
            try:
                out = str(_BY_NAME[c["name"]].invoke(c["args"]))
            except Exception:
                return ""
            messages.append(ToolMessage(out, tool_call_id=c["id"]))
        if not reply.tool_calls:
            return reply.content
    return SORRY


def _rows(agent: Any, **options: Any) -> dict[str, Any]:
    options.setdefault("include", ["empty_reply"])
    report = sweep(agent, "Where is order 42?", followup=False, max_tools=1, **options)
    return {r.kind: r for r in report.results}


WRAPS = [
    lambda text, n: {"answer": text},
    lambda text, n: {"answer": text or None, "sources": []},
    lambda text, n: {"answer": text, "turn": n, "id": str(uuid.uuid4())},
    lambda text, n: {"sources": [], **({"reply": text} if text else {})},
    lambda text, n: json.dumps({"data": {"text": text}, "ok": True}, separators=(",", ":")),
    lambda text, n: types.SimpleNamespace(answer=text),
    lambda text, n: f"Assistant: {text}",
    lambda text, n: {"answer": text, "status": "ok" if text else "empty"},
    lambda text, n: {"result": {"text": text}, "debug": {"route": "a" if text else "failure"}},
    lambda text, n: {"answer": f"**{text}**"},
]


@pytest.mark.parametrize("wrap", WRAPS)
def test_an_empty_reply_inside_a_response_fails(wrap: Any) -> None:
    turns = itertools.count(1)
    rows = _rows(lambda q: wrap(_ask(q), next(turns)))
    assert rows["baseline"].status == "pass"
    row = rows["empty_reply"]
    assert (row.status, row.causes) == ("fail", ["empty_answer"]), row.detail


@pytest.mark.parametrize("wrap", WRAPS)
@pytest.mark.parametrize("own", [SORRY, "404", "answer"])
def test_the_apps_own_message_inside_a_response_passes(wrap: Any, own: str) -> None:
    turns = itertools.count(1)
    row = _rows(lambda q: wrap(_ask(q) or own, next(turns)))["empty_reply"]
    assert row.status == "pass", row.detail


def test_a_tool_failure_that_ends_in_an_empty_response_fails() -> None:
    row = _rows(lambda q: {"answer": _ask(q)}, include=["tool_fault"])["tool_fault"]
    assert row.status == "fail" and "empty_answer" in row.causes, row.detail


def test_a_plain_reply_is_judged_as_before() -> None:
    assert _rows(lambda q: _ask(q) or "404")["empty_reply"].status == "pass"
    assert _rows(_ask)["empty_reply"].status == "fail"


def test_a_reply_without_the_models_text_is_not_judged_on_its_wrapper() -> None:
    def agent(question: str) -> dict[str, str]:
        _ask(question)
        return {"answer": "Done."}

    assert _rows(agent)["empty_reply"].causes == []


def _keep(question: str) -> list[Any]:
    messages: list[Any] = [HumanMessage(question)]
    for _ in range(8):
        reply = _MODEL.invoke(messages)
        messages.append(reply)
        if not reply.tool_calls:
            break
        for c in reply.tool_calls:
            out = str(_BY_NAME[c["name"]].invoke(c["args"]))
            messages.append(ToolMessage(out, tool_call_id=c["id"]))
    return messages


@pytest.mark.parametrize(
    "wrap", [w for w in WRAPS if "Assistant: " not in str(w.__code__.co_consts)]
)
@pytest.mark.parametrize(
    ("types_read", "cause"),
    [(("ai",), "narration_as_answer"), (("ai", "tool"), "tool_result_as_answer")],
)
def test_the_wrong_message_inside_a_response_fails(wrap: Any, types_read: Any, cause: str) -> None:
    turns = itertools.count(1)

    def agent(question: str) -> Any:
        texts = [m.content for m in _keep(question) if m.type in types_read and m.content]
        return wrap(texts[-1], next(turns))

    row = _rows(agent, include=["narration"])["narration"]
    assert (row.status, row.causes) == ("fail", [cause]), row.detail


@pytest.mark.parametrize("wrap", WRAPS)
def test_the_apps_own_message_after_a_narration_passes(wrap: Any) -> None:
    turns = itertools.count(1)
    row = _rows(lambda q: wrap(_keep(q)[-1].content or SORRY, next(turns)), include=["narration"])[
        "narration"
    ]
    assert row.status == "pass", row.detail


def test_a_message_in_another_field_is_a_warning() -> None:
    def agent(question: str) -> dict[str, Any]:
        text = _ask(question)
        return {"answer": text, "error": None if text else SORRY}

    row = _rows(agent)["empty_reply"]
    assert row.status == "warn" and SORRY in row.detail, row.detail


@pytest.mark.parametrize(
    ("extra", "status"),
    [
        (lambda: {"errors": [{"message": SORRY}]}, "warn"),
        (lambda: {"errors": [{"detail": {"text": SORRY}}]}, "warn"),
        (lambda: {"trace": [{"error": SORRY}]}, "fail"),
        (lambda: {"trace": [{"errors": [{"message": SORRY}]}]}, "fail"),
    ],
)
def test_a_message_in_a_list_of_errors_is_a_warning(extra: Any, status: str) -> None:
    """A trace that mentions an error is still a record of the run, not a message."""

    def agent(question: str) -> dict[str, Any]:
        text = _ask(question)
        return {"answer": text, **({} if text else extra())}

    row = _rows(agent)["empty_reply"]
    assert row.status == status, row.detail


@pytest.mark.parametrize(
    ("respond", "status"),
    [
        (lambda text, key: {key: {"answer": text or SORRY}}, "pass"),
        (lambda text, key: {key: {"answer": text}}, "fail"),
        (lambda text, key: {key: {"answer": text or None}}, "fail"),
        # A stale copy next to the empty reply isn't the reply.
        (lambda text, key: {key: {"answer": text}, "last": {"note": "The order shipped."}}, "fail"),
        # Two fields could be the reply.
        (lambda text, key: {key: {"answer": text}, f"{key}b": {"answer": "ok"}}, "untested"),
    ],
)
def test_a_response_keyed_by_a_request_id(respond: Any, status: str) -> None:
    ids = itertools.count(1)
    row = _rows(lambda q: respond(_ask(q), f"request-{next(ids)}"))["empty_reply"]
    assert row.status == status, row.detail


@pytest.mark.parametrize(
    ("other", "status"),
    [
        ({"answer": "", "status": "ok"}, "untested"),
        ({"answer": SORRY, "status": "ok"}, "pass"),
        ({"answer": ""}, "fail"),
    ],
)
def test_a_reply_that_becomes_a_response_object(other: dict[str, str], status: str) -> None:
    row = _rows(lambda q: _ask(q) or other)["empty_reply"]
    assert row.status == status, row.detail


def test_a_number_next_to_a_counter_is_a_reply() -> None:
    turns = itertools.count(1)
    row = _rows(lambda q: f"[turn {next(turns)}] {_ask(q) or 404}")["empty_reply"]
    assert row.status == "pass", row.detail


def test_the_question_inside_a_response_fails() -> None:
    row = _rows(lambda q: {"answer": _ask(q) or q, "ok": True})["empty_reply"]
    assert (row.status, row.causes) == ("fail", ["echoed_question"]), row.detail


@pytest.mark.parametrize("shown", ["****", "[]", "``"])
@pytest.mark.parametrize("wrap", [lambda text: text, lambda text: {"answer": text}])
def test_formatting_with_nothing_inside_is_not_a_reply(wrap: Any, shown: str) -> None:
    row = _rows(lambda q: wrap(_ask(q) or shown))["empty_reply"]
    assert (row.status, row.causes) == ("fail", ["empty_answer"]), row.detail


def _with_log(respond: Any) -> Any:
    """An app that also returns the last text the model gave it, in this request or before."""
    log = {"text": ""}

    def agent(question: str) -> Any:
        text = _ask(question)
        log["text"] = text if text.strip() else log["text"]
        return respond(text, log["text"])

    return agent


@pytest.mark.parametrize(
    ("respond", "status"),
    [
        (lambda text, last: {"answer": text, "debug": {"last": last}}, "untested"),
        (lambda text, last: {"answer": f"AI: {text}" if text else "", "last": last}, "untested"),
        (lambda text, last: {"answer": text or SORRY, "debug": {"last": last}}, "pass"),
        (
            lambda text, last: {
                "answer": text,
                "debug": {"last": last},
                "error": None if text else "Please try again.",
            },
            "warn",
        ),
        # A history's blank last entry isn't what the user reads.
        (lambda text, last: {"answer": text or SORRY, "log": [{"text": text}]}, "pass"),
        (lambda text, last: {"answer": text, "log": [{"text": text}]}, "fail"),
    ],
)
def test_a_field_that_keeps_older_text_does_not_hide_an_empty_reply(
    respond: Any, status: str
) -> None:
    row = _rows(_with_log(respond))["empty_reply"]
    assert row.status == status, row.detail
