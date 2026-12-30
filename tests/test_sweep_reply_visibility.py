"""What counts as a reply: text the user can see, found whatever its case. A reply the sweep
can't find is not tested, never passed."""

from __future__ import annotations

from typing import Any

import pytest

pytest.importorskip("langchain_core")

from agentprobe import _reply  # noqa: E402
from agentprobe.sweep import sweep  # noqa: E402
from tests.test_sweep_empty_in_response import _ask  # noqa: E402
from tests.test_sweep_stale_answer import _app, _last_text, _row  # noqa: E402

QUESTION = "Where is order 42?"


def _statuses(wrap: Any) -> dict[str, str]:
    report = sweep(
        lambda q: wrap(_ask(q)), QUESTION, include=["empty_reply"], max_tools=1, followup=False
    )
    return {r.kind: r.status for r in report.results}


@pytest.mark.parametrize(
    "wrap",
    [
        lambda t: {"answer": t.upper()},
        lambda t: {"answer": t.replace(" ", "\n")},
        lambda t: {"answer": t or "\u200b"},
        lambda t: {"answer": t or "\u3164"},
        lambda t: {"answer": t or "<br>"},
        lambda t: {"answer": t or "<p>&nbsp;</p>"},
        lambda t: t or "<br/>",
        lambda t: t or "\u200b\ufeff",
    ],
)
def test_an_empty_reply_is_found_whatever_the_app_does_to_the_text(wrap: Any) -> None:
    assert _statuses(wrap) == {"baseline": "pass", "empty_reply": "fail"}


@pytest.mark.parametrize("said", ["Please retry", "👍", "42", '<img src="a.png">', "a < b"])
def test_something_to_see_is_a_reply(said: str) -> None:
    assert _statuses(lambda t: {"answer": t or said})["empty_reply"] == "pass"


def test_an_object_with_no_readable_text_is_not_tested() -> None:
    assert _statuses(lambda t: object()) == {"baseline": "untested"}


@pytest.mark.parametrize(
    ("wrap", "status"),
    [
        (lambda t: {"answer": t[::-1]}, "untested"),
        (lambda t: {"answer": t[::-1], "status": "ok" if t else "empty"}, "untested"),
        (lambda t: {"status": "ok"}, "untested"),
        (lambda t: {"answer": t[::-1] or "Sorry, please try again."}, "pass"),
        (lambda t: {"answer": "Thanks, we will write to you."}, "pass"),
        (lambda t: "Thanks, we will write to you.", "pass"),
    ],
)
def test_a_reply_the_model_text_is_not_in(wrap: Any, status: str) -> None:
    assert _statuses(wrap)["empty_reply"] == status


def test_the_first_answer_again_in_capitals_is_stale() -> None:
    row = _row(
        _app(lambda m: {"answer": _last_text(m) if m[-1].content else _last_text(m).upper()})
    )
    assert (row.status, row.causes) == ("fail", ["stale_answer"])


def test_a_second_reply_that_cannot_be_found_is_not_tested() -> None:
    row = _row(
        _app(lambda m: {"answer": m[-1].content[::-1], "status": "ok" if m[-1].content else "none"})
    )
    assert row.status == "untested"


def test_visible_text_keeps_what_is_not_layout() -> None:
    assert _reply.visible("<b>Hi</b>\u200b there<!-- x -->").split() == ["Hi", "there"]
    assert _reply.visible("if a < b and c > d") == "if a < b and c > d"
