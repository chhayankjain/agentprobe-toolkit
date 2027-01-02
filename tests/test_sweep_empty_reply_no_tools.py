"""The empty-reply scenario applies to tool-free agents too (#359)."""

from __future__ import annotations

import pytest

pytest.importorskip("langchain_core")

from langchain_core.messages import HumanMessage  # noqa: E402

from agentprobe.sweep import sweep  # noqa: E402
from tests.test_intercept import ProviderModel  # noqa: E402

from tests.test_sweep_empty_in_response import SORRY, _ask  # noqa: E402

Q = "Where is order 42?"


def _plain_ask(question: str) -> str:
    """A chat/summarizing agent that binds no tools at all."""
    model = ProviderModel()
    return model.invoke([HumanMessage(question)]).content


def _rows(agent, **options):
    options.setdefault("include", ["empty_reply"])
    report = sweep(agent, Q, followup=False, **options)
    return {r.kind: r for r in report.results}


def test_tool_free_agent_fails_when_the_empty_reply_is_passed_on():
    row = _rows(_plain_ask)["empty_reply"]
    assert row.status == "fail", row.detail
    assert row.causes == ["empty_answer"]


def test_tool_free_agent_passes_when_it_sends_its_own_message():
    row = _rows(lambda q: _plain_ask(q) or SORRY)["empty_reply"]
    assert row.status == "pass", row.detail


def test_tool_free_agent_fails_when_the_request_ends_with_an_exception():
    def agent(q: str) -> str:
        text = _plain_ask(q)
        if not text:
            raise ValueError("nothing to say")
        return text

    row = _rows(agent)["empty_reply"]
    assert row.status == "fail", row.detail
    assert row.causes == ["empty_reply"]


def test_agent_with_tools_is_unchanged():
    assert _rows(_ask, max_tools=1)["empty_reply"].status == "fail"
    assert _rows(lambda q: _ask(q) or SORRY, max_tools=1)["empty_reply"].status == "pass"
