"""AgentProbe stops reading a very long stream. What it didn't read can't pass a check."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import pytest

from agentprobe import _stream
from agentprobe.testing import probe


def _long() -> Iterator[str]:
    yield "1"
    yield "2"
    raise RuntimeError("later")


def search(q: str) -> str:
    return q


@pytest.mark.parametrize(
    "check",
    [
        lambda r: r.assert_no_crash(required=False),
        lambda r: r.assert_within(60, required=False),
        lambda r: r.assert_called("search", required=False),
        lambda r: r.assert_not_called("search", required=False),
        lambda r: r.assert_called_times("search", 0, required=False),
        lambda r: r.assert_called_at_most("search", 1, required=False),
    ],
)
def test_checks_on_the_unread_rest_are_unassessed(
    check: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_stream, "MAX_ITEMS", 2)
    with probe(enforce=False) as p:
        p.wrap(search)
        result = p.run(_long)
        check(result)
    assert result.raw_output.truncated
    assert result.assertions[-1].status == "unassessed"


def test_a_plain_function_keeps_arguments_langchain_also_uses() -> None:
    def lookup(*, config: str, callbacks: int, run_manager: int) -> str:
        return "ok"

    given = {"config": "value", "callbacks": 1, "run_manager": 2}
    with probe(enforce=False) as p:
        wrapped = p.wrap(lookup)
        result = p.run(lambda: wrapped(**given))
    assert result.calls[0].kwargs == given
    assert result.calls[0].raw_kwargs == given
    result.assert_called_with("lookup", **given)
