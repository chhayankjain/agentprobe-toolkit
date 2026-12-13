"""Tool objects whose entry point is a method, such as ``execute(params)``."""

from __future__ import annotations

import asyncio

import pytest

from agentprobe.testing import ProbeGateError, ToolCallTimeout, probe


class _QueryOrder:
    def __init__(self) -> None:
        self.calls = 0

    async def execute(self, params: dict) -> dict:
        self.calls += 1
        return {"order": params["id"], "status": "paid"}

    def run(self, params: dict) -> dict:
        self.calls += 1
        return {"order": params["id"], "status": "paid"}


def test_a_bound_async_method_is_wrapped_under_its_dict_key():
    tool = _QueryOrder()
    with probe() as p:
        tools = p.wrap({"query_order": tool.execute})
        p.on("query_order").fail_first(1, with_="timeout")

        async def agent() -> list[object]:
            seen: list[object] = []
            for _ in range(2):
                try:
                    seen.append(await tools["query_order"]({"id": 42}))
                except ToolCallTimeout as e:
                    seen.append(type(e).__name__)
            return seen

        result = p.run(lambda: asyncio.run(agent()))
        assert result.raw_output == ["ToolCallTimeout", {"order": 42, "status": "paid"}]
        result.assert_called_times("query_order", 2)
    assert tool.calls == 1  # the injected timeout never reached the real method


def test_a_bound_sync_method_is_wrapped_under_its_dict_key():
    tool = _QueryOrder()
    with probe() as p:
        tools = p.wrap({"query_order": tool.run})
        p.on("query_order").returns({"order": 42, "status": "pending"})
        result = p.run(lambda: tools["query_order"]({"id": 42}))
        assert result.raw_output == {"order": 42, "status": "pending"}
    assert tool.calls == 0


def test_a_rule_named_after_the_method_instead_of_the_key_fails_the_gate():
    tool = _QueryOrder()
    with pytest.raises(ProbeGateError, match="no wrapped tool is named 'execute'"):
        with probe() as p:
            tools = p.wrap({"query_order": tool.execute})
            p.on("execute").always_fail(with_="timeout")
            p.run(lambda: asyncio.run(tools["query_order"]({"id": 42})))
