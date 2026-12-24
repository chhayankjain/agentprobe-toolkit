"""An async LangChain model under p.intercept(): a blocking computed argument can't hold
the run past its deadline, and the reply it would have given is recorded as late."""

from __future__ import annotations

import asyncio
import time

import pytest

pytest.importorskip("langchain_core")

from langchain_core.messages import HumanMessage  # noqa: E402

from agentprobe.testing import probe, script  # noqa: E402
from tests.test_intercept import ProviderModel  # noqa: E402


def test_a_blocking_computed_argument_is_late_not_served():
    model_class = ProviderModel()

    def slow(seen):
        time.sleep(0.5)
        return {"order_id": "42"}

    async def agent(question: str) -> str:
        reply = await model_class.ainvoke([HumanMessage(question)])
        return reply.content or "called a tool"

    with probe(enforce=False) as p:
        model = p.model(script.tool_call("payment_status", slow))
        with p.intercept(model):
            started = time.monotonic()
            result = asyncio.run(p.arun(agent, "Did order 42 go through?", timeout=0.05))
            elapsed = time.monotonic() - started
    assert result.deadline_exceeded
    assert [c.outcome for c in model.calls] == ["late"]
    assert elapsed < 5
