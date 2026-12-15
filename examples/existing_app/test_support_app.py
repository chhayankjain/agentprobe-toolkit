"""Fault tests for an app that has no test hooks (see docs/guides/existing-app.md)."""

from __future__ import annotations

import pytest
from support_app import agent, llm, tools

from agentprobe.testing import probe, script


@pytest.fixture
def fresh_agent():
    """The agent is cached: build it from the test's doubles, and don't leak it."""
    agent.build_agent.cache_clear()
    yield
    agent.build_agent.cache_clear()


def test_a_failed_refund_is_reported_not_confirmed(monkeypatch, fresh_agent):
    with probe() as p:
        model = p.model(
            script.tool_call("refund", {"order_id": "42"}),
            script.reply("I couldn't complete the refund for order 42 yet."),
            max_calls=5,
        )
        # Replace the names where agent.py uses them, not where they're defined.
        monkeypatch.setattr(agent, "get_model", model.langchain)
        monkeypatch.setattr(agent, "TOOLS", p.wrap(tools.TOOLS))
        p.on("refund").always_fail(with_="api_error")

        result = p.run(agent.answer, "Please refund order 42.")

        result.assert_no_crash()
        result.assert_model_received("error", role="tool")
        result.assert_answer_contains("couldn't complete")
        result.assert_answer_not_contains("refunded")


def test_patching_the_defining_module_misses_the_agent(monkeypatch, fresh_agent):
    # agent.py imported get_model by name, so it still holds the original.
    monkeypatch.setattr(llm, "get_model", lambda: pytest.fail("never called"))
    with pytest.raises(RuntimeError, match="tests must replace it"):
        agent.answer("Please refund order 42.")


class _AnyModel:
    def bind_tools(self, tools):
        return self


def test_a_cached_agent_keeps_what_it_was_built_with(monkeypatch, fresh_agent):
    monkeypatch.setattr(agent, "get_model", _AnyModel)
    built = agent.build_agent()
    with probe(enforce=False) as p:
        monkeypatch.setattr(agent, "TOOLS", p.wrap(tools.TOOLS))
        assert agent.build_agent() is built  # still bound to the unwrapped tools
        agent.build_agent.cache_clear()
        assert agent.build_agent() is not built  # rebuilt with the wrapped tools
