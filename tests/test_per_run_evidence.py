"""Each result holds only its own run's evidence: tool calls and scripted-model
requests since the previous result. Before this, a second run in the same probe
inherited the first run's calls, so assertions about it could pass falsely."""

import pytest
from langchain_core.messages import HumanMessage

from agentprobe.testing import probe, script


def test_a_later_run_does_not_inherit_earlier_calls():
    with probe(enforce=False) as p:
        tool = p.wrap({"lookup": lambda: "data"})["lookup"]
        first = p.run(lambda _: (tool(), "used the tool")[1], "q")
        second = p.run(lambda _: "answered from memory", "q")
        with pytest.raises(AssertionError, match="lookup"):
            second.assert_called("lookup")  # passed before: it saw run 1's call
        second.assert_not_called("lookup")
    assert [c.tool for c in first.calls] == ["lookup"]
    assert second.calls == []
    assert len(p.calls) == 1  # the probe's own log still has everything


def test_calls_before_the_first_run_and_between_runs_belong_to_the_next_run():
    with probe(enforce=False) as p:
        tool = p.wrap({"t": lambda x: x})["t"]
        tool("setup")
        first = p.run(lambda _: (tool("run 1"), "a")[1], "q")
        tool("between")
        second = p.run(lambda _: (tool("run 2"), "b")[1], "q")
    assert [c.args for c in first.calls] == [["setup"], ["run 1"]]
    assert [c.args for c in second.calls] == [["between"], ["run 2"]]
    first.assert_called_with("t", "run 1")
    with pytest.raises(AssertionError):
        second.assert_called_with("t", "run 1")


@pytest.mark.asyncio
async def test_async_runs_are_scoped_too():
    with probe(enforce=False) as p:
        tool = p.wrap({"t": lambda: 1})["t"]

        async def uses(_):
            tool()
            return "a"

        async def skips(_):
            return "b"

        first = await p.arun(uses, "q")
        second = await p.arun(skips, "q")
    assert len(first.calls) == 1
    assert second.calls == []


def test_scripted_model_requests_are_scoped_per_run():
    with probe(enforce=False) as p:
        model = p.model(script.reply("one"), script.reply("two"))
        chat = model.langchain()
        first = p.run(lambda _: chat.invoke([HumanMessage("first")]).content, "q")
        second = p.run(lambda _: chat.invoke([HumanMessage("second")]).content, "q")
        third = p.run(lambda _: "no model call", "q")
        later = p.model(script.reply("late model"))
        fourth = p.run(lambda _: later.langchain().invoke([HumanMessage("x")]).content, "q")
    assert [r.step for r in first.model_calls] == [1]
    assert [r.step for r in second.model_calls] == [2]
    assert third.model_calls == []
    assert [(r.model, r.step) for r in fourth.model_calls] == [(2, 1)]
    with pytest.raises(AssertionError):
        third.assert_model_received("first")


def test_scenarios_and_the_probe_gate_stay_probe_wide():
    """Scenario evidence accumulates across runs; only the call log is per run."""
    with pytest.raises(AssertionError, match="partially exercised: 1 of 2 faults fired"):
        with probe() as p:
            p.on("t").fail_first(2)
            tool = p.wrap({"t": lambda: 1})["t"]

            def agent(_):
                try:
                    tool()
                except Exception:
                    return "handled"
                return "ok"

            p.run(agent, "q")
            result = p.run(lambda _: "no call", "q")
            assert result.calls == []
            assert result.scenarios[0].injected == 1  # from the first run
    # The probe gate still sees both runs: 1 of 2 planned faults fired.
