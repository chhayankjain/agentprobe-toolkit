"""Each result holds the evidence since the previous result: tool calls and
scripted-model requests. Before this, a second run in the same probe inherited the
first run's calls, so assertions about it could pass falsely. Runs on one probe
can't overlap, since overlapping runs' calls couldn't be told apart."""

import asyncio
import threading

import pytest
from langchain_core.messages import HumanMessage

from agentprobe.testing import ProbeError, probe, script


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


@pytest.mark.asyncio
async def test_overlapping_async_runs_are_rejected():
    """Review of #136: agent A never called lookup, agent B did, and A's result
    passed assert_called("lookup") (the probe gate passed too)."""
    with probe(enforce=False) as p:
        lookup = p.wrap({"lookup": lambda: "data"})["lookup"]

        async def agent_a(_):
            await asyncio.sleep(0.05)
            return "A answered without lookup"

        async def agent_b(_):
            lookup()
            await asyncio.sleep(0.1)
            return "B used lookup"

        with pytest.raises(ProbeError, match="another run is already in progress"):
            await asyncio.gather(p.arun(agent_a, "q"), p.arun(agent_b, "q"))


def test_overlapping_threaded_and_nested_runs_are_rejected():
    with probe(enforce=False) as p:
        entered, release, errors = threading.Event(), threading.Event(), []

        def slow(_):
            entered.set()
            release.wait(5)
            return "done"

        worker = threading.Thread(target=lambda: p.run(slow, "q"))
        worker.start()
        assert entered.wait(5)
        try:
            p.run(lambda _: "second", "q")
        except ProbeError as exc:
            errors.append(exc)
        release.set()
        worker.join(5)
        assert errors and "already in progress" in str(errors[0])

        def nested(_):
            return p.run(lambda _: "inner", "q").answer

        # A ProbeError is a usage error, so it propagates out of run().
        with pytest.raises(ProbeError, match="already in progress"):
            p.run(nested, "q")


def test_runs_work_again_after_a_run_ends_in_any_way():
    with probe(enforce=False) as p:
        crashed = p.run(lambda _: 1 / 0, "q")
        assert isinstance(crashed.exception, ZeroDivisionError)
        with pytest.raises(ProbeError):
            p.run(lambda _: p.run(lambda _: "inner", "q"), "q")
        assert p.run(lambda _: "after", "q").answer == "after"  # the guard was released
