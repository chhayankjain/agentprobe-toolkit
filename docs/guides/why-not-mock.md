---
description: When unittest.mock is enough to test how an LLM agent handles tool failures, and three ways the easy version of a mock test passes while the fault never reached the agent.
---

# Why not just mock?

You can test fault handling with `unittest.mock`. A correctly written mock test patches the object your agent actually calls, makes it fail, and asserts both that the fault happened and what the agent did about it. If you write that every time, a mock is enough.

The easy version is wrong in quiet ways: the test passes, but the fault never reached the agent, or a different fault did. Below are three of them, each with the correct mock fix and the AgentProbe Toolkit version. Every example on this page runs in AgentProbe Toolkit's test suite.

AgentProbe Toolkit has the same basic requirement as a mock: the agent has to use the tools you hand it. What it adds is that a mistake shows up. A test fails if a declared fault never fired, and its report says exactly what was injected and how often.

## 1. The patch never lands

Agents and frameworks often keep their own reference to a tool: a dict built at import, a tool object, a graph compiled once. Patching the tool's *name* then changes nothing the agent calls.

```python
from unittest.mock import Mock, patch

import pytest

from agentprobe.testing import ProbeGateError, probe


def payment_status(order_id: str) -> str:
    return "confirmed"


class Agent:
    """Keeps its own reference to the tool, like a graph compiled at import."""

    def __init__(self, tools=None):
        self.tools = tools or {"payment_status": payment_status}

    def answer(self, order_id: str) -> str:
        status = self.tools["payment_status"](order_id)  # no retry: a timeout escapes
        return f"Order {order_id} is {status}."


agent = Agent()
```

The easy test checks that the agent recovers from one timeout. It patches the module-level name, which is what `patch("shop.payment_status")` does in your code:

```python
def test_easy_mock_passes_without_any_fault():
    flaky = Mock(side_effect=[TimeoutError(), "confirmed"])
    with patch.dict(globals(), payment_status=flaky):  # like patch("shop.payment_status")
        assert "confirmed" in agent.answer("42")  # passes: the real tool ran
    assert flaky.call_count == 0  # the fault never happened
```

The agent has no retry at all, and the test still passes. **The mock fix:** patch the reference the agent uses, and assert the call count too. Now the missing retry shows:

```python
def test_mock_on_the_agents_reference_catches_it():
    flaky = Mock(side_effect=[TimeoutError(), "confirmed"])
    with patch.dict(agent.tools, payment_status=flaky):
        with pytest.raises(TimeoutError):  # no retry: the agent crashes
            agent.answer("42")
    assert flaky.call_count == 1
```

**With AgentProbe Toolkit**, the same mistake (probed copies the agent never sees) fails the test instead of passing, because the declared fault never fired:

```python
def test_agentprobe_reports_the_fault_never_fired():
    with pytest.raises(ProbeGateError, match="not exercised"):
        with probe() as p:
            p.wrap({"payment_status": payment_status})  # copies the agent never uses
            p.on("payment_status").fail_first(1, with_="timeout")
            result = p.run(agent.answer, "42")
            result.assert_answer_contains("confirmed")  # passes, but the gate fails
```

Handing the agent the probed copies shows the missing retry, as the correct mock does:

```python
def test_agentprobe_with_probed_copies_catches_it():
    with pytest.raises(AssertionError, match="no unhandled exception"):
        with probe() as p:
            probed_agent = Agent(p.wrap({"payment_status": payment_status}))
            p.on("payment_status").fail_first(1, with_="timeout")
            result = p.run(probed_agent.answer, "42")
            result.assert_no_crash()
```

## 2. The agent skips the tool

An agent that answers from a cache, or from an earlier result in its context, can pass an outcome check without ever meeting the fault.

```python
CACHE = {"42": "confirmed"}


def cached_answer(order_id: str, tools) -> str:
    if order_id in CACHE:  # never calls the tool for this order
        return f"Order {order_id} is {CACHE[order_id]}."
    status = tools["payment_status"](order_id)
    return f"Order {order_id} is {status}."


def test_easy_mock_passes_on_a_cached_answer():
    flaky = Mock(side_effect=[TimeoutError(), "confirmed"])
    assert "confirmed" in cached_answer("42", {"payment_status": flaky})  # passes
```

**The mock fix:** also assert that the tool was called as often as the scenario needs. That's a second assertion to remember in every test:

```python
def test_mock_with_a_call_count_catches_it():
    flaky = Mock(side_effect=[TimeoutError(), "confirmed"])
    assert "confirmed" in cached_answer("42", {"payment_status": flaky})
    with pytest.raises(AssertionError):  # the check this scenario needs fails, as it should
        assert flaky.call_count == 2
```

**With AgentProbe Toolkit** there is nothing extra to remember: every declared fault is required to fire unless you mark it `required=False`.

```python
def test_agentprobe_fails_a_skipped_tool():
    with pytest.raises(ProbeGateError, match="never called 'payment_status'"):
        with probe() as p:
            tools = p.wrap({"payment_status": payment_status})
            p.on("payment_status").fail_first(1, with_="timeout")
            result = p.run(lambda q: cached_answer(q, tools), "42")
            result.assert_answer_contains("confirmed")
```

## 3. A different fault than the one you meant

`side_effect` with a list returns or raises one item per call, and raises `StopIteration` once the list runs out. An agent with a broad `except Exception` swallows that too, so a test meant for "the service is down" can pass while testing "one timeout, then a broken mock".

```python
def careful_answer(order_id: str, tools) -> str:
    for _ in range(3):  # up to three attempts
        try:
            return f"Order {order_id} is {tools['payment_status'](order_id)}."
        except Exception:
            continue
    return f"I couldn't confirm order {order_id} right now."


def test_easy_mock_tests_a_different_fault():
    down = Mock(side_effect=[TimeoutError()])  # meant: every call times out
    answer = careful_answer("42", {"payment_status": down})
    assert "couldn't confirm" in answer  # passes...
    assert down.call_count == 3  # ...but calls 2 and 3 raised StopIteration, not a timeout
```

**The mock fix:** pass an exception instance, not a list, so every call raises it: `Mock(side_effect=TimeoutError())`. **With AgentProbe Toolkit**, the scenario says what it does, and the report counts every injection:

```python
def test_agentprobe_injects_the_fault_you_named():
    with probe() as p:
        tools = p.wrap({"payment_status": payment_status})
        p.on("payment_status").always_fail(with_="timeout")
        result = p.run(lambda q: careful_answer(q, tools), "42")
        result.assert_answer_contains("couldn't confirm")
        result.assert_called_times("payment_status", 3)
    assert "injected 3/open-ended" in result.summary()
```

## When a mock is enough

- You unit-test one function that takes its tool as an argument, and you assert the call count and the outcome.
- You don't need a report of what was injected, or a JSON record for CI.

AgentProbe Toolkit earns its place when tests run a real agent or framework, when several tools and faults are involved, and when you want a test to fail by default if a fault didn't happen, rather than relying on every test remembering to check.
