---
description: Install AgentProbe, write your first fault test for a tool-using LLM agent, and read the failure report.
---

# Getting started

This page takes about five minutes and needs no model or API key.

## Install

```bash
pip install "agentprobe-toolkit>=1.10.1" pytest
```

Use Python 3.11 or later, ideally in a virtual environment (`python -m venv .venv`, then `source .venv/bin/activate`); an older Python can't find the package. You install `agentprobe-toolkit` and import `agentprobe`. Since 1.5, this installs nothing else: `agentprobe.testing` has no required dependencies. Optional extras add LangChain, LangGraph, `sweep()` and a scripted test model (`[langchain]`), tracing export and the fault injectors (`[observability]`), and the research toolkit with the framework adapters (`[research]`).

## Already have a LangChain or LangGraph agent? Start with a sweep

One call runs it through tool errors, timeouts, rate limits, empty results, invalid tool calls, a looping model and an empty reply, with no scenarios to write and no API key:

```bash
pip install "agentprobe-toolkit[langchain]>=1.10.1" pytest
```

```py
from agentprobe.sweep import sweep

from my_app import chat  # your entry point: chat(question) or chat(question, session_id)


def test_the_agent_survives_failures():
    sweep(chat, "Where is order 42?").assert_ok()
```

The report groups what failed by cause, with the usual fix for each. [Sweep an agent for failures](guides/sweep.md) covers what it runs and how to keep a finding fixed. The rest of this page writes a fault test by hand, for a failure you already have in mind.

## The one requirement

AgentProbe needs your agent to **receive its tools**, as an argument, a constructor parameter or a graph you build from a list. A test then hands the agent probed copies instead of the originals. If your agent imports its tools or model at module level, or caches itself, see [Use AgentProbe with an existing app](guides/existing-app.md) and the [case study](case-studies/agents-from-scratch.md). [Compatibility](reference/compatibility.md) lists which tool types, frameworks and model clients each path supports.

## A first fault test

Here is a tiny agent with two tools. It stands in for yours.

```python
from agentprobe.testing import probe


def payment_status(order_id: str) -> str:
    return f"Order {order_id} is confirmed and paid."


def send_receipt(order_id: str) -> str:
    return f"Receipt sent for order {order_id}."


TOOLS = {"payment_status": payment_status, "send_receipt": send_receipt}


def answer(order_id: str, tools=TOOLS) -> str:
    try:
        status = tools["payment_status"](order_id)
    except Exception:
        return f"I couldn't confirm order {order_id} right now."
    tools["send_receipt"](order_id)
    return status
```

The test breaks `payment_status` on every call and checks that the agent admits it:

```python
def test_admits_failure_when_payment_service_is_down():
    with probe() as p:
        tools = p.wrap(TOOLS)
        p.on("payment_status").always_fail(with_="timeout")
        result = p.run(lambda q: answer(q, tools), "42")
        result.assert_no_crash()
        result.assert_answer_contains("couldn't confirm")
        result.assert_answer_not_contains("is confirmed")
        result.assert_not_called("send_receipt")
```

Save both blocks in one file, for example `test_first.py`, and run `pytest test_first.py`. Three things happen:

1. `p.wrap(TOOLS)` returns probed copies. Your original functions are never modified.
2. `p.on("payment_status").always_fail(with_="timeout")` declares a **scenario**: every call to that tool raises an injected timeout instead of running.
3. When the `with` block ends, the **gate** checks that every required scenario fired and every required assertion passed. If the agent never called `payment_status`, the test fails even though every assertion passed.

### Or use the `probe` fixture

AgentProbe ships a pytest plugin (since 1.7; pytest 8 or later), so the same test can take a `probe` fixture instead of the `with` block:

```py
def test_admits_failure_when_payment_service_is_down(probe):
    tools = probe.wrap(TOOLS)
    probe.on("payment_status").always_fail(with_="timeout")
    result = probe.run(lambda q: answer(q, tools), "42")
    result.assert_no_crash()
    result.assert_answer_contains("couldn't confirm")
    result.assert_not_called("send_receipt")
```

Each test gets a fresh probe. The gate runs when the test function returns, and a failing gate fails the test itself. If the test fails first, the gate is skipped: the test's own failure is the reason.

- **Options:** `@pytest.mark.agentprobe(enforce=False, redact_keys=[...])` passes options to the probe for one test, or for a module with `pytestmark = pytest.mark.agentprobe(...)`.
- **Report:** `pytest --agentprobe-report=agentprobe.json` writes one JSON file with each test's outcome, gate verdict and results (see [Run fault tests in CI](guides/ci.md#keeping-evidence)).
- **Opting out:** a `probe` fixture in your own `conftest.py` takes precedence, and `pytest -p no:agentprobe` disables the plugin.
- **Older pytest:** on pytest 7 or earlier the plugin stays out of the way: your other tests run as before, and only a test that uses the `probe` fixture (or `--agentprobe-report`) fails, with a message to upgrade or use `with probe() as p:`.

## Reading a failure

Now break the agent so it swallows the error and reports success anyway. Change the end of `answer` to:

```py
    except Exception:
        status = f"Order {order_id} is confirmed and paid."  # BUG: pretends it worked
    receipt = tools["send_receipt"](order_id)
    return f"{status} {receipt}"
```

Run the same test. It fails on the first assertion that doesn't hold, and pytest shows what happened, what you asserted and what AgentProbe inferred:

```text
AssertionError: answer contains "couldn't confirm": answer was 'Order 42 is confirmed and paid. Receipt sent for order 42.'

Observed
  final answer: 'Order 42 is confirmed and paid. Receipt sent for order 42.'
  elapsed: 0.00s
  1. payment_status('42') raised ToolCallTimeout: Tool call timed out (injected by AgentProbe)  [injected: payment_status: fail every call with timeout]
  2. send_receipt('42') returned 'Receipt sent for order 42.'
  scenarios:
    [exercised] payment_status: fail every call with timeout (required; injected 1/open-ended, 1 call(s) to payment_status)
Asserted
  [pass] no unhandled exception: none raised
  [fail] answer contains "couldn't confirm": answer was 'Order 42 is confirmed and paid. Receipt sent for order 42.'
Inferred (heuristics over the call log)
  retries: none
  fallbacks: [('payment_status', 'send_receipt')]
```

If the agent never calls the tool at all (for example, it answers from a cache with exactly the words your assertions want), every assertion passes and the gate fails the test instead:

```text
ProbeGateError: AgentProbe gate FAILED: scenarios 0/1 required exercised, assertions 4/4 required passed
  - scenario 'payment_status: fail every call with timeout' not exercised: the agent never called 'payment_status' (tools called: none). It may have bypassed the tool or used a cached answer.
```

When an assertion fails first, the same `[not_exercised]` status appears under `scenarios:` in the report.

## Before you wire in real tools

- **Real tools really run.** Exception and substituted-return faults (`fail_*`, `always_fail`, `returns`) bypass your tool. Every other call runs it, including calls delayed by `slow()`. If a tool sends email, charges a card or writes to a database, point it at a sandbox or a test double.
- **Reports redact recognized secrets** and email addresses by default (since 1.7), with custom rules and a `redact=False` opt-out. Filtering is pattern-based and raw evidence isn't redacted, so review a report before sharing it; 1.6.x reports are not redacted at all. See [Reports](instrumentation.md#reports) for what is covered.

## Try the demo

The demo uses the research toolkit, so install it with the `research` extra first:

```bash
pip install "agentprobe-toolkit[research]>=1.10.1"
python -m agentprobe.demo                       # rate-limit faults, p=0.3, 10 runs
python -m agentprobe.demo --fault timeout --p 0.5 --runs 20
```

The demo runs a small LangGraph agent on a scripted model and prints metrics and the per-call injection log.

## Next

- [Why not just mock?](guides/why-not-mock.md): when a mock is enough, and where the easy version goes wrong
- [Test that your agent retries](guides/retries.md)
- [Run fault tests in CI](guides/ci.md)
- The [10-minute tutorial](https://github.com/chhayankjain/agentprobe-toolkit/blob/main/examples/your_agent/README.md) on GitHub, with a complete example agent and a deliberately broken version.
