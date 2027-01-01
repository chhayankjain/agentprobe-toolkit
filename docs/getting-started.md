---
description: Install AgentProbe Toolkit, write your first fault test for a tool-using LLM agent, and read the failure report.
---

# Getting started

Run the support bot offline, then try a sweep on your own agent. The examples need no API key.

## Install

```bash
pip install "agentprobe-toolkit>=1.12.0" pytest
```

Use Python 3.11 or later, ideally in a virtual environment (`python -m venv .venv`, then `source .venv/bin/activate`); an older Python can't find the package. You install `agentprobe-toolkit` and import `agentprobe`. Since 1.5, this installs nothing else: `agentprobe.testing` has no required dependencies. The core package includes `sweep()` for apps that call the OpenAI SDK directly. *Since 1.12*, that includes the OpenAI Responses API and the Anthropic SDK. Install the `[langchain]` extra for LangChain and LangGraph, including the scripted LangChain model. The `[observability]` and `[research]` extras add tracing and research tools.

## Sweep your own app

With [uv](https://docs.astral.sh/uv/), one command from the project's folder sweeps your app offline, with no test to write and no new dependency in the project (*since 1.12*). As with any `uv run`, uv may first create or update the project's `.venv` and `uv.lock`:

```bash
uv run --with "agentprobe-toolkit>=1.12" agentprobe sweep my_app:chat "Where is order 42?"
```

`my_app:chat` is the function that answers a question. Without uv, or with a `requirements.txt`, see [Try it from the command line](guides/sweep.md#try-it-from-the-command-line).

## Try the support bot

Run the LangGraph example in a fresh environment without provider credentials. The test supplies a dummy key and AgentProbe Toolkit answers the model requests offline.

```bash
git clone https://github.com/chhayankjain/agentprobe-toolkit.git
cd agentprobe-toolkit
pip install "agentprobe-toolkit[langchain]>=1.12.0" langchain-openai pytest
python -m pytest examples/sweep -v -s
```

In [GitHub Codespaces](https://codespaces.new/chhayankjain/agentprobe-toolkit), wait for setup to finish, then run `.venv/bin/python -m pytest examples/sweep -v -s` in the terminal.

The original bot passes its ordinary tests. The sweep finds twelve failing scenarios. The fixed bot passes all 19.

<details markdown="1">
<summary>Read the original bot’s full report</summary>

```text
AgentProbe sweep: 20 scenarios (7 passed, 12 failed, 1 warning). Tools: lookup_order, refund_order
Tool faults ran on both tools.

4 problems found:

1. If a tool raises, the request ends (7 scenarios)
   Errors, timeouts and rate limits on both tools, and a failure in a two-call batch.
   e.g. lookup_order raises an error: raised in place of the tool, whose own code didn't run; the request ended with ToolCallAPIError: Tool API returned HTTP 503
   Usual fix: catch tool exceptions and send the error back to the model (LangGraph: ToolNode(handle_tool_errors=True), or try/except around each tool call). The sweep raised these errors in place of the tools, so their own code didn't run: a tool that already catches its errors and returns a message can't end the request this way.

2. The user gets an empty reply (4 scenarios)
   e.g. model returns an empty reply: the request ended without an error, but the user got no visible reply
   Usual fix: make every path end with a visible reply: the model's answer, or your own message when a limit or an error stops the run. A streaming route must send that message too, even when no tokens were streamed.

3. A model that keeps calling tools isn't stopped cleanly (1 scenario)
   e.g. model keeps calling tools: not stopped: still calling tools after 60 model calls (the sweep's limit; raise loop_cap= if the agent has a higher one)
   Usual fix: set a step limit (LangGraph: recursion_limit) and return a clear reply when it's reached, instead of an error.

4. The app sends the model a tool call without its result, or a result without its call (1 scenario)
   e.g. model's tool call is cut off at the token limit: the request ended without an error, but the user got no visible reply; with the next question, the app sent the model a call to lookup_order without its result, which OpenAI and Anthropic refuse (HTTP 400)
   Usual fix: add a result for every tool call, also when the tool fails or never ran (an error message will do), and keep each call with its result when you save or trim the conversation.
```

A scenario the sweep couldn't exercise is reported as *not tested*, never as passed. Once a finding is fixed, run just that scenario on every pull request. See [Sweep an agent for failures](guides/sweep.md) for what the sweep covers.

</details>

[See the bot and its fixes](https://github.com/chhayankjain/agentprobe-toolkit/blob/main/examples/sweep/support_bot.py) · [Try a streaming keepalive](guides/streaming-keepalive.md)

## Sweep your own agent

### OpenAI Chat Completions

The core install above is enough for an app that already uses the OpenAI Python SDK. Pass the registry your app uses to look up its tools so the sweep can stub them.

```py
from agentprobe.sweep import sweep
from my_app import chat


def test_the_agent_survives_failures():
    sweep(chat, "Where is order 42?", tools_from=["my_app.tools:TOOLS"]).assert_ok()
```

[See the SDK setup](guides/sweep.md#agents-that-call-the-openai-or-anthropic-sdk-directly) for plain functions and supported endpoints.

### LangChain and LangGraph

One call runs it through tool errors, timeouts, rate limits, empty results, invalid tool calls, a looping model and an empty reply, with no scenarios to write and no API key:

```bash
pip install "agentprobe-toolkit[langchain]>=1.12.0" pytest
```

```py
from agentprobe.sweep import sweep

from my_app import chat  # your entry point: chat(question) or chat(question, session_id)


def test_the_agent_survives_failures():
    sweep(chat, "Where is order 42?").assert_ok()
```

The report groups what failed by cause, with the usual fix for each. [Sweep an agent for failures](guides/sweep.md) covers what it runs and how to keep a finding fixed. The rest of this page writes a fault test by hand, for a failure you already have in mind.

## Write a targeted fault test

For a targeted fault test, your agent needs to **receive its tools**, as an argument, a constructor parameter or a graph you build from a list. A test then hands the agent probed copies instead of the originals. If your agent imports its tools or model at module level, or caches itself, see [Use AgentProbe Toolkit with an existing app](guides/existing-app.md) and the [case study](case-studies/agents-from-scratch.md). [Compatibility](reference/compatibility.md) lists which tool types, frameworks and model clients each path supports.

### A first fault test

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

AgentProbe Toolkit ships a pytest plugin (since 1.7; pytest 8 or later), so the same test can take a `probe` fixture instead of the `with` block:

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

Run the same test. It fails on the first assertion that doesn't hold, and pytest shows what happened, what you asserted and what AgentProbe Toolkit inferred:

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
pip install "agentprobe-toolkit[research]>=1.12.0"
python -m agentprobe.demo                       # rate-limit faults, p=0.3, 10 runs
python -m agentprobe.demo --fault timeout --p 0.5 --runs 20
```

The demo runs a small LangGraph agent on a scripted model and prints metrics and the per-call injection log.

## Next

- [Why not just mock?](guides/why-not-mock.md): when a mock is enough, and where the easy version goes wrong
- [Test that your agent retries](guides/retries.md)
- [Run fault tests in CI](guides/ci.md)
- The [10-minute tutorial](https://github.com/chhayankjain/agentprobe-toolkit/blob/main/examples/your_agent/README.md) on GitHub, with a complete example agent and a deliberately broken version.
