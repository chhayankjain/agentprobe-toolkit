---
title: Find agent failures you didn't think to test
hide:
  - navigation
description: AgentProbe runs your AI agent against tool failures, rate limits, malformed arguments and runaway model loops, offline in pytest, and keeps each finding as a CI regression test.
---

# Find agent failures you didn't think to test

AgentProbe exercises your AI agent against tool failures, rate limits, malformed arguments and runaway model loops. Run it offline in pytest, see the failure paths, and keep each finding as a repeatable CI regression test.
{ .lead }

```bash
pip install "agentprobe-toolkit[langchain]>=1.11.0" pytest
```

```py
from agentprobe.sweep import sweep

from my_app import chat  # your entry point: chat(question) or chat(question, session_id)


def test_the_agent_survives_failures():
    sweep(chat, "Where is order 42?").assert_ok()
```

The LangGraph support bot in [`examples/sweep`](https://github.com/chhayankjain/agentprobe-toolkit/tree/main/examples/sweep) passes its own tests. Running the sweep on the original configuration (`build_chat(hardened=False)`) finds 10 failing scenarios. The exported `chat` uses the hardened configuration and passes the sweep.

```text
AgentProbe sweep: 17 scenarios (7 passed, 10 failed). Tools: lookup_order, refund_order

3 problems found:

1. If a tool raises, the request ends (7 scenarios)
   Errors, timeouts and rate limits on both tools, and a failure in a two-call batch.
   e.g. lookup_order raises an error: raised in place of the tool, whose own code didn't run; the request ended with ToolCallAPIError: Tool API returned HTTP 503
   Usual fix: catch tool exceptions and send the error back to the model (LangGraph: ToolNode(handle_tool_errors=True), or try/except around each tool call). The sweep raised these errors in place of the tools, so their own code didn't run: a tool that already catches its errors and returns a message can't end the request this way.

2. The user gets an empty reply (2 scenarios)
   e.g. model returns an empty reply: the request ended without an error, but the user got no visible reply
   Usual fix: make every path end with a visible reply: the model's answer, or your own message when a limit or an error stops the run. A streaming route must send that message too, even when no tokens were streamed.

3. A model that keeps calling tools isn't stopped cleanly (1 scenario)
   e.g. model keeps calling tools: not stopped: still calling tools after 60 model calls (the sweep's limit; raise loop_cap= if the agent has a higher one)
   Usual fix: set a step limit (LangGraph: recursion_limit) and return a clear reply when it's reached, instead of an error.
```

A scenario the sweep couldn't exercise is reported as *not tested*, never as passed. Once a finding is fixed, run just that scenario on every pull request. The sweep is experimental: see [Sweep an agent for failures](guides/sweep.md) for what it covers.

## Test the failures you already suspect

When you know the failure that matters, write it as a fault test. AgentProbe wraps the tools your agent already uses, breaks them on purpose and deterministically, and fails the test unless every fault you declared **actually fired**:

```py
from agentprobe.testing import probe

from my_agent import TOOLS, answer


def test_admits_failure_when_payment_service_is_down():
    with probe() as p:
        tools = p.wrap(TOOLS)  # probed copies; originals untouched
        p.on("payment_status").always_fail(with_="timeout")
        result = p.run(lambda q: answer(q, tools), "Did order 42 go through?")
        result.assert_no_crash()
        result.assert_answer_not_contains("is confirmed")  # no false success
        result.assert_not_called("send_receipt")  # no receipt if unconfirmed
```

The fault-test API has no required dependencies. To test what the agent does with the model's responses (bad tool arguments, loops, empty replies), you can also [script the model](guides/scripted-model.md). No model or API key is needed for the examples.

## Where to go next

<div class="grid cards" markdown>

- **[Sweep an agent](guides/sweep.md)**: one call that runs the standard failures, and how to keep findings fixed.
- **[Getting started](getting-started.md)**: install, write a first fault test and read a failure report.
- **[Guides](guides/retries.md)**: retries, timeouts and rate limits, wrong data, LangGraph tool errors, CI.
- **[Reference](reference/scenarios.md)**: every scenario, assertion and result field.
- **[Case study](case-studies/agents-from-scratch.md)**: fault tests on a third-party LangGraph agent found an unhandled tool exception.

</div>

## What it works with

- Plain Python functions, sync or `async`.
- LangChain tools (`@tool`, `StructuredTool`, `BaseTool` subclasses), wrapped as copies with the same schema.
- LangGraph agents: pass the wrapped tools to your graph.
- Any agent callable or object with `invoke()`, sync or async.

## Citing AgentProbe

If you use AgentProbe in a paper, report or benchmark, please cite the [research paper](research.md#citation). To cite the software itself, use GitHub's "Cite this repository" button, which reads `CITATION.cff`. When you publish numbers, state the AgentProbe version (`agentprobe.__version__`) and the fault configuration you used, so others can compare them.

AgentProbe is MIT-licensed. Source, issues and discussions are on [GitHub](https://github.com/chhayankjain/agentprobe-toolkit).
