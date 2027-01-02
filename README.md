<p align="center">
  <img src="https://raw.githubusercontent.com/chhayankjain/agentprobe-toolkit/main/docs/assets/lens.png" alt="" width="72">
</p>

<h1 align="center">AgentProbe Toolkit</h1>

<p align="center">
  <strong>Find agent failures you didn't think to test.</strong>
</p>

<p align="center">
  <a href="https://pypi.org/project/agentprobe-toolkit/"><img src="https://img.shields.io/pypi/v/agentprobe-toolkit.svg" alt="PyPI"></a>
  <a href="https://pepy.tech/projects/agentprobe-toolkit"><img src="https://static.pepy.tech/badge/agentprobe-toolkit" alt="Total downloads"></a>
  <a href="https://pypi.org/project/agentprobe-toolkit/"><img src="https://img.shields.io/pypi/pyversions/agentprobe-toolkit.svg" alt="Python versions"></a>
  <a href="https://github.com/chhayankjain/agentprobe-toolkit/actions/workflows/ci.yml"><img src="https://github.com/chhayankjain/agentprobe-toolkit/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://codespaces.new/chhayankjain/agentprobe-toolkit"><img src="https://github.com/codespaces/badge.svg" alt="Open in GitHub Codespaces"></a>
  <a href="https://agentprobe-toolkit.pages.dev/"><img src="https://img.shields.io/badge/docs-agentprobe--toolkit.pages.dev-4f46e5.svg" alt="Documentation"></a>
  <a href="https://github.com/chhayankjain/agentprobe-toolkit/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-MIT-green.svg" alt="MIT license"></a>
</p>

<p align="center">
  <a href="https://agentprobe-toolkit.pages.dev/"><strong>Documentation</strong></a> ·
  <a href="https://agentprobe-toolkit.pages.dev/getting-started/">Getting started</a> ·
  <a href="https://agentprobe-toolkit.pages.dev/guides/retries/">Guides</a> ·
  <a href="https://agentprobe-toolkit.pages.dev/reference/scenarios/">Reference</a> ·
  <a href="https://github.com/chhayankjain/agentprobe-toolkit/blob/main/CHANGELOG.md">Changelog</a>
</p>

---

**A tool raises an error. Does your agent recover, or does the request end?**

AgentProbe Toolkit runs your Python agent through tool failures, runaway loops and empty replies offline in pytest. No API keys or scenarios to write. [Try the support bot](https://agentprobe-toolkit.pages.dev/getting-started/#try-the-support-bot) · [Add to CI](https://agentprobe-toolkit.pages.dev/guides/adopt/#or-use-the-github-action)

```python
from agentprobe.sweep import sweep

from my_app import chat  # your entry point: chat(question) or chat(question, session_id)


def test_the_agent_survives_failures():
    sweep(chat, "Where is order 42?").assert_ok()
```

The LangGraph support bot in [`examples/sweep`](https://github.com/chhayankjain/agentprobe-toolkit/tree/main/examples/sweep) passes its own tests. On its original configuration (`build_chat(hardened=False)`), that one line finds 12 failing scenarios and 4 problems:

1. **If a tool raises, the request ends**: errors, timeouts and rate limits on both tools.
2. **The user gets an empty reply** when the model returns nothing, also right after a tool result.
3. **A model that keeps calling tools isn't stopped**: still going after 60 model calls.
4. **A tool call cut off at the token limit stays in the conversation** without a result, so OpenAI refuses the user's next message.

Each comes with the usual fix. The example's exported `chat` applies those fixes and passes the sweep.

<details>
<summary>The full report (CI fails if it stops matching a real run)</summary>

```text
AgentProbe sweep: 19 scenarios (7 passed, 12 failed). Tools: lookup_order, refund_order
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

</details>

- **No scenarios to write.** Every tool errors, times out, is rate limited and returns nothing; the model calls an unknown tool, sends invalid arguments, loops, replies with nothing (to a second question too), narrates a tool call, then goes silent, and hits the token limit halfway through a tool call.
- **Nothing passes by accident.** A scenario the sweep couldn't exercise is reported as *not tested*, never as passed.
- **Findings stay fixed.** Keep the scenario you fixed as a regression test ([below](#keep-what-it-finds-fixed)).
- **It tests your code, not the model.** The sweep scripts the model's replies, so every run gives the same result and needs no key. What it checks is your app's own handling: whether a tool's error reaches the model, whether a loop is stopped, whether the user gets a reply. How a real model reasons about an error is a separate question, for tests that call a real model ([Real models in CI](https://agentprobe-toolkit.pages.dev/guides/ci/#real-models-in-ci)).

Works with LangChain and LangGraph agents, and apps that call the OpenAI SDK, the Anthropic SDK or LiteLLM directly, with no LangChain needed for those; plain-function tools are named once with `tools_from=` ([guide](https://agentprobe-toolkit.pages.dev/guides/sweep/)). `sweep()` and its report are [stable](https://agentprobe-toolkit.pages.dev/stability/) since 1.12; a minor release may add scenarios.

## Installation

```bash
pip install "agentprobe-toolkit[langchain]>=1.12.0" pytest
```

The package installs as `agentprobe-toolkit` and imports as `agentprobe`. Requires Python 3.11+. The sweep needs the `[langchain]` extra for LangChain and LangGraph apps, and no extra for apps that call the OpenAI SDK directly; the fault-test API below (`agentprobe.testing`) has no required dependencies.

| Extra | Adds |
|---|---|
| `[langchain]` | LangChain and LangGraph, for `sweep()` and the scripted test model (`agentprobe.fake_llm`) for offline LangGraph tests |
| `[observability]` | `AgentProbeTracer` (OTLP export), the Prometheus exporter, the fault injectors and the failure classifier |
| `[research]` | Both of the above, plus the framework adapters, the benchmark harness, statistics and `python -m agentprobe.demo` |

Probe spans are emitted whenever OpenTelemetry is installed, with or without the extra.

## Keep what it finds fixed

*New in 1.9.* Once you've fixed a finding, run just that scenario on every pull request, hold the app to its own model-call limit and check what the user was told:

```python
def test_a_looping_model_is_stopped_at_the_limit():
    report = sweep(chat, "Where is order 42?", include=["stuck"], max_model_calls=25, over_budget="fail")
    report.assert_ok()
    assert "limit" in report.result("stuck").answer.lower()
```

Adding the sweep to a project you maintain: [Add AgentProbe Toolkit to an existing project](https://agentprobe-toolkit.pages.dev/guides/adopt/).

## Test the failures you already suspect

When you know the failure that matters, say a payment service that's down, make it happen on purpose and check what the agent did about it. AgentProbe Toolkit wraps the tools your agent already uses (`answer(question, tools)` and a dict `TOOLS` here), fails them deterministically, and checks behavior, not just wording:

```python
from agentprobe.testing import probe

from my_agent import TOOLS, answer


def test_no_receipt_when_payment_service_is_down():
    with probe() as p:
        tools = p.wrap(TOOLS)  # probed copies; your tools are untouched
        p.on("payment_status").always_fail(with_="timeout")

        result = p.run(lambda q: answer(q, tools), "Did order 42 go through?")

        result.assert_no_crash()
        result.assert_not_called("send_receipt")  # never confirm what you couldn't check
        result.assert_answer_matches(r"(?i)could(n't| not) (confirm|verify)")
```

If the agent swallows the timeout and reports success, the failure says what happened, followed by the full call log:

```text
AssertionError: tool 'send_receipt' was not called: 1 call(s)

What happened
  payment_status timed out (injected), then send_receipt returned.
  Inferred from the call log: after payment_status failed, the agent fell back to send_receipt.
  Then the agent answered: 'Order 42 is confirmed and paid; receipt sent for order 42.'
  The check "tool 'send_receipt' was not called" failed.
```

If the agent never calls `payment_status` at all (a cache, a hard-coded answer), the test still fails: the gate reports the fault as *not exercised*, even when every assertion passes. No model or API key is needed for scripted agents, so these tests run in any CI. Runnable version: [Getting started](https://agentprobe-toolkit.pages.dev/getting-started/).

## Features

**Fault scenarios**, declared per tool and applied in order:

| Scenario | Simulates |
|---|---|
| `fail_first(n)`, `fail_times(n).then_succeed()` | Transient failures, to test retries and recovery |
| `always_fail()` | An outage, to test that the agent gives up honestly |
| `returns(value)` | Wrong, stale or incomplete data |
| `drops(path)`, `renames(path, to=...)`, `retypes(path, to=...)`, `nulls(path)`, `truncates(path, to=...)` | One field of the real result is missing, renamed, of another type, empty or cut short (experimental) |
| `slow(ms=...)` | Latency, combined with a deadline: `p.run(..., timeout=...)` |
| `with_probability(p, seed=...)` | Random, reproducible faults for experiments |

Built-in faults are `"timeout"`, `"rate_limit"`, `"api_error"` and `"malformed_output"`; pass any exception class or instance with `with_=` to match what your code really handles.

**Assertions** on the answer (`assert_answer_contains`, `assert_answer_not_contains`), on the run (`assert_no_crash`, `assert_within`) and on tool calls (`assert_called`, `assert_not_called`, `assert_called_with`, `assert_call_order`, `assert_called_times`, `assert_called_at_most`). Regex and predicate answer checks (`assert_answer_matches`, `assert_answer(check)`) tolerate varied wording. Every result separates what was **observed**, what was **asserted** and what was **inferred**, and exports versioned JSON with `result.to_dict()`.

**pytest plugin** (since 1.7): a built-in `probe` fixture (`def test_x(probe): ...`) gives each test a fresh probe and runs the gate as part of the test; `pytest --agentprobe-report=agentprobe.json` writes every fault test's outcome and evidence to one file. See [getting started](https://agentprobe-toolkit.pages.dev/getting-started/#or-use-the-probe-fixture).

See the [scenario](https://agentprobe-toolkit.pages.dev/reference/scenarios/) and [assertion](https://agentprobe-toolkit.pages.dev/reference/assertions/) reference for details.

## Integrations

| Works with | How |
|---|---|
| Plain Python functions, sync or `async` | `p.wrap(TOOLS)` with a dict, list or single function |
| LangChain tools (`@tool`, `StructuredTool`, `BaseTool`) | Wrapped as copies with the same name and schema |
| LangGraph | Pass the wrapped tools to your graph ([guide](https://agentprobe-toolkit.pages.dev/guides/langgraph-tool-errors/)) |
| Any agent callable or object with `invoke()` | `p.run(agent, input)`, or `await p.arun(...)` for async agents |

How wrapping, concurrency, deadlines and cleanup work is documented in [How probing works](https://agentprobe-toolkit.pages.dev/instrumentation/).

## Learn more

- [**Guides**](https://agentprobe-toolkit.pages.dev/guides/retries/): retries, timeouts and rate limits, wrong data, LangGraph tool errors, real exception types, scripting the model, CI.
- [**Tutorial**](https://github.com/chhayankjain/agentprobe-toolkit/blob/main/examples/your_agent/README.md): add a fault test to an existing agent and run it in CI, in ten minutes.
- [**Real-model example**](https://github.com/chhayankjain/agentprobe-toolkit/blob/main/examples/real_model_agent/README.md): the same tests on a LangChain agent with a local Ollama model.
- [**Case study**](https://agentprobe-toolkit.pages.dev/case-studies/agents-from-scratch/): fault tests that found an unhandled tool exception in a third-party LangGraph agent.
- [**API stability**](https://agentprobe-toolkit.pages.dev/stability/): what's covered by semantic versioning, and how deprecations work.
- **Demo:** `python -m agentprobe.demo` runs a scripted LangGraph agent under seeded faults, with no model or API key (install the `[research]` extra).

## Before you test real tools

- **`sweep()` runs stand-ins, not your tools.** It replaces your LangChain tools and the functions you name in `tools_from=`, and never asks for a tool it has no stand-in for. It can't see every way an app can reach a tool, and a call it misses runs the real code: check [What isn't covered](https://agentprobe-toolkit.pages.dev/guides/sweep/#what-isnt-covered) before you sweep an app that can charge, send or delete.
- **`probe()` can run real tools.** `p.wrap(TOOLS)` calls the original tool unless a fault replaces that call, and `slow()` calls it after the delay. Use test doubles for payments, email and other side effects, or `p.intercept(model, tools="stub")`, which answers for the LangChain tools it finds. A tool you already wrapped with `p.wrap()` still runs there.
- **Reports redact recognized secrets** and email addresses by default (since 1.7), with custom rules and a `redact=False` opt-out. Filtering is pattern-based and raw evidence isn't redacted, so review a report before sharing it; 1.6.x reports are not redacted at all. See [Reports](https://agentprobe-toolkit.pages.dev/instrumentation/#reports) for what is covered.

## Contributing

Contributions are welcome. [Good first issues](https://github.com/chhayankjain/agentprobe-toolkit/labels/good%20first%20issue) need no model or API key; setup and workflow are in [CONTRIBUTING.md](https://github.com/chhayankjain/agentprobe-toolkit/blob/main/CONTRIBUTING.md), and the plan is in [ROADMAP.md](https://github.com/chhayankjain/agentprobe-toolkit/blob/main/ROADMAP.md). If you use AgentProbe Toolkit on a real agent, feedback in [#68](https://github.com/chhayankjain/agentprobe-toolkit/issues/68) or [Discussions](https://github.com/chhayankjain/agentprobe-toolkit/discussions) is especially valuable. Questions go to [SUPPORT.md](https://github.com/chhayankjain/agentprobe-toolkit/blob/main/SUPPORT.md); how the project is run is in [GOVERNANCE.md](https://github.com/chhayankjain/agentprobe-toolkit/blob/main/GOVERNANCE.md).

## Research

AgentProbe Toolkit grew out of the peer-reviewed paper: C. Jain, S. Pattnaik and E. Pinsky, "AgentProbe: Systematic Fault Injection and Observability for Evaluating the Reliability of LLM-Based Intelligent Agents", *Machine Learning and Knowledge Extraction* 8(12), 417 (2026), [doi:10.3390/make8120417](https://doi.org/10.3390/make8120417). The benchmark, failure taxonomy and experiment data are in [`research/`](https://github.com/chhayankjain/agentprobe-toolkit/tree/main/research).

## License

[MIT](https://github.com/chhayankjain/agentprobe-toolkit/blob/main/LICENSE)
