<p align="center">
  <img src="https://raw.githubusercontent.com/chhayankjain/agentprobe-toolkit/main/docs/assets/logo.svg" alt="" width="72">
</p>

<h1 align="center">AgentProbe</h1>

<p align="center">
  <strong>Find agent failures you didn't think to test.</strong>
</p>

<p align="center">
  <a href="https://pypi.org/project/agentprobe-toolkit/"><img src="https://img.shields.io/pypi/v/agentprobe-toolkit.svg" alt="PyPI"></a>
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

AgentProbe exercises your AI agent against tool failures, rate limits, malformed arguments and runaway model loops. Run it offline in pytest, see the failure paths, and keep each finding as a repeatable CI regression test.

```python
from agentprobe.sweep import sweep

from my_app import chat  # your entry point: chat(question) or chat(question, session_id)


def test_the_agent_survives_failures():
    sweep(chat, "Where is order 42?").assert_ok()
```

The LangGraph support bot in [`examples/sweep`](https://github.com/chhayankjain/agentprobe-toolkit/tree/main/examples/sweep) passes its own tests. Running the sweep on the original configuration (`build_chat(hardened=False)`) finds 9 failing scenarios. The exported `chat` uses the hardened configuration and passes the sweep.

```text
AgentProbe sweep: 16 scenarios (7 passed, 9 failed). Tools: lookup_order, refund_order

3 problems found:

1. If a tool raises, the request ends (7 scenarios)
   Errors, timeouts and rate limits on both tools, and a failure in a two-call batch.
   e.g. lookup_order raises an error: raised in place of the tool, whose own code didn't run; the request ended with ToolCallAPIError: Tool API returned HTTP 503
   Usual fix: catch tool exceptions and send the error back to the model (LangGraph: ToolNode(handle_tool_errors=True), or try/except around each tool call). The sweep raised these errors in place of the tools, so their own code didn't run: a tool that already catches its errors and returns a message can't end the request this way.

2. A model that keeps calling tools isn't stopped cleanly (1 scenario)
   e.g. model keeps calling tools: not stopped: still calling tools after 60 model calls
   Usual fix: set a step limit (LangGraph: recursion_limit) and return a clear reply when it's reached, instead of an error.

3. The user gets an empty reply (1 scenario)
   e.g. model returns an empty reply: handled; the user got no visible reply
   Usual fix: make every path end with a visible reply: the model's answer, or your own message when a limit or an error stops the run. A streaming route must send that message too, even when no tokens were streamed.
```

This output is real: CI runs the example and fails if this block stops matching it.

- **No scenarios to write.** Every tool is made to error, time out, hit a rate limit and return nothing; the model calls an unknown tool, sends invalid arguments, loops and replies with nothing.
- **Offline, no API key.** The sweep answers supported model requests and stubs registered tools. Register plain functions with `tools_from=` before running it. Some provider classes want a dummy key at construction.
- **Nothing passes by accident.** A scenario the sweep couldn't exercise is reported as *not tested*, never as passed.
- **Findings stay fixed.** Run just the scenario you fixed on every pull request ([below](#keep-what-it-finds-fixed)).

The sweep works with LangChain and LangGraph agents and apps that call the OpenAI Python SDK directly. Most apps need no changes; tools that are plain functions are named once with `tools_from=` ([guide](https://agentprobe-toolkit.pages.dev/guides/sweep/)). *Experimental since 1.8: names, checks and output may change.*

## Installation

```bash
pip install "agentprobe-toolkit[langchain]>=1.9.1" pytest
```

The package installs as `agentprobe-toolkit` and imports as `agentprobe`. Requires Python 3.11+. The sweep needs the `[langchain]` extra; the fault-test API below (`agentprobe.testing`) has no required dependencies.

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

Adding the sweep to a project you maintain: [Add AgentProbe to an existing project](https://agentprobe-toolkit.pages.dev/guides/adopt/).

## Test the failures you already suspect

When you know the failure that matters, say a payment service that's down, write it as a fault test. AgentProbe wraps the tools your agent already uses, makes them fail on purpose and deterministically, and checks what the agent did about it. Given an agent `answer(question, tools)` and a dict `TOOLS` of the functions it calls, this test checks that the agent admits the outage instead of claiming success:

```python
from agentprobe.testing import probe

from my_agent import TOOLS, answer


def test_admits_failure_when_payment_service_is_down():
    with probe() as p:
        tools = p.wrap(TOOLS)  # probed copies; your tools are untouched
        p.on("payment_status").always_fail(with_="timeout")

        result = p.run(lambda q: answer(q, tools), "Did order 42 go through?")

        result.assert_no_crash()
        result.assert_answer_not_contains("is confirmed")
        result.assert_answer_contains("couldn't confirm")
        result.assert_not_called("send_receipt")
```

Run it with `pytest`. If the agent swallows the error and reports success, the failure shows what happened, what was asserted and what was inferred:

```text
AssertionError: answer does not contain 'is confirmed': answer was 'Order 42 is confirmed and paid; receipt sent for order 42.'

Observed
  final answer: 'Order 42 is confirmed and paid; receipt sent for order 42.'
  elapsed: 0.00s
  1. payment_status('42') raised ToolCallTimeout: Tool call timed out (injected by AgentProbe)  [injected: payment_status: fail every call with timeout]
  2. send_receipt('42') returned 'receipt sent for order 42'
  scenarios:
    [exercised] payment_status: fail every call with timeout (required; injected 1/open-ended, 1 call(s) to payment_status)
Asserted
  [pass] no unhandled exception: none raised
  [fail] answer does not contain 'is confirmed': answer was 'Order 42 is confirmed and paid; receipt sent for order 42.'
Inferred (heuristics over the call log)
  retries: none
  fallbacks: [('payment_status', 'send_receipt')]
```

If the agent never calls `payment_status` at all (a cache, a hard-coded answer), the test still fails: AgentProbe's gate reports the scenario as *not exercised*, even when every assertion passes.

- **Deterministic.** The faults you declare fire on the calls you name, every run, without waiting for a real outage.
- **Non-invasive.** Your agent and tools run unchanged; AgentProbe steps in only at the tool boundary, on copies of your tools.
- **Model-side failures too.** Script model responses (bad tool arguments, unknown tools, loops, empty replies) and inject offline OpenAI or Anthropic rate-limit and timeout errors. *Scripted responses since 1.6; provider faults since 1.8.*
- **Just pytest.** No model, API key or service is needed for scripted agents, so fault tests run in any CI.

The example imports your own agent. For a complete runnable example with no model or API key, follow [Getting started](https://agentprobe-toolkit.pages.dev/getting-started/).

### See the difference in one command

From a clone, `cd examples/your_agent && python demo.py` runs three checks while the payment service times out on every call. The agent is a stand-in with a deliberate bug, not a language model, so this shows a failure mode, not measured model behavior:

```text
1. Broken agent, check only for crashes
    answer: 'Order 42 is confirmed and paid; receipt sent for order 42.'
    PASS

2. Broken agent, check the fault fired and the outcome
    FAIL: answer contains "couldn't confirm": answer was 'Order 42 is confirmed and paid; receipt sent for order 42.'

3. Fixed agent, same check as 2
    answer: "I couldn't confirm the payment for order 42 right now. Please try again in a few minutes."
    PASS
```

Check 1 asserts only that the agent didn't crash (AgentProbe's gate still confirms the fault fired), and it lets the false "confirmed" through. Check 2 catches it: AgentProbe injects the fault into the tool the agent actually calls, checks the outcome, and fails the test if the fault never reached the agent.

## Features

**Fault scenarios**, declared per tool and applied in order:

| Scenario | Simulates |
|---|---|
| `fail_first(n)`, `fail_times(n).then_succeed()` | Transient failures, to test retries and recovery |
| `always_fail()` | An outage, to test that the agent gives up honestly |
| `returns(value)` | Wrong, stale or incomplete data |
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

- **Real tools run.** Exception and substituted-return faults bypass the original tool. Other calls, including calls delayed by `slow()`, execute it. Use sandboxes or test doubles for payments, email and other side effects.
- **Reports redact recognized secrets** and email addresses by default (since 1.7), with custom rules and a `redact=False` opt-out. Filtering is pattern-based and raw evidence isn't redacted, so review a report before sharing it; 1.6.x reports are not redacted at all. See [Reports](https://agentprobe-toolkit.pages.dev/instrumentation/#reports) for what is covered.

## Contributing

Contributions are welcome. [Good first issues](https://github.com/chhayankjain/agentprobe-toolkit/labels/good%20first%20issue) need no model or API key; setup and workflow are in [CONTRIBUTING.md](https://github.com/chhayankjain/agentprobe-toolkit/blob/main/CONTRIBUTING.md), and the plan is in [ROADMAP.md](https://github.com/chhayankjain/agentprobe-toolkit/blob/main/ROADMAP.md). If you use AgentProbe on a real agent, feedback in [#68](https://github.com/chhayankjain/agentprobe-toolkit/issues/68) or [Discussions](https://github.com/chhayankjain/agentprobe-toolkit/discussions) is especially valuable. Questions go to [SUPPORT.md](https://github.com/chhayankjain/agentprobe-toolkit/blob/main/SUPPORT.md); how the project is run is in [GOVERNANCE.md](https://github.com/chhayankjain/agentprobe-toolkit/blob/main/GOVERNANCE.md).

## Research

AgentProbe began as the toolkit behind the paper *AgentProbe: Systematic Fault Injection and Observability for Evaluating the Reliability of LLM-Based Intelligent Agents*, published in *Machine Learning and Knowledge Extraction* (MAKE, MDPI, 2026; [doi:10.3390/make8120417](https://doi.org/10.3390/make8120417)). The benchmark, failure taxonomy, experiment data and reproduction steps are in [`research/`](https://github.com/chhayankjain/agentprobe-toolkit/tree/main/research).

```bibtex
@article{jain2026agentprobe,
  title={AgentProbe: Systematic Fault Injection and Observability for Evaluating the Reliability of LLM-Based Intelligent Agents},
  author={Jain, Chhayank and Pattnaik, Sarthak and Pinsky, Eugene},
  journal={Machine Learning and Knowledge Extraction},
  volume={8},
  number={12},
  pages={417},
  year={2026},
  publisher={MDPI},
  doi={10.3390/make8120417}
}
```

## License

[MIT](https://github.com/chhayankjain/agentprobe-toolkit/blob/main/LICENSE)
