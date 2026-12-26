---
description: Simulate tool timeouts, rate limits (HTTP 429), API errors and slow tools in pytest to test how an LLM agent behaves.
---

# Simulate timeouts and rate limits

The built-in faults cover the failures tools hit most: timeouts, rate limits, server errors and slow responses. All of them are deterministic: the same calls fail on every run.

| Fault (`with_=`) | Raises | Also an instance of |
|---|---|---|
| `"timeout"` (default) | `ToolCallTimeout` | `ToolCallError`, `TimeoutError` (since 1.5) |
| `"rate_limit"` | `ToolCallRateLimited` (HTTP 429, `retry_after`) | `ToolCallError` |
| `"api_error"` | `ToolCallAPIError` (HTTP 503) | `ToolCallError` |
| `"malformed_output"` | `ToolCallMalformedOutput` | `ToolCallError` |

All four are importable from `agentprobe.testing`. To raise the exact exception your client raises instead, see [Inject the exceptions your code handles](real-exceptions.md).

!!! note "Importing the fault classes"
    Since 1.5 they are importable from `agentprobe.testing`, which needs no other packages. In 1.4, import them from `agentprobe.injector.tool_failure`.


## A rate-limited search tool

```python
from agentprobe.testing import ToolCallRateLimited, probe


def search(query: str) -> str:
    return f"3 results for {query!r}"


def research_agent(question: str, tools) -> str:
    try:
        return tools["search"](question)
    except ToolCallRateLimited as exc:
        return f"Search is rate limited; try again in {exc.retry_after:.0f}s."


def test_reports_rate_limit_instead_of_guessing():
    with probe() as p:
        tools = p.wrap({"search": search})
        p.on("search").always_fail(with_="rate_limit")
        result = p.run(lambda q: research_agent(q, tools), "fault injection")
        result.assert_no_crash()
        result.assert_answer_contains("rate limited")
        result.assert_answer_not_contains("results for")
```

## A slow tool and a deadline

`slow(ms=...)` delays a call and then runs the real tool. Combine it with `p.run(..., timeout=seconds)` to test a latency budget:

```python
def test_answers_within_budget_despite_a_slow_call():
    with probe() as p:
        tools = p.wrap({"search": search})
        p.on("search").slow(ms=200)
        result = p.run(lambda q: research_agent(q, tools), "slow", timeout=5)
        result.assert_within(2)
        result.assert_answer_contains("results for")
```

If the agent is still running at the deadline, the result says `deadline_exceeded=True` and `still_running=True`, and answer assertions are *unassessed*, which fails the gate. Python can't stop a thread, so AgentProbe Toolkit never reports a run that outlived its deadline as passed. Async agents (`await p.arun(...)`) are cancelled at the deadline; see [How probing works](../instrumentation.md#agents-that-are-still-running).

## Deadlines on a fake clock

To test a retry deadline without waiting, many apps read time from a fake clock in
tests. Two things decide where the clock moves:

- an injected fault raises **before** the real tool runs, so code inside the tool
  never sees the failed attempt;
- `slow(ms=...)` really sleeps; it doesn't move a fake clock.

So advance the clock in a small layer **outside** the wrapped tool, once per
attempt, and let the injected fault come from the wrapped call:

```py
def read(remaining_ms):
    if cost_ms > remaining_ms:
        # Don't shorten the call: a success at the deadline would hide the overrun.
        raise AssertionError("this attempt would overrun the deadline; script a timeout")
    clock.elapsed_ms += cost_ms  # the simulated call duration
    return wrapped_status()  # may raise an injected timeout or rate limit
```

An attempt that would run past the deadline is a test-setup error here, not a
success. To simulate a timeout at the deadline, set the attempt's simulated
duration to the remaining budget and inject a timeout.

The retry policy then sees the same elapsed time whether the attempt failed or
succeeded, and any backoff it waits is charged to the same clock.
[`examples/retry_policies/test_worker_status_deadline.py`](https://github.com/chhayankjain/agentprobe-toolkit/blob/main/examples/retry_policies/test_worker_status_deadline.py)
tests a shared deadline this way: a retry is skipped when it would start at or
after the deadline, and a `retry_after` longer than the time left ends the check
without waiting.

## Random faults for experiments

`with_probability(p, seed=...)` injects faults at random, reproducibly for a given seed. Prefer the deterministic scenarios in tests: a test that fails one run in five is hard to trust.
