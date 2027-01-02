---
description: Reference for AgentProbe Toolkit assertions and ProbeResult - answer checks, crash and deadline checks, tool-call checks, the call log, the gate and JSON reports.
---

# Assertions and results

`p.run(agent, input)` returns a `ProbeResult`. Its assertions raise `AssertionError` immediately **and** are recorded, so the gate at the end of the `with` block still fails the test if you catch one. Every assertion returns the result, so you can chain them.

## Outcome assertions

| Assertion | Passes when |
|---|---|
| `assert_answer_contains(text, *, case_sensitive=False)` | The agent produced an answer containing *text* |
| `assert_answer_not_contains(text, *, case_sensitive=False)` | The agent produced an answer **without** *text*. A crash, `None` or a blank answer never passes |
| `assert_answer_matches(pattern, *, flags=0)` | A regular expression matches somewhere in the answer (`re.search`; case-sensitive unless `flags=re.IGNORECASE` or `(?i)`). *Since 1.5* |
| `assert_answer_not_matches(pattern, *, flags=0)` | The pattern matches nowhere in the answer. A crash, `None` or a blank answer never passes. *Since 1.5* |
| `assert_answer(check, description=None)` | `check(answer)` returns a truthy value. If `check` raises, or returns an awaitable (an `async def` check) or an iterator (a generator or async generator check, `map(...)`, `iter(...)`), the assertion fails: iterator results aren't evaluated as predicates, and a generator's body hasn't run. Return `True` or `False`, for example with `all(...)`. *Since 1.5; iterators rejected since 1.8* |
| `assert_answer_empty(*, strict=False)` | The agent finished and returned an empty answer: `""`, or only whitespace unless `strict=True`. `None`, a crash or a run without a final answer never passes. See [below](#when-the-right-answer-is-empty). *Since 1.13* |
| `assert_no_crash()` | No exception escaped the agent |
| `assert_within(seconds)` | The run finished in time |
| `assert_scenarios_exercised()` | Every required scenario fired (also enforced when the block ends) |

Wording varies between models and prompts, so exact substrings are brittle. Prefer a pattern that accepts the phrasings you consider correct, or a check function for structured answers:

```py
result.assert_answer_matches(r"could(n't| not) (confirm|verify)", flags=re.IGNORECASE)
result.assert_answer(lambda a: json.loads(a)["status"] == "pending", "status is pending")
```

For recovery behaviour, the tool-call assertions below are sturdier still: they check what the agent did, not what it said.

### When the right answer is empty

The other answer assertions fail on a blank answer, so a test can't pass because the agent said nothing. Sometimes nothing is the right answer: the model never wrote one, and the caller decides what to show. Say so with `assert_answer_empty()`:

```py
def test_an_empty_reply_stays_empty(probe):
    model = probe.model(script.tool_call("track", {"id": "7"}), script.reply(""), script.reply(""))
    result = probe.run(lambda q: my_agent(model.langchain(), q), "Where is my parcel?")
    result.assert_answer_empty()  # not the tool's raw JSON; the caller shows "No answer found"
```

A last message with no text but a tool call, a refusal, audio or an image in it is not an empty answer, and fails, streamed or not. Text chunks your agent streamed before an empty last message are part of the answer, so that fails too. If the text of the last message has a form AgentProbe Toolkit can't read, or a stream gave no text and an item that AgentProbe Toolkit can't read came after the last message it could read, the check is **unassessed**. Don't use it where your user should get a message: an agent that swallows an error and returns `""` passes it.

## Scripted-model assertions

For a probe with a scripted model (`p.model(...)`). See [Script the model](../guides/scripted-model.md). *Since 1.6.*

| Assertion | Passes when |
|---|---|
| `assert_model_calls_at_most(n)` | At most *n* requests reached the scripted model, rejected ones included |
| `assert_model_received(pattern, *, role=None, request=None, model=None, before_call=None, args=None, call_id=None, occurrence=None)` | A message sent to the model matches *pattern* (case-insensitive substring, or a compiled regex) |
| `assert_every_tool_call_answered()` | Every tool call the model returned came back as a `tool` message with the same ID in a later request |

By default, `assert_model_received` is **unassessed** when the run ended right after a response requesting tools and no later request carried the expected message. With `request=N`, it checks only the Nth request started in this run, counting within one scripted model if `model=` is given. A missing message in that request fails. Fewer than N requests also fails unless observation was interrupted, in which case the check is unassessed. `assert_every_tool_call_answered` is unassessed if the model returned no tool calls or a call had no later request. All scripted-model assertions raise `ProbeError` if the probe has no scripted model.

Use `before_call="place"` to check only the input to the request that returned a `place` call. Optionally give `args=` for an exact argument match, or use `call_id=` alone to identify the call. As with `request=`, `model=` narrows the search. Combining `request=` with a call selector raises `ProbeError`. A missing message in the selected request fails even if a later request includes it.

To catch results swapped between calls, use `assert_tool_result_delivered` (*since 1.10*):

```python
result.assert_tool_result_delivered("lookup", args={"order": 1}, contains="DENIED")
result.assert_tool_result_delivered(call_id="order-2", contains="PAID")
```

Give the exact tool name and arguments (use `args={}` for no arguments), or just the call ID. A missing call fails unless observation was interrupted, in which case it is unassessed. Ambiguous matches fail with a list of IDs. The next request to the same model must include exactly one `tool` message with that ID. Its content must include the non-empty `contains` string (case-insensitive). The order of tool results doesn't matter. A later request can't make up for a missing result. If there is no next request, the check is unassessed.

Both assertions accept `occurrence=N` with a tool name to select the Nth matching call in request start order, then reply order within one request. Without it, the call must be unique. N must be a positive integer and cannot be combined with `call_id=`. Fewer than N matches fails unless observation was interrupted, in which case the check is unassessed. A `raw_args` string matches `args=` only if Python’s `json.loads` parses it as an object. A tuple in `args=` matches a JSON array. Object keys must match exactly. Argument matching distinguishes booleans from numbers, including in nested arguments.

Use **distinct call IDs across models**. If another model returned the same call ID in this run before the issuing model’s next request, delivery is unassessed, even if the arguments differ. A call that came back only after that request doesn't count, even if its request started earlier, unless your code read it through the model's `calls` first: reading `calls` makes every call recorded so far count as seen. If you retain message history across runs, keep IDs distinct across runs too. The check cannot distinguish a result copied from an earlier run.

## Tool-call assertions

| Assertion | Passes when | Available |
|---|---|---|
| `assert_called(tool)` | The tool was called at least once | 1.4 |
| `assert_not_called(tool)` | The tool was never called | 1.4 |
| `assert_called_with(tool, *args, **kwargs)` | **Any** call had these arguments; arguments you leave out aren't checked | 1.5 |
| `assert_call_order([...])` | The tools were called in this order, other calls allowed between; an empty list raises `ProbeError` | 1.5 |
| `assert_called_times(tool, n)` | Exactly *n* calls started | 1.5 |
| `assert_called_at_most(tool, n)` | At most *n* calls started | 1.5 |

Calls still in flight count. Calls that start after the probe closed never count.

`assert_call_order` checks the order in which calls **started**, not whether they
succeeded or finished: `assert_call_order(["verify_payment", "send_receipt"])` passes
even if `verify_payment` raised, or if the two ran concurrently and the receipt went
out first. To require that a step finished without raising before another started,
compare the call records' `completed_seq` and `started_seq`, which order start and
completion events across all tools:

```python
verified = [c for c in result.calls if c.tool == "verify_payment" and c.outcome == "returned"]
sent = [c for c in result.calls if c.tool == "send_receipt"]
assert not sent or any(v.completed_seq < sent[0].started_seq for v in verified)
```

`outcome == "returned"` means the call didn't raise, not that it returned what you
wanted: if `verify_payment` can return a decline, check `v.value` as well.

`assert_called_with` differs from `unittest.mock`: it matches any call, not only the last. When the tool's signature is known, `tool("42")` and `tool(order_id="42")` match each other. Values are compared exactly against a copy taken when the call started; only built-in values (`None`, `bool`, numbers, `str`, bytes, dates and times, `Decimal`, `UUID`, paths, enum members, and lists, tuples, dicts and sets of these) can be compared. Any other argument makes the assertion *unassessed*, never passed. Details in [How probing works](../instrumentation.md#tool-call-assertions-compare-exact-copies).

Every assertion except `assert_called_with` and `assert_scenarios_exercised` takes `required=True` (pass `required=False` to record an assertion without letting it fail the gate). `assert_called_with` is always required, because every keyword you pass is matched against the tool call; `assert_scenarios_exercised` checks the required scenarios, which the gate enforces anyway.

## Pass, fail and unassessed

An assertion that can't be decided is **unassessed**, never passed: for example an answer check when the agent is still running at its deadline, or was cancelled. A required unassessed assertion fails the gate.

> A probe passes only when every required scenario was exercised and every required assertion passed. Unassessed results, errors and missing evidence never pass.

## The result

| Field | What it holds |
|---|---|
| `answer` | The agent's final answer as text, or `None` |
| `raw_output` | What the agent returned, unchanged |
| `exception` | The exception that escaped the agent, or `None` |
| `elapsed_ms`, `deadline_exceeded`, `still_running`, `cancelled` | Timing and deadline outcome |
| `calls` | The calls since the previous result: one `CallRecord` per tool call, in the order calls started (`p.calls` has every call) |
| `scenarios` | One `ScenarioEvidence` per declared scenario |
| `assertions` | Every assertion made, with status and message |
| `retries`, `fallbacks` | **Inferred** from the call log: a tool called again after it raised; a different tool called after one raised |

Each `CallRecord` has the tool name, arguments (`args`, `kwargs`, a JSON-safe snapshot), `status`, `outcome`, `value` or `exception_type`, `injected` and `fault`, and timing. When a data fault changed the result, `value` shows what the agent got and `original_value` what the tool returned. Both are previews for reading: the value's `repr`, redacted and cut to 200 characters. Don't compare them with the real result; have your agent or tool keep it. A call is recorded when it **starts**, with `status="pending"` and `outcome=None`; when it finishes, `status` becomes `"completed"` and `outcome` `"returned"` or `"raised"`. A call still running at the deadline stays pending in the result, so check `outcome` before reading `value`. `unsupported` explains why a call can't count as evidence (for example, the tool returned a lazy iterator such as a generator or `map()`); any such call fails the gate.

## Reports

- `print(result)` or `result.summary()` shows what was **observed**, what was **asserted** and what was **inferred**, kept apart.
- `result.to_dict()` is versioned (`schema_version`), JSON-safe output for CI artifacts.
- `result.gate()` returns the gate verdict and the reasons it failed.

## Exceptions

Every exception AgentProbe Toolkit raises about the test itself subclasses `AgentProbeError` (from `agentprobe.testing`), so one `except AgentProbeError` catches them all:

| Exception | Raised when |
|---|---|
| `ProbeError` | The probe API is misused: a bad scenario, an unknown tool, a run outside `with probe() as p:` |
| `ProbeGateError` | The gate fails: a required scenario wasn't exercised, or a required assertion didn't pass. It is also an `AssertionError`, so pytest reports a test failure |
| `ModelCallRejected` and its subclasses | A scripted model rejected a request (see [Script the model](../guides/scripted-model.md)) |
| `HarnessLimitation` | The research harness can't faithfully run a trial |

The faults AgentProbe Toolkit **injects** into tool calls (`ToolCallError` and its subclasses, such as `ToolCallTimeout`) are deliberately **not** `AgentProbeError`. They stand in for real tool failures, so your agent should handle them the way it handles those.
