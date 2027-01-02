# Instrumentation contract

How `agentprobe.testing.probe()` touches your tools, and what it guarantees. Tracked in issue #95.

## Run agents inside the `with` block

`p.run()` and `p.arun()` raise `ProbeError` unless the probe has been entered with `with probe() as p:` (or `async with`). Outside the block no fault would be injected and nothing checked, so a test could pass without testing anything. You can declare scenarios and wrap tools before entering.

## How the agent is called

`p.run(agent)` calls `agent()` with no input. `p.run(agent, x, *args, **kwargs)` calls `agent(x, *args, **kwargs)`, or `agent.invoke(...)` for a runnable or compiled graph; `p.arun` does the same with `ainvoke` when there is one.

`None` is an input like any other: `p.run(agent, None)` passes `None`. For example, a LangGraph graph compiled with `interrupt_before=[...]` and a checkpointer stops before that node, and `p.run(graph, None, config=config)` resumes it from the checkpoint. (A dynamic `interrupt()` resumes with `Command(resume=...)` instead.)

Before 1.8, an explicit `None` was dropped. For compatibility, when an agent's signature shows it can't take `None` but can run without it (a zero-argument agent called as `p.run(agent, None)`), `None` is still dropped, with a `DeprecationWarning`; omit the input instead. This fallback is removed in 2.0. AgentProbe Toolkit decides from the signature only: the agent is never called a second time, and an agent whose signature can't be inspected receives `None`.

### Agents that stream their answer

*Since 1.12.* An agent that returns a generator or an async generator (a streaming route, or `graph.stream(...)`) is read to the end, under the same `timeout` as the call: a stream that stops sending exceeds the deadline like a slow reply. The deadline bounds the wait, not the stream: an async generator is cancelled, but a plain generator is read on a worker thread that Python can't stop, so at the deadline the result is `still_running` and the generator keeps going in the background until its next item. A retry right after can overlap it. The answer is built only from shapes whose meaning is known:

| Item | Read as |
|---|---|
| a string | a text chunk; server-sent events (`data: …` lines, as a string or UTF-8 bytes) give each `data:` payload: text as text, JSON by these same rules, `[DONE]` and `event:`/`:` lines skipped |
| a LangChain message or message chunk | its text, if it's from the assistant |
| `(message, metadata)` (LangGraph's `"messages"` mode) | the message's text, if it's from the assistant |
| an OpenAI chat-completion chunk (an object, or a dict with `choices`) | the delta's text |
| `{"role": "assistant", "content": ...}` | a text chunk; other roles are skipped |
| `{"messages": [...]}` or `{"output": ...}` (LangGraph's `"values"` mode, state snapshots) | the last message; a later snapshot replaces it |
| `{node: {"messages": [...]}}` (LangGraph's default `"updates"` mode) | the last assistant message; a node that returned nothing (`{node: None}`) is skipped |
| `(mode, payload)` (several LangGraph modes at once), also with a subgraph namespace first | the payload, for `"values"`, `"updates"` and `"messages"`; other modes are listed, not read. Message chunks win over snapshots, so the text isn't counted twice |
| `None` | skipped |

The answer is the text chunks joined, or, when there are none, the last snapshot's message. Anything else (an event dict, other bytes, binary message content, an object of another type) is never turned into text: `result.raw_output` is a `StreamedOutput` whose `unparsed` lists those items' types. A sweep whose stream gave no readable text but had such items reports the scenario as not tested, not as an empty reply. A stream past 100,000 items is cut there: its answer is unassessed, since the end was never read. A coroutine that returns a stream has it read too.

## Your tools are never modified

`p.wrap(tools)` returns **new objects**:

| You pass | You get back |
|---|---|
| a plain function (sync or async), or an object with an `async def __call__` | a new function with the same name, signature and docstring (`__wrapped__` points to yours) |
| a LangChain `BaseTool` | a shallow copy (`model_copy()`) whose `_run` (and `_arun`, if the tool has its own async implementation) is wrapped, and also its `func` and `coroutine` (`StructuredTool`, `Tool`), for frameworks that call those directly. Each call is recorded once, whichever way it arrives |
| a list, tuple or `{name: tool}` dict | the same container type, with each tool wrapped |

The schema a model sees for a wrapped LangChain tool is identical to the original. Because nothing is patched in place, there is nothing to restore. Two probes wrapping the same original tool, at the same time or one after another, cannot interfere with each other.

**What the tests check after every probe:** the original's methods are the same objects as before, its attributes (`vars()`) are unchanged, and no probe state is reachable from it.

Wrapping in place (needed to probe an already-compiled graph, #64) will come later. It will reject an overlapping probe on the same tool object instead of interleaving.

## State

Each probe owns its rules, its call log and its per-tool counters, behind a lock. Nothing is module-global. Concurrent probes in different threads are independent.

Rules for the same tool form a sequence. Each call is offered to the rules in declaration order, and each rule counts only the calls that reach it:

```python
p.on("search").fail_first(1).returns("stale", times=2)
# call 1: timeout, calls 2-3: "stale", call 4 onward: real result
```

**Validation at declaration.** Counts (`fail_first(n)` and every `times=`) must be positive whole numbers, or `None` where "every call" is allowed. Delays must be finite and non-negative; probabilities between 0 and 1. A rule that applies to every call (`always_fail()`, or `times=None`) must be the last rule for its tool: a rule declared after it could never run, so declaring one raises `ProbeError`. Invalid scenarios fail when you write them, never by silently counting as exercised.

## Match the exception your tool raises

The built-in `"timeout"` raises `ToolCallTimeout`. An agent that retries on
`except TimeoutError` will handle it, as will one that catches `ToolCallError`.
The built-in `"rate_limit"` (HTTP 429), `"api_error"` (HTTP 503 in the probe),
and `"malformed_output"` faults have their own `ToolCallError` subclasses.

Use `with_=` to exercise the handler for a specific client or framework.
For example, this rule exercises a LangChain agent's `ToolException` handler.

```python
from langchain_core.tools import ToolException

p.on("payment_status").fail_first(1, with_=ToolException("service unavailable"))
```

For a connection failure, pass `with_=ConnectionError("connection refused")`.
For code that catches HTTPX timeouts, pass an `httpx.ReadTimeout("read timed out")`
instance. To exercise a parser, use `.returns(...)` with the malformed payload
the tool would actually return.

## Lifecycle and cleanup

The probe is active inside its `with` block (or `async with`). Leaving the block closes it, whether the block ended normally, raised an exception, or was cancelled (`asyncio.CancelledError`).

- **Normal exit:** the gate runs. The test fails with `ProbeGateError` unless every required scenario was exercised and every required assertion passed.
- **Exit by exception:** the probe closes and your exception propagates unchanged. The gate does not mask it.
- A probe cannot be reused once it has closed. Use a new probe per test.

## Every call is recorded when it starts

Each tool call is added to the log the moment it begins, with `status="pending"`, and completed when it returns or raises. Invocation order (`index`, `started_seq`) is allocated at entry, so concurrent calls never share an index, and completion order is kept separately (`completed_seq`). A call still in flight at a deadline is visible: `assert_not_called` fails on it, `assert_called` passes, and the summary shows it as `IN FLIGHT`.

Nested tools are each recorded. If a wrapped tool calls another wrapped tool, both calls appear and both get their faults. Only a tool delegating to *itself* (a LangChain tool's async method calling its own sync method) is counted once.

## Tool-call assertions compare exact copies

`CallRecord.args` and `kwargs` are a report snapshot: bytes keep only a short preview, other objects a shortened `repr`, and tuples become lists. They are never used as comparison evidence. When a call starts, the probe also keeps an exact, immutable copy of its arguments (`exact_args`, `exact_kwargs`, never serialized):

| Value | Kept as |
|---|---|
| `None`, `bool`, numbers, `str`, dates and times, `Decimal`, `UUID`, paths, enum members | the value itself |
| `bytes`, `bytearray`, `memoryview` | length and SHA-256 of the full content |
| `list`, `tuple`, `dict`, `set`, `frozenset` of the above | copies that keep the container type and the key types |
| anything else | opaque: equal to nothing |

Types are matched exactly, so subclasses are opaque: a subclass can define its own equality (`OrderedDict` compares order, a pandas `Timestamp` is a `datetime`). Dataclasses and pydantic models are opaque too: their equality is user-defined, and a model's `model_dump()` drops excluded fields, so a copy can't be trusted to compare the way the object does.

`assert_called_with` compares against these copies with Python's `==`. A call whose relevant argument is opaque can't be decided, so the assertion is `unassessed` (and a required one fails the gate). An expected value that contains an opaque value, at any depth, raises `ProbeError`. To check such an object, inspect `result.calls[i].raw_args` yourself, knowing it is the live object and may have changed since the call.

When the tool's signature is known (a plain function, or a LangChain tool's argument schema), both sides are bound to parameter names first, so positional and keyword forms of the same argument match. If two wrapped tools share a name with different signatures, arguments are compared as passed.

## Agents that are still running

`p.run(agent, input, timeout=seconds)` runs the agent in a worker thread. Python cannot force-stop a thread, so an agent can outlive its deadline. AgentProbe Toolkit's worker is a daemon thread, so it does not keep your test process alive after a hung agent. Threads or executors your agent starts itself can still delay exit, and daemon work still running at interpreter exit is stopped abruptly, without cleanup. When an agent outlives its deadline:

1. The result has `deadline_exceeded=True` and `still_running=True`, and no final answer. The result is a frozen snapshot: nothing that happens later changes it.
2. Assertions that need an answer are `unassessed`, as is `assert_not_called` for a tool not called *yet*. A required unassessed assertion fails the gate.
3. The probe closes immediately. A call that was already in flight finishes in the probe's live log with `completed_after_close=True`. A call that *starts* later passes straight through **without a fault** and is recorded in `p.late_calls` with `after_probe_end=True`.
4. Neither kind of late activity counts as scenario evidence or appears in another probe's log.

The deadline is measured by waiting on the worker, not by the type of exception: if your agent raises its own `TimeoutError` before the deadline, that is the agent's exception and `deadline_exceeded` stays `False`.

Without `timeout`, the agent runs in the calling thread, and `elapsed_ms` is still recorded.

## Async agents and async tests

Use `await p.arun(agent, input, timeout=..., cancel_grace=1.0)` from async code. Invoking the agent and awaiting whatever it returns (an `async def` agent, `ainvoke`, or a sync callable that returns a coroutine) happen in **one task under one deadline**.

At the deadline:

1. The probe **closes first**, so no tool call from then on can be injected or counted as evidence.
2. Cancellation is requested (`cancel_requested=True`) and given at most `cancel_grace` seconds.
3. If the agent stops, `cancelled=True` (cancellation confirmed). If it ignores cancellation and finishes within the grace period, its answer is reported but `deadline_exceeded` stays `True`. If it ignores cancellation and keeps going, the result says `still_running=True`, and anything it does later is recorded as late activity only.

A sync agent passed to `arun` runs in a worker thread. Cancelling cannot stop the thread, so a sync agent that outlives the deadline is reported as `still_running`.

If the code awaiting `arun()` is itself cancelled (for example, a test timeout), the probe closes, the agent task is cancelled with the same bounded grace period, and the cancellation is re-raised.

`p.run()` refuses an async agent when an event loop is already running in the thread (as in an async test) and tells you to use `arun`, before creating any coroutine.

## Reports

**Real tools run.** A call that receives a fault (`raise` or `returns`) never reaches the wrapped tool; every other call does, including calls delayed by `slow()`, so side effects happen as usual. Use sandboxed or test-double tools where side effects matter.

!!! note "Since 1.7"
    Default redaction and the `redact` / `redact_patterns` / `redact_keys` options arrived in 1.7. Versions **1.6.x** record report values verbatim: on them, keep secrets out of test inputs and shared CI artifacts.

**Reports redact sensitive data by default.** Summaries, assertion messages, gate failures, `to_dict()`, and tool-call snapshots filter common OpenAI/Anthropic, GitHub, AWS, Stripe (`sk_live_`, `sk_test_`, `rk_live_`, `rk_test_`), Google (`AIza`), Slack (`xoxb-`, `xoxp-`, `xoxa-`, `xoxr-`, `xoxs-`), Hugging Face (`hf_`), Tavily (`tvly-`), Groq (`gsk_`), Cerebras (`csk-`), PyPI (`pypi-AgE`), GitLab (`glpat-`), npm (`npm_`) and SendGrid (`SG.`) key shapes, AWS access key IDs (`AKIA`, `ASIA`), bearer tokens, JWTs, PEM private-key blocks (`-----BEGIN ... PRIVATE KEY-----`, including a block cut off before its END line), passwords in URLs (`scheme://user:password@host`; only the password is replaced, up to the last `@` before the host, so a password may contain `@`) and email addresses. `Authorization` and `Proxy-Authorization` values are replaced with any scheme (`Basic`, `Digest`, `Token`, ...), up to the end of the header line. Nested dictionary values with names ending in `api_key`, `api_keys`, `token`, `password`, `passwords`, `passwd`, `pwd`, `passphrase`, `secret`, `secrets`, `credential`, `credentials`, `auth`, `authorization`, `aws_secret_access_key`, `cookie`, `private_key`, `ssn`, `access_key`, `secret_key`, `client_key`, `subscription_key`, `signature`, `sig` or `sessionid` are replaced entirely (not `tokens`, so usage counts such as `prompt_tokens` stay visible); matching ignores case, underscores and hyphens (for example, `access_token` and `clientSecret`). Typed metadata is preserved for boolean flags whose names start with `is` or `has` (for example, `is_secret=False`) and numeric counts whose names start with `num`, `count` or `total` (for example, `num_input_token=5`). Explicit `redact_keys` overrides these exceptions, and numeric passwords/tokens remain sensitive. The same rules apply to key/value pairs in text (including URL query parameters such as `sig=` and `X-Amz-Signature=`) and to XML or HTML elements with those names (`<password>...</password>`); ambiguous prose such as `secret: 42` or `password: reset link sent` remains conservatively redacted. Email matching requires an alphabetic final domain label, so package versions such as `langchain@1.4.9` stay visible. Known positional tool parameters with sensitive names are hidden in call snapshots. A value redaction can't parse (malformed, deeply nested or very long) is still replaced when its name is sensitive, and if redacting a text fails with an error, the whole text is replaced by an `[REDACTED:unredactable#...]` marker rather than shown. XML and HTML elements with a sensitive name are redacted up to the next `<`, at any length and when the closing tag is missing. Redaction is pattern-based, so a credential with no recognizable shape or name (a bare AWS secret key, a key without a prefix, "the password is ..." in prose) isn't caught: review a report before sharing it. Markers such as `[REDACTED:email#...]` and `[REDACTED:secret#...]` identify removed content. Their IDs use a randomly keyed hash per probe: equal values within the same category keep the same marker, while different values remain distinguishable. IDs change between probes; the key is not exported. Hash-prefix collisions are disambiguated, and redacting dictionary keys preserves all entries, including when an input key already resembles a marker. Filtering happens before tool-result and exception previews are shortened. For a long value, only a window around the shown preview is redacted, and it is cut only where no built-in single-token secret (API key, token, JWT, email, URL password) can be split: at whitespace, at a quote or bracket that isn't inside a URL's user information, or inside a long base64 run (such as an image) that is bounded on both sides by whitespace, quotes, angle or square brackets, parentheses, commas or semicolons (never by a character an email, JWT or token can contain, such as `{`, `.` or `@`), where only API-key formats can match and a cut one still matches. A run followed by `@` or `.` could be the start of an email or a JWT, so it is never cut. So the preview never shows a secret that full redaction would hide, and a multi-megabyte value, minified JSON or base64 included, adds little time to the run. With custom `redact_patterns`, or a value with no safe place to cut, the whole value is redacted first.

Add application-specific regular expressions and key names:

```python
from agentprobe.testing import probe

with probe(redact_patterns=[r"customer-\d+"], redact_keys=["pin", "account_id"]) as p:
    result = p.run(lambda _: "customer-123", "example")
    assert "customer-123" not in result.summary()
```

`redact` is a boolean switch (enabled by default). `redact_patterns` accepts a sequence of regex strings or compiled patterns, in addition to the built-ins. `redact_keys` adds sensitive names. Use `probe(redact=False)` to explicitly disable all filtering for local debugging; its reports may contain secrets. Pattern syntax is validated even when redaction is disabled; invalid regex syntax raises `ProbeError`. If you used an earlier development snapshot, replace `redact=[...]` with `redact_patterns=[...]`.

Redaction only affects presentation and tool-call report snapshots. Tools and agents receive their original values. Answer and tool-call assertions still compare the original evidence, including when the expected value is a secret. Binary values (`bytes`, `bytearray`, `memoryview`) are shown by type and length, such as `<bytes, 512 bytes>`, since their content can't be checked: tool results, values nested in them, results substituted with `.returns()`, and an agent's binary answer in reports (`result.answer` itself is unchanged, for assertions). `result.answer`, `input`, `raw_output`, `exception`, call `raw_args`/`raw_kwargs` and `exact_args`/`exact_kwargs` remain unredacted for programmatic use; do not publish these directly. Scripted-model evidence also remains unchanged for assertions, and is filtered when included in the result's reports. External tracing exporters and logs emitted by your own code are outside this report filter. Sweep output is filtered the same way *(since 1.9.1)*: the report, `report.table()`, each scenario's `detail`, `error` and `followup`, the `AssertionError` from `assert_ok()` and the sweep's `ProbeError` messages, which repeat your app's exception messages and replies. A scenario's `answer` stays raw, for your own assertions.

Pattern matching is not a guarantee that arbitrary sensitive data is detected: opaque customer identifiers, encoded data (including byte previews), unfamiliar credential formats, unlabeled passwords and personal data other than email addresses and `ssn` fields need application-specific patterns or sensitive key names. Review reports before sharing them.

Custom patterns run on every report string, so keep them simple: a pattern with nested repetition such as `(a+)+$` can take exponential time on some inputs. A custom pattern that matches empty text never inserts markers between characters.

**Long strings in snapshots are previews.** A string argument (or input) longer than 10,000 characters is stored in `CallRecord.args`/`kwargs` (and `to_dict()`) as its redacted first 10,000 characters followed by its length, so a multi-megabyte argument neither bloats the report nor adds redaction time to the run. `exact_args`/`exact_kwargs` and `raw_args`/`raw_kwargs` keep the full value, so `assert_called_with` still compares it exactly.

**Arguments are frozen when the call starts.** `CallRecord.args` and `kwargs` hold a JSON-safe snapshot taken at the call boundary, so changing your objects later can't alter recorded evidence. The live objects are kept separately in `raw_args` and `raw_kwargs` for debugging; they are never serialized and may change. Nothing is deep-copied, so locks, clients and callbacks are safe to pass.

`result.summary()` starts with **What happened**: a few plain sentences built from the call log, never from a model, such as "payment_status timed out 3 times in a row (injected). Inferred from the call log: the agent retried payment_status twice. Then the agent answered: 'Your payment is confirmed.' The check \"answer does not contain 'confirmed'\" failed." Only what AgentProbe Toolkit did is marked injected: a delayed call that then raised reads "was slowed, then raised ToolCallTimeout (delay injected)", because the exception came from the tool. Retries and fallbacks are labeled as inferred from the call log. Calls that overlapped in time are said to happen at the same time, never one after the other. Requests to several scripted models are counted per model, and a lazy iterator a tool returned or a scripted step left unused is named too. A narrative longer than 4,000 characters is cut at a line, after redaction, with a note. `result.narrative()` returns just that part. Every failing assertion's message includes it, after the assertion's own line, and with the pytest plugin each run's narrative is a test property in `--junitxml` output (`agentprobe`) for a failed test, so CI test viewers show it; a passing test's XML doesn't carry it. In the summary, each tool call also shows its span's trace and span ID when a tracer provider is configured, so you can find it in your tracing backend. *Since 1.10.* After that, the summary prints what was observed, asserted and inferred. Long answers, exception messages and regex matches appear there, and in assertion messages, as previews (the first 500, 300 and 200 characters; any assertion message is capped at 2,000), so a large answer can't flood a CI log; `to_dict()` keeps the full text. An exception whose `str()` itself fails is shown as `<str() of NAME raised ERROR>`; the exception object is unchanged, and the agent still receives it. `result.to_dict()` is always JSON-safe (schema version `1.6`, which adds `run_index` to model calls in addition to `narrative` and each call's `trace_id`; the layout is published as a [JSON Schema](schemas/result-1.6.json), also in the package as `agentprobe/schemas/result-1.6.json`, and it accepts historical 1.5 reports and later 1.x versions): JSON values pass through; datetimes, decimals, UUIDs, paths and enums become strings; bytes become `{"type": "bytes", "length"}` (plus a hex `"preview"` of the first 32 bytes when redaction is off); anything else becomes `{"type", "repr"}`. Your objects are never modified.


## Evidence

For every scenario the probe records, from its own call log only:

| Field | Meaning |
|---|---|
| `boundary_reached` | the tool was called while the probe was active |
| `planned` | faults the rule intends to apply (`None` for open-ended rules) |
| `injected` | faults actually applied |
| `status` | `exercised`, `partially_exercised` or `not_exercised` |
| `required` | `True` by default; opt out per rule with `required=False` |

Only `exercised` satisfies a required scenario. An agent that skips the tool, or answers from a cache, cannot pass a fault test.

**Tools that return lazy iterators are not supported yet.** A wrapped tool that returns an iterator (a generator, an async generator, `map()`, `filter()`, an open file, or `iter(...)` of a list) is passed through unchanged, so your agent behaves the same, but errors raised while the agent consumes it are not observed. Such a call can't be evidence: it is marked `unsupported` in the call log and fails the gate. Lists, tuples, dicts, `range` and other reusable containers are fine. Faults that fire when the tool is called still work. To test a streaming tool, wrap a function that consumes the stream and returns a list or the result.

**Each result holds the calls since the previous result.** `result.calls` and `result.model_calls` contain the tool calls and scripted-model requests made since the previous result in this probe (since the start of the probe, for the first result), so a second run never inherits the first run's calls. Calls made inside the `with` block before a run, or between runs, count toward the next result. Because of that, runs on one probe can't overlap: starting a run while another is in progress (gathered `arun` calls, another thread, or a run inside an agent) raises `ProbeError`. Use a separate probe for each concurrent agent. `p.calls` still lists every call, and scenarios and the probe's gate cover all runs.

## Tracing

With OpenTelemetry installed (the `observability` extra, or your own SDK setup), every probed tool call emits a span, named `probe.tool.<tool name>`, through whatever tracer provider your application configured. Without OpenTelemetry, nothing is emitted and nothing is sent anywhere.

!!! note "Since 1.8"
    The GenAI and fault attributes below were added in 1.8. Before 1.8, a tool span carried only `tool.name` and `failure.injected`; exception recording works as described below.

| Attribute | Value |
|---|---|
| `gen_ai.operation.name` | `execute_tool` |
| `gen_ai.tool.name` | the tool's name |
| `gen_ai.tool.type` | `function` |
| `agentprobe.fault.injected` | `true` when a scenario acted on this call |
| `agentprobe.fault.kind` | `error`, `return`, `delay` or `change` (a data fault such as `drops()`; only when injected) |
| `agentprobe.scenario.id` | the scenario's `rule_id`, the same number as in the report (only when injected) |
| `agentprobe.fault.injection` | which of that scenario's injections this was: 1, 2, ... (only when injected) |
| `error.type` | the exception's class name, when the call raised (an injected fault or a real error) |
| `tool.name`, `failure.injected` | the same values under the names used before 1.8 |

The `gen_ai.*` names follow OpenTelemetry's [GenAI semantic conventions](https://opentelemetry.io/docs/specs/semconv/gen-ai/), which are still experimental.

**This tracing path does not apply report redaction.** So span attributes carry no payloads: no tool arguments, results, substituted values or scenario descriptions. Use `agentprobe.scenario.id` to find the scenario in the report. When a call raises, the span's status is set to error and it gets an `exception` event, both with the exception's type only (`exception.type`, and `error.type` as an attribute). The message and stack trace aren't recorded: they can contain the tool's arguments or data, and this path doesn't redact. *(Since 1.9.2; before, the event carried the message and stack trace, as OpenTelemetry records them.)* Exceptions your own code records on its spans are outside this.

## Gate rule

> A probe passes only when every required scenario was exercised and every required assertion passed. Unassessed results, errors and missing evidence never pass.

Answer assertions require an actual answer. If the agent crashed, returned `None`, is still running, or was cancelled, `assert_answer_contains` **and** `assert_answer_not_contains` both fail or are unassessed: "no answer" is never treated as "an answer without the claim". Where an empty answer is the right one, check that with [`assert_answer_empty()`](reference/assertions.md#when-the-right-answer-is-empty).

Assertions raise immediately, and are also recorded. Catching an `AssertionError` inside the block does not make the gate pass.
