# Changelog

## [Unreleased]

## [1.10.0] - 2026-12-22

> **Upgrading:** sweeps that passed can now fail. An exception before the sweep had made anything fail (a normal call that raises before its tool runs, a fault scenario that crashes before the tool is called, or a two-call batch that crashes before its fault) is now the new `crash` cause, a failure `waive=` can't hide (see Fixed). The tool-failure finding is retitled "If a tool raises, the request ends"; its key is still `tool_failure`. `summary()` and assertion messages now include a "What happened" narrative, and reports are schema 1.5 (fields only added), so snapshot tests of summaries or reports will change.

### Added
- Failure reports say what happened (#72). `result.narrative()` gives a few plain sentences built from the call log, never from a model: what each tool did, in order ("payment_status timed out 3 times in a row (injected)"), the retries and fallbacks inferred from it, how the run ended, scenarios that never fired, and the assertions that failed. `summary()` starts with it under "What happened", and every failing assertion's message includes it after the assertion's own line. Only what AgentProbe did is marked injected: a delayed call that then raised reads "was slowed, then raised ToolCallTimeout (delay injected)", since the exception is the tool's own. Retries and fallbacks are labeled as inferred from the call log. Calls that overlapped in time are said to happen at the same time; requests to several scripted models are counted per model; a lazy iterator a tool returned and a scripted step left unused are named; a narrative longer than 4,000 characters is cut at a line, after redaction, with a note. With the pytest plugin, a failed test's narratives are test properties (`agentprobe`) in `--junitxml` output, so CI test viewers show them; passing tests don't carry them. The summary shows each tool call's trace and span IDs when a tracer provider is configured. `to_dict()` adds `narrative` and each call's `trace_id` (report schema 1.5), and the report's layout is published as a JSON Schema, `agentprobe/schemas/result-1.5.json` in the package and on the docs site, which also accepts later 1.x reports, including new values for a status or an outcome.
- Scripted tool calls can pass a value your app creates during the run, such as an order or approval ID: `script.tool_call("place", lambda seen: {"id": seen.tool_json("propose")["id"]})` computes the arguments when the step is served, from what the model has received (`seen.tool_result(name)`, `seen.tool_json(name)`, `seen.tool_results(name)`, `seen.messages`). It fails closed: if the function raises or doesn't return a dict that is valid JSON (NaN and Infinity aren't), nothing is sent, the request is recorded as `args_failed` and rejected with `ComputedArgumentsFailed`, and the gate fails even if your agent catches it; that includes a `BaseException` from the function. The function runs outside the scripted model's lock, and off the event loop on `ainvoke()`, so it can read the model (`m.calls`) and a slow one can't hold a run past its `timeout=`; a second request to the model while it runs is rejected as an overlap. If the run times out first, the request is recorded as late whether the function then returns or raises, so the gate doesn't change after the deadline. An error from the function is reported redacted (with redaction on, without chaining the original exception, whose message a traceback would print). The arguments recorded are exactly the JSON sent: non-string keys become strings, tuples become lists. Works through `model.langchain()` and `model.serve()`; over HTTP, tool results are matched to the call by its ID (#205).
- `result.assert_tool_result_delivered("lookup", args={"order": 1}, contains="DENIED")` checks the result sent back for that call ID in the same model’s next request, catching results swapped between parallel calls. You can also select a call by `call_id=` (#206).
- Sweep: `tools_catch_errors={"search": "(search failed: 503)"}` declares tools that return an error message instead of raising, with the message each returns. For a declared tool, the raise scenarios don't apply, and two scenarios of the new kind `tool_error_reply` run instead. In both, the sweep returns the declared message in place of the tool: once, with the model retrying and the retry succeeding, and then on every call. Each passes only if every result reaches the model under its own tool-call ID in the next request, the retry's result included, and the user gets a reply. New causes: `not_delivered` ("A tool result doesn't reach the model") and `error_reply` ("A tool's error message ends the request"). The results are named "simulated error response, declared" (`agentprobe.sweep.SIMULATED`), and the report lists the declared tools. They rest on the user's declaration and don't show that the tool handles its own errors. A tool that catches only some failures declares just those, each with its message: `tools_catch_errors={"geocode": {"error": "Error querying the geocoding API."}}` (faults `"error"`, `"timeout"`, `"rate_limit"`); the faults it doesn't name still raise in place of the tool. In a targeted sweep, a requested raise scenario for a declared fault is not applicable when the tool's error-message scenarios also ran, and not tested otherwise (#213).
- Sweep: the opt-in slow-tool scenario, kind `tool_slow`. `slow_tool=35` makes the first tool whose normal call works take 35 seconds, then return its usual result; `slow_tool={"search": 35}` picks the tools. It catches a timer that gives up on a running tool, such as a streaming keepalive built on `asyncio.wait_for`, which cancels the read it waits on. The scenario fails when the result never reaches the model under its tool-call ID and the user gets no reply (new cause `slow_dropped`, "A slow tool's result never reaches the model"), or when the request ends with an exception (`slow_crash`, "A slow tool ends the request"). A reply that didn't wait for the result is a warning, listed in the report under "Slow tool result not used". Conflicting results under the slow call's tool-call ID don't count as delivered (`not_delivered`). Only the scenario's own turn counts: a result that first reaches the model with the user's next question came too late. Every result gives the tool's measured time, or when the app stopped it (for example "the app stopped the tool after 30.0 s of its 35 s (CancelledError)"), so the delay is shown to have happened. It only runs when `slow_tool=` is set, since it takes real time: a quiet interval that is a setting can be lowered in tests so the delay stays short. The slow-tool scenario was checked against an open-source app's streaming route before and after its maintainer's fix (#232).
- A dev container (`.devcontainer/devcontainer.json`) with Python 3.12 that installs the `dev` and `plotting` extras and the pre-commit hooks into a project-local `.venv` on first open, with VS Code pointed at that interpreter, and an "Open in GitHub Codespaces" badge in the README, so a contributor can open the project in a Codespace and run the fast suite with nothing installed locally (#82).

### Fixed
- Sweep: a tool fault no longer reads as a confirmed bug in the app. The sweep raises tool errors, timeouts and rate limits in place of the tool, so the tool's own code never runs. A tool that already catches its errors and returns a message can't end the request that way. The finding is now titled "If a tool raises, the request ends". Each detail says the error was raised in place of the tool, and the fix text and sweep guide say a tool's own error handling isn't seen. `report.causes()` still uses the key `tool_failure`. A crash where the sweep made nothing fail is no longer blamed on a tool, and can no longer be waived. This covers a normal call that raises before its tool runs, a fault scenario that crashes before the tool is called, and a two-call batch that crashes before its failure is injected. Each is now a failure with the new cause `crash` ("The request ends with an exception where nothing was made to fail"). Before, such a normal call was a waivable *not tested* gap, and the batch case was reported as a tool failure. A normal call that raises after its tool ran stays a waivable gap (see below). The scenarios such a crash blocks are still reported as not tested (#213).
- Sweep: fewer false results on agents that handle things correctly.
  - A normal call that raises after the tool ran is a waivable *not tested* gap again, as in 1.9.3, not a `crash`. The sweep's stub returns placeholder text in place of the tool's result, so an app that reads fields of the real result (a tool that returns a dict) raises on it; the detail says so. A crash before the tool is called stays a `crash`.
  - The error-message and slow-tool scenarios read a result from any kind of model request: a summarizer with no tools bound or a structured-output call, not only a request with tools bound. Before, such agents failed with `not_delivered`, or the slow tool warned that its result never reached the model. For the error-message scenarios it must be the request right after the call ran: a result that only arrives one request later still fails with `not_delivered`.
  - The slow-tool scenario no longer passes a tool without a tool-call ID whose slow call the app dropped and asked for again: the re-issued call's result can't be told from the slow call's, so it's *not tested*. When an app retried the slow call and the retry's result reached the model, the warning now says so.
  - The "keeps returning its error message" scenario passes an agent with its own step limit that runs the last call and then stops with a reply, without asking the model again (for example a LangGraph `recursion_limit`). Before, it failed with `not_delivered`.
  - In `include=["tool_fault"]` without `tool_error_reply`, the declared faults of a tool whose normal call ends the turn are reported as *not tested*, with a hint to add `tool_error_reply`, instead of missing from the report.
  - A `tools_catch_errors` or `slow_tool` name past the first `max_tools` tools says to raise `max_tools=` or name it in `tools=`. A targeted `tool_error_reply` sweep with nothing declared says no tool is declared.

### Changed
- The README, docs home page and PyPI summary lead with what `sweep()` finds: "Find agent failures you didn't think to test", one call, and the real report from `examples/sweep`. Getting started opens with a sweep for existing LangChain and LangGraph agents, and the sweep guide comes first in the docs. The example's tests now fail if any page shows sweep output that a real run doesn't print; the adopt guide's copy, trimmed by hand, is now the real output (#227).
- `nox` runs the checks CI runs: `nox -s tests`, `lint`, `typecheck`, `docs` and `sdist_tests` in `noxfile.py` mirror the jobs in `.github/workflows/ci.yml`, and CI calls the same sessions (the docs workflow runs `mkdocs build --strict` itself). `nox` is in the `dev` extra; CONTRIBUTING lists the sessions (#83).

## [1.9.3] - 2026-12-20

> **Note:** a bug-fix release: two sweep messages now show a binary answer by type and size, as reports do.

### Fixed
- Sweep output showed a binary answer's content in two places: the note when a follow-up question never reached the model ("the agent answered ..."), and the `ProbeError` when the agent never called a model. Both now show the answer as reports do, binary data by type and size (`<bytes, 18 bytes>`), redacted.

## [1.9.2] - 2026-12-20

> **Note:** a bug-fix release; upgrade if you run AgentProbe in CI. Failure output, reports and tool-call spans no longer repeat values they shouldn't (inputs and answers in tracebacks, exception messages in spans, parametrized test IDs, binary data), and redaction recognizes more credential shapes. Dependency minimums are higher: the `[langchain]` extra now needs langchain 1.3.9, langchain-core 1.4.6 and langgraph 1.2.4, and `[observability]` needs OpenTelemetry 1.45.2.

### Fixed
- `--agentprobe-report` wrote through a temporary file with a predictable name (`.<report>.<pid>.tmp`) next to the report, which a symlink planted in a shared directory could redirect. The plugin now creates the temporary file with a random name, exclusively and readable by its owner only, then moves it into place; the report keeps that mode (0600 on Linux and macOS). A failed write removes the temporary file and leaves the previous report in place. A report whose data had dictionary keys that can't be sorted together (an `int` and a `str`) aborted the test session; it's now written unsorted.
- A failing `assert_*` call printed the whole `ProbeResult` in pytest's traceback (pytest shows each frame's `self`), including the agent's input, answer and raw output, and those don't go through redaction. `ProbeResult`, `CallRecord` and `ModelCallRecord` now print a short summary instead: the answer's length, the exception type, and the number of calls and assertions. The fields themselves are unchanged. `Settings` no longer prints provider keys. Error messages name a tool or exception by its type and name instead of its repr, so a `functools.partial`'s bound arguments aren't repeated. With redaction on (the default), `bytes` arguments are reported by length only, since their content can't be checked; `redact=False` keeps the hex preview.
- Redaction now recognizes more credential shapes:
  - Groq (`gsk_`), Cerebras (`csk-`), PyPI (`pypi-AgE`), GitLab (`glpat-`), npm (`npm_`) and SendGrid (`SG.`) keys, and AWS `ASIA` access key IDs;
  - values named `access_key`, `secret_key`, `client_key`, `subscription_key`, `signature`, `sig` or `sessionid`, which covers signed-URL parameters such as `sig=` and `X-Amz-Signature=`;
  - XML and HTML elements with a sensitive name (`<password>...</password>`), at any length and when a preview cuts the closing tag off;
  - URL passwords that contain `@`.
- A value redaction couldn't parse, such as `token={[1]: 2}` or a very long run of `-` or brackets, made redaction raise. Through a tool's return value, that turned a successful call into an exception for the agent. With `--agentprobe-report`, a single such answer aborted the whole test session. Such values no longer make redaction raise: an unreadable value is still replaced when its name is sensitive, and if redacting a text fails with an error anyway, the whole text is replaced by an `[REDACTED:unredactable#...]` marker. Parsing such values also no longer prints `SyntaxWarning`.
- Redacting text with many `Authorization` headers or bearer tokens took quadratic time, about 15 s for 4.8 MB. For these inputs the time now grows in proportion to the text.
- When a sweep scenario timed out, the sweep put the real `tools_from` registries back while the agent was still running, so the run's later lookups in a registry reached the real tool, although the report said its later calls are refused. The same happened with a follow-up turn that timed out, and with a thread or pool job that a finished turn left running. Registries now stay stubbed until all work started from the sweep's blocks has ended. Calls from that work are refused with `InterceptClosedError`, calls from code outside any block run the real tools, and the real registry object is put back once the work ends, unless something else replaced it in the meantime. A later sweep in the same process stubs the real tools, not the earlier run's copies, and if the app replaced its registry in the meantime, the replacement is what's put back. A follow-up question whose turn times out is now reported as "the run didn't finish" and stops the sweep, as a timed-out first turn does; before, the sweep went on to later scenarios and reported no hang.
- Tool-call spans recorded a failing tool's exception message and stack trace, which can contain its arguments or data and aren't redacted. The span's `exception` event and error status now carry the exception's type only. The `error.type` attribute and the error status are unchanged.
- `--agentprobe-report` showed each test's ID as is, and a parametrized ID can contain its parameter values. IDs are now redacted like the results they describe, keeping the file and test name; with redaction off (`@pytest.mark.agentprobe(redact=False)`) they're unchanged.
- Binary values (`bytes`, `bytearray`, `memoryview`) were shown as their repr, content included: tool results, values nested in them (dicts, lists, tuples and sets), results substituted with `.returns()` (in the scenario description too), and an agent's answer made from binary data, directly or inside the value it returned (`{"output": b"..."}`). With redaction on, they're shown by type and length (`<bytes, 512 bytes>`), as binary arguments already are; `result.answer` is unchanged for assertions. Sizes are read without copying the buffer, and a value whose size can't be read (a released `memoryview`) is shown as `<memoryview, size unavailable>`. With redaction off, the `to_dict()` preview of a `memoryview` is its first 32 bytes, not its first 32 items.
- The sdist shipped `research/samples/iris-regression-multiagent` (an unrelated sample project, with its own `pyproject.toml` listing crewai, ag2 and older LangChain) and `research/README.md`, because the include patterns weren't anchored to the repository root. Dependency scanners attributed that project's dependencies to agentprobe-toolkit. The patterns are anchored now, and CI and the release workflow check the sdist and wheel against an allow-list, with one `pyproject.toml`, at the root.

### Changed
- Raised the minimum versions past the advisories identified for them:
  - `[langchain]`: langchain-core 1.4.6, langchain 1.3.9 and langgraph 1.2.4 (were 1.4.0, 1.2.11 and 1.2.0);
  - `[observability]`: OpenTelemetry 1.45.2 and the Prometheus exporter 0.66b0 (were 1.27.0 and 0.48b0);
  - `[research]`: pydantic 2.7.4 (was 2.0.0);
  - `[openai]` and `[anthropic]`: langchain-openai 1.1.14 and langchain-anthropic 1.4.6 (were 0.2.0);
  - `[dev]`: pytest 9.0.3.

  A dependency audit of the environment at exactly these minimums found no known vulnerabilities. The core package still has no required dependencies, and the pytest plugin still works with pytest 8. The nightly minimum-version job uses the new floors. The unused `requirements.txt` is removed; `pyproject.toml` is the only list of dependencies.
- The CI recipes in the docs and `examples/your_agent/ci.yml`:
  - give the job read-only permissions, pin actions to commits and don't keep the checkout's credentials;
  - install an exact AgentProbe version;
  - explain how to lock test dependencies by hash;
  - in the real-model workflow, load only the named pytest plugins while a provider key is present.
- Releases are made only from commits on `main` or a `release/*` branch. Release files are built with hash-locked tooling (`build` and `hatchling` 1.33.0, `.github/release-build.txt`), without build isolation, in a job that installs nothing else and checks it built exactly the expected wheel and sdist. Smoke tests and provider checks run on a copy in a separate job, outside the checkout, and check that the wheel is what they import. Every publishing job checks the files against the build's SHA-256 digests before uploading. A manual run of the release workflow publishes to TestPyPI only from `main` or a `release/*` branch, and never to PyPI. Checkouts in all workflows no longer keep the job's Git credentials. The locked toolchain rebuilds 1.9.1 byte for byte.

## [1.9.1] - 2026-12-18

> **Note:** upgrade if you run `sweep()` in CI. Sweep output (the report, `table()`, each result's `detail`, `error` and `followup`, and the `AssertionError` from `assert_ok()`) could print secrets from your app's exception messages and replies; it's now redacted like reports. Also new: a scenario that ends with an empty reply fails, so a sweep that passed on 1.9.0 can fail now, and the sweep streams its scripted replies as tokens, so streaming routes are tested as they run.

### Added
- Python 3.15 support: tested in CI on every pull request and in the nightly run against the newest framework releases, and listed in the package's classifiers.

### Fixed
- The sweep's scripted replies now stream as a token when your app streams the model (LangGraph's `messages` stream mode, a streaming callback), as a real provider's would. Before, they arrived only as a finished message, so a route that builds its reply from streamed tokens (a WebSocket or SSE chat, say) looked empty under the sweep even when it worked.
- Sweep output is redacted like reports (on by default since 1.7). The sweep repeats your app's text when it explains a result: an exception message that ended the request, or the app's reply to the follow-up question. That text reached the report, `report.table()`, each scenario's `detail`, `error` and `followup`, the `AssertionError` from `assert_ok()` (and so CI logs) and the sweep's `ProbeError` messages verbatim, so a credential or email address in an app's error message was printed as is. It now goes through the same filter as reports, applied when each result is made so every path is covered, and before the text is shortened. A scenario's `answer` stays raw, for your own assertions. Found by review with a fake credential; no real exposure is known.
- The sweep's batch scenario now tells executions apart by the model's tool-call ID instead of guessing from arguments. LangChain passes that ID to every tool run, and the sweep issued it, so an execution that answers one of the scenario's requested calls is identified exactly, whatever arguments the app passes: LangGraph's injected state and tool-call ID, defaults the tool fills in, or a value the app sets itself (a tenant scoped to the signed-in user, say). 1.9.0 compared every argument, so tools with injected arguments were reported as "the failure hit a call the model didn't ask for" (not tested, so `assert_ok()` failed). Executions without an issued ID (plain functions, or a tool the app calls itself) are still matched by arguments, now strictly: every argument the model can see must have the requested value, and an omitted one its schema default; anything else isn't a requested call, and the scenario is reported as not tested, never passed. Repeats keep two identities apart: which requested call an execution answered (so the model's two requests stay distinct, even when the app makes their arguments equal) and what it did (the tool and its effective visible arguments, defaults filled in). A call that had already returned and runs again is reported whether the replay reuses the ID (a retried batch), gets a new one, or has none, including when the app scoped the arguments away from their defaults. Repeat detection relies on an argument match only where it is unambiguous: when the app gives both requested calls the same arguments, a third run without an issued ID could be a retry or a repeat, and the scenario reports it as not tested instead of guessing. Found on an open-source LangGraph app right after 1.9.0; the replay cases were found in review.
- An exception whose own `__str__()` raises no longer makes the sweep raise that secondary error: the scenario fails and names the exception's class, as it does for any other exception.

### Changed
- A sweep scenario that ends with an empty reply (no text and no exception) now fails, with its own cause in the report: "The user gets an empty reply". This includes the model-returns-an-empty-reply scenario, which used to pass when the app forwarded the empty text to the user, and a streaming route that drops a message the app adds itself, such as a limit reply. If even the plain, fault-free run returns an empty reply, the sweep stops there and asks whether the entry point returns the reply. The `examples/sweep` default bot now shows 9 failed scenarios across 3 problems (the hardened bot passes all 16). Experimental API. **Upgrading:** a sweep that passed on 1.9.0 can fail now. That marks a real gap (the user saw nothing for that case), so give the route a visible reply, such as a fallback message; the sweep guide says what your entry point should return. A stuck run that ends without a visible reply now says so ("stopped after N model calls; the user got no visible reply") instead of "stopped with a reply".

## [1.9.0] - 2026-12-17

> **Note:** sweep results now keep the agent's answer (`ScenarioResult.answer`) for your own assertions. It's the app's raw output, unredacted. The report and `repr()` never print it, but `dataclasses.asdict()` on a result or report includes it, so don't log or upload that output.

### Changed
- The `[langchain]` extra now declares the oldest versions that actually install together, and they're tested nightly: langchain-core 1.4.0, langchain 1.2.11 and langgraph 1.2.0. The previous floors (langchain-core and langchain 1.0.0) couldn't be resolved with langgraph 1.2, which the extra needs: langgraph 1.2.0 requires langchain-core 1.4.0, and no langchain release before 1.2.11 allows langgraph 1.2 or later (checked against every release on PyPI). No install that worked before is affected.

### Added
- A nightly compatibility run tests AgentProbe (tests and examples, except `slow` and `integration`) against the newest LangChain, LangGraph and provider SDK releases on Python 3.11 and 3.14, and against the oldest supported framework versions (`.github/compat/minimum.txt`) on Python 3.11, and opens an issue when a scheduled run fails. Documented under "Framework versions" in the compatibility reference.
- A validator for the research experiments' output files: one JSON schema for trial records, batch metadata and summaries, and `research/experiments/output_schema.py` to check a batch directory (#178, thanks @IzonIcy).

### Fixed
- Strict mypy is clean in the AutoGen adapter with openai 1.x or later installed: the legacy openai names are loaded through `importlib` (#191, thanks @Kadafimuamar).

### Documentation
- New guide, "Add AgentProbe to an existing project": what the sweep installs (one package for a project already on LangChain), what it touches (supported model calls intercepted, the tools the sweep can see stubbed, hooks restored when the intercepted work finishes), how it's kept compatible with new LangChain releases, how to verify the package, how to read a failure, and a GitHub Actions job for the sweep tests.

### Experimental
- `intercept()` (and so the sweep) checks every LangChain and OpenAI SDK internal it hooks before patching any, and raises `ProbeError` naming what's missing and the installed version if a release changed them: nothing is patched and no request is sent. Before, a missing LangChain hook raised a bare `AttributeError`, and if the OpenAI SDK's completions module moved, SDK requests weren't intercepted at all. OpenAI SDKs without `parse()` (older 1.x) now work: `create()` is intercepted, and the sync and async `parse()` are each patched where they exist. An installed openai SDK whose version can't be identified is refused rather than silently left unintercepted, and a hook that exists but isn't callable counts as missing.
- `sweep(..., over_budget="fail")` makes going over `max_model_calls` in the stuck-model scenario a failure instead of a warning, so a test can hold an app to its own model-call limit. Scenario results keep the agent's `answer` (never printed in the report), and `report.result("stuck")` returns one scenario's result by name or by kind, so one sweep test can check the limit and what the user was told: `assert "limit" in report.result("stuck").answer.lower()`. Checked on an open-source app: one targeted sweep test fails on the original code (still calling tools after 60 model calls) and passes on the fix at exactly 25 calls with a limit reply.
- The sweep's stuck-model and empty-reply scenarios no longer pass when the model was never asked during the turn (for example, an app answering from a cache): they're reported as not tested, so `assert_ok()` fails instead of passing on a scenario that didn't run.
- Sweep tool-failure scenarios where the app replied without asking the model again after the tool failed are reported as warnings, *recovery unverified*, instead of passes: the app answered the failure itself (for example with a generic error message) and the model never saw it. Only a model request carrying the result of the sweep's own tool call (matched by tool-call ID) counts as the model seeing the failure: a router call, or a tool result the app produced itself, doesn't. They're listed in the report and don't fail `assert_ok()`, since a generic reply can be acceptable. Found on an open-source app whose tool failures all ended in "An unexpected error occurred".
- The sweep's batch scenario (two tool calls, one fails) passes only when the injected failure fired and another call in the batch returned. The other call is matched by tool and arguments (by keyword or positionally, `get_weather("Austin")` and `get_weather(city="Austin")` being the same call), so a successful retry of the failed call doesn't stand in for it. An agent that runs only one of the two calls (the failing one, with or without a retry, or the other) is reported as not tested instead of passing. A failure that hits a call the model didn't ask for is not tested too, and a call that runs again after it already returned (even after a successful retry) is reported as a repeat.
- `sweep(..., include=[...])` runs only the named scenario kinds (`agentprobe.sweep.SCENARIO_KINDS`), so a problem a full sweep found can be kept as a targeted regression test: `sweep(chat, q, include=["stuck"]).assert_ok()`. Failures still fail; a requested kind that can't be exercised or doesn't apply is reported as not tested and fails `assert_ok()`; tools need stubs only for the kinds requested (an `empty_reply`-only sweep doesn't need `tools_from`); an unknown kind or an empty list raises `ProbeError` before the agent runs. Checked on three open-source apps: `include=["stuck"]` fails on each app's original code and passes once its runaway-loop bug is fixed, including apps where other sweep scenarios still fail.

## [1.8.0] - 2026-12-16

> **Upgrading:** `p.run(agent, None)` and `p.arun(agent, None)` now pass `None` to the agent; before, an explicit `None` was dropped and the agent was called with no input. A zero-argument agent called this way still works, with a `DeprecationWarning`: write `p.run(agent)` instead.

> **Upgrading:** `p.wrap()` now raises `ProbeError` when two different tools would get the same name in one probe, in one call or across several (for example tools from one factory function, or several lambdas). Before, they silently shared one identity: a rule could fault the wrong tool and an assertion could count the other tool's calls. Name functions with a dict, `p.wrap({"orders_lookup": orders, "users_lookup": users})`. A LangChain tool keeps its own name (the one the model sees) even under a dict key, so rename a copy before wrapping: `second.model_copy(update={"name": "users_lookup"})`. Wrapping the same tool again, including the same bound method (built-in ones such as `items.append` too), still shares its rules and counts (#177).

### Added
- Scripted LangChain models can inject provider-shaped OpenAI and Anthropic rate-limit and timeout exceptions for offline agent-retry tests. The 429 carries a `retry-after` header in whole seconds when `retry_after` is a whole number (`"7"`, as providers send it, so `int()` parses it), and as given otherwise; its response carries the provider's real JSON error body (so `exc.response.json()` works), and the installed SDK builds the exception from that response the way it builds a real one, so the parsed fields and `str(exc)` match that SDK version (recent OpenAI SDKs: `exc.code == "rate_limit_exceeded"`, which tells it apart from `insufficient_quota`, also a 429; Anthropic: `rate_limit_error`). Requests and responses use the SDK's own HTTP classes (`httpx2` in the latest SDKs, `httpx` before). Compared with errors the SDK itself raises over a mock transport, from a clean wheel install with each SDK at its latest version and at its declared minimum (openai 1.0.0, anthropic 0.34.0). Attempts, fault type and `retry_after` are recorded without storing exception text; injected timeouts raise immediately and do not claim to cancel stalled requests. Provider fault steps fail closed when used through unsupported front ends, and when the fault can't be built (a missing SDK, a changed exception class): the failed attempt is recorded and fails the gate even if the agent catches the error, including an error whose own `str()` raises (#174, thanks @IzonIcy).
- Tool-call spans carry OpenTelemetry's GenAI tool attributes (`gen_ai.operation.name="execute_tool"`, `gen_ai.tool.name`, `gen_ai.tool.type`) and payload-free fault attributes (`agentprobe.fault.injected`, `agentprobe.fault.kind`, `agentprobe.scenario.id` matching the report's `rule_id`, `agentprobe.fault.injection`), plus `error.type` when a call raised, so trace viewers can show which calls were faulted. `tool.name` and `failure.injected` are unchanged. Span attributes never carry tool arguments, results, substituted values or scenario descriptions, because tracing doesn't apply report redaction; exception events (message and stack trace) are recorded as before and aren't redacted either. Documented under Tracing in "How probing works".

### Experimental
- `Probe.intercept(model, tools=...)`: route every LangChain chat model and tool in the process through the probe for the duration of a `with` block, without passing anything into the app. Models created at import time, cached, imported by name or compiled into a graph are served from the scripted model; tools are instrumented in place (`tools="probe"` records calls and applies `p.on(...)` scenarios, `"stub"` never runs the real tool), and everything is restored after the block. LangChain, plus the OpenAI SDK's `chat.completions.create()`/`parse()` on every client (sync, async and streaming, returning real `ChatCompletion` objects); one block at a time per process. Every tool instance alive at the start of the block or created during it is instrumented before the agent runs, so calling `tool.func()` directly goes through the probe too. Work started from the block that outlives it (a run past its deadline, or a thread, thread-pool job or asyncio task the agent left running) has its later model and tool calls refused with `InterceptClosedError`; the patches stay installed, passing other code through, until all of it has finished.
- `agentprobe.sweep.sweep(agent, question)`: runs an agent through a standard set of failures with no hand-written scenarios. It finds the tools from the model's bound tool schemas, generates valid arguments from those schemas, stubs every tool, and checks that each tool raising, timing out, being rate limited or returning nothing, an unknown tool name, invalid arguments, a model that keeps calling tools, an empty reply, and two calls where one fails don't end the request, loop unbounded or re-run a call that already succeeded. When the agent takes a session argument, each scenario also checks that the next question in the same session reaches the model and gets its own answer. `overrides=` and `text_reply=` steer structured-output routers and text routers. `print(report)` groups failures by cause, with the usual fix for each (`report.table()` lists every scenario, `report.causes()` returns them grouped); when no tool reaches the model (for example a fake chat model whose `bind_tools()` drops them), the report says so, names the fake model, and `assert_ok()` fails unless `allow_no_tools=True`. A scenario that applies but couldn't be exercised (a tool no stub covers, which is then never run; a normal call that already fails; a tool call the agent ignored; a finishing tool) is reported as not tested, and `assert_ok()` fails on it unless waived (`waive=[...]`). The sweep stops if a tool result reaches the model without going through a stub, or if a run doesn't finish within `timeout`. Validated on four open-source agents, where it re-found the previously reported bugs without scenarios. For agents that call the OpenAI SDK directly, `tools_from=["my_app.tools:TOOLS"]` stubs their plain-function tools (keeping each signature); without it, scenarios that would run a tool are skipped, so no real tool code runs. Guide: "Sweep an agent for failures"; runnable example in `examples/sweep`, which CI runs.

### Fixed
- `p.wrap()` let two different tools with the same name share one identity, so `p.on(name)` faulted whichever was called first and the per-tool assertions counted both together. It now raises `ProbeError` naming the tool and suggesting a fix that works for it: a dict for functions, a renamed copy for LangChain tools. The whole call is checked before anything is wrapped, so a rejected call leaves the probe unchanged (#177).
- `returns(value)` on a LangChain tool with `response_format="content_and_artifact"` failed inside LangChain's `BaseTool.run` unless the value was a `(content, artifact)` pair. A value that isn't a pair is now delivered as `(value, None)`.
- Wrapping a LangChain tool whose function is a class (`@tool` on a pydantic model, as "Question" or "Done" tools often are) broke the tool's first call with `TypeError: unexpected object ... in __signature__ attribute`: the wrapper copied the class's `__dict__`, including pydantic's lazy `__signature__`. The wrappers now copy names only.
- `assert_answer(check)` passed when `check` returned an iterator: a generator function (any `yield` in the check) returns a generator without running its body, and a generator is truthy, so a check that would have failed, or raised, counted as a pass. An iterator result (generator, async generator, `map`, `iter(...)`, any other iterator) now fails the assertion with an explanation, without consuming or closing it (closing a started generator would run its cleanup, which could raise before the failure is recorded), and a caught failure still fails the gate. Return `True` or `False`, for example with `all(...)`.
- A wrapped LangChain tool wasn't intercepted when a framework called its underlying function (`tool.func` or `tool.coroutine`) directly instead of `invoke`: the call ran unrecorded and without its faults, so a scenario on it failed the gate as not exercised. The wrapped copy's `func` and `coroutine` are now wrapped too, and each call is still recorded once. Found while testing an agent framework that runs tools this way.

### Documentation
- The README has a section on the experimental sweep, with the report it prints for the example bot that lacks tool-error handling and a step limit, so the release's main new capability is visible on PyPI. The roadmap lists 1.8.0 as shipped and says the silent-failure work first planned for 1.8 (#75, #76, #77, #154) moved to the backlog.
- The scripted-model guide no longer says provider faults "aren't covered yet" in its Limits list, which contradicted its own section on them. The section says it is new in 1.8, and the Limits list now gives the scope: through `model.langchain()` only, raised above the provider SDK, and timeouts raise immediately.
- New guide, "Use AgentProbe with an existing app": where to put wrapped tools and a scripted model in an app without test hooks. Use the app's own hook if it has one; replace an imported name in the module that uses it, not the one that defines it; clear a cached agent before and after each test, and rebuild an agent built at import. Runnable version in `examples/existing_app`, which CI runs.
- "Simulate timeouts and rate limits" shows how to test a retry deadline on a fake clock: advance the clock outside the wrapped tool, since an injected fault raises before the tool runs and `slow()` really sleeps. It links the worker-status deadline example (#179).
- The assertions reference says `assert_call_order` checks the order calls started, not whether they succeeded, with a recipe that requires an earlier step to finish without raising before a later one starts (using `completed_seq` and `started_seq`, so concurrent calls are handled). The scripted model's docstring no longer says every concurrent request is rejected: only one that arrives while a response is being built is; others are served in arrival order.
- New reference page, "Compatibility": what each path supports today (tool wrapping, the LangChain scripted model, the OpenAI-compatible scripted server), including bound methods such as a tool object's `execute`, and what fails the test instead of passing through (streaming, the Responses and Anthropic Messages APIs, provider faults over HTTP). The roadmap no longer lists model-call faults (#106) as deferred: they ship in 1.8 through the LangChain front end.
- Install commands in the README, docs and examples ask for `agentprobe-toolkit>=1.8.0`, so a copied command gets the features the docs describe (and never 1.7.0, whose report redaction could leave a credential visible). The tracing section says its GenAI and fault attributes are new in 1.8 (earlier spans carry only `tool.name` and `failure.injected`), and the docs home page has a "Citing AgentProbe" section that keeps the paper and software citations separate.
- The paper is published: *Machine Learning and Knowledge Extraction* 8(12), 417 (2026), doi:10.3390/make8120417. The README, the research page and `research/README.md` cite the published article, and `CITATION.cff` lists it as a reference (the software citation is unchanged).
- Housekeeping: the bug report form asks for what a fault-test bug needs (AgentProbe and framework versions, a minimal test) instead of a research-benchmark run; the pull request checklist runs the same checks as CI; the unused Probot stale configuration is removed; CONTRIBUTING says library changes must pass the strict mypy check (it said type hints were optional); the package metadata links the paper. `requirements.txt` matches the `langgraph>=1.2.0` floor in `pyproject.toml`; `docs/llms.txt` lists the "Why not just mock?" guide and states the ToolNode default with its `langgraph-prebuilt` version; SECURITY.md's provenance examples use the 1.7.1 files.
- The LangGraph tool-errors guide says which `langgraph-prebuilt` version introduced the default it describes (1.0.2; 1.0.1 handled every tool error).
- `examples/your_agent/demo.py`: three checks on the same outage (a crash-only check passes on a buggy agent, an outcome check fails it, and the fixed agent passes), with its transcript in the README. A test keeps the transcript's outcomes current.
- Getting started, walked through from a clean install of 1.7.0: the failure examples are now the output this page's own test produces (the first failing assertion, and the gate message when every assertion passes), it shows the one-line change that breaks the agent, says where to save the test, and notes the Python 3.11 requirement. The tutorial says how to get the example agent (clone, or copy two files) before running it.
- New guide, "Why not just mock?": when `unittest.mock` is enough, and three ways the easy version of a mock test passes while the fault never reached the agent (a patch that never lands, an agent that skips the tool, a `side_effect` list that runs out), each with the correct mock fix and the AgentProbe version. Every example runs in the docs test suite (#156).

### Changed
- The release workflow checks provider faults against the real SDKs before anything is published: the built wheel with openai and anthropic at their latest versions and at their declared minimums (1.0.0 and 0.34.0), comparing injected errors with ones the SDK raises itself (`.github/scripts/check_provider_sdks.py`). A check that fails, or can't run in its environment, stops the release.
- The pre-commit ruff hooks use ruff 0.17.7 and check the same directories as CI (`agentprobe/`, `tests/`, `examples/`). They pinned 0.7.0 and checked every file, so a commit failed on errors CI doesn't check. The whitespace hooks skip recorded results, research data and the empty `py.typed` marker, which they would have rewritten.
- `run()` and `arun()` tell an omitted input from an explicit `None`, and pass `None` to the agent like any other input. This fixes resuming a LangGraph graph from a static breakpoint (`interrupt_before` with a checkpointer): `p.run(graph, None, config=config)` used to call `graph.invoke(config=...)` and fail with a `TypeError`. Whether a zero-argument agent can take `None` is decided from its signature only: the agent is never called twice, a `TypeError` raised inside it is reported once, and an agent whose signature can't be inspected receives `None`. Results and reports are unchanged: an omitted input is still reported as `None` (`result.input`, `to_dict()["input"]`).
- The `langchain` extra now requires `langgraph>=1.2.0` (was `>=1.0.0`). A fresh install of langgraph 1.0 or 1.1 currently resolves `langgraph-prebuilt` 1.0.13, which imports `ExecutionInfo` from `langgraph.runtime` (only in 1.2+). LangGraph 1.2.0 is our tested minimum with currently resolved dependencies; older versions require additional compatible pins.
- The package summary on PyPI describes what AgentProbe is for (testing how an agent handles tool failures in pytest) instead of the research toolkit.

### Deprecated
- Passing `None` as the input to an agent that takes no input (`p.run(agent, None)` for `def agent(): ...`). It still calls `agent()`, with a `DeprecationWarning`; omit the input instead. From 2.0, `None` will be passed.

## [1.7.1] - 2026-12-01

Security fix only. Users of 1.7.0 should upgrade, and rotate any credential that may appear in a 1.7.0 report someone else could read.

### Fixed
- Redaction leaked the credential when a sensitive key other than `Authorization` had a scheme-style value: `secret: Basic dXNl...`, `x-api-key: Token 9f8e...` or a Digest value showed everything after the scheme word. Any sensitive key with a scheme now hides the value to the end of the line (or its closing quote), as `Authorization` already did. Found by mutation testing the redaction code.

## [1.7.0] - 2026-11-30

A pytest plugin (`def test_x(probe):`), report redaction on by default, results that hold only their own run's calls, and the groundwork for wider use: an API stability policy, governance and support docs, one base exception class, and signed build provenance for release files.

> **Upgrading from 1.6:** reports now redact recognized secrets and email addresses by default, and a result holds only its own run's calls. Both can change what an existing test sees; see the note at the end of this section. Installing 1.7 also registers a pytest plugin; disable it with `-p no:agentprobe` if a `probe` name clashes (a `probe` fixture in your own `conftest.py` already takes precedence).

### Added
- **pytest plugin** (#69), installed with the package and loaded automatically (pytest 8 or later): a `probe` fixture gives each test a fresh, entered probe, and the gate runs when the test returns, so a scenario that never fired or a swallowed failed assertion fails the test itself (not its teardown). `@pytest.mark.agentprobe(...)` passes probe options for a test or module, and `pytest --agentprobe-report=PATH` writes every fixture test's outcome (from pytest's setup, call and teardown reports), gate verdict and (redacted) results to one JSON file. On pytest older than 8, installing AgentProbe doesn't affect other tests: only the fixture and the report option refuse, with an explanation (checked in CI on pytest 6.2 and 7.4). A `probe` fixture in your own `conftest.py` takes precedence; `-p no:agentprobe` disables the plugin. `import agentprobe` no longer loads the probe module until it is used, so the plugin adds about a millisecond to pytest sessions that don't use it.
- [API stability policy](https://agentprobe-toolkit.pages.dev/stability/) (#86): what semantic versioning covers (`agentprobe.testing`, `agentprobe.faults`, `agentprobe.script`, `agentprobe.errors` and the JSON report schema), how deprecations work, and supported Python versions. A snapshot test of the stable API's structure (names, parameters, async-ness, properties and fields) fails when it changes unintentionally; it doesn't check types or behaviour.
- `GOVERNANCE.md` (roles and how decisions are made), `MAINTAINERS.md` and `SUPPORT.md` (#87).
- `AgentProbeError`, the base class of every exception AgentProbe raises about the test or the harness: `ProbeError`, `ProbeGateError` (still an `AssertionError`), `ModelCallRejected` and its subclasses, `HarnessLimitation` and `BackendRetriesExhausted`. Importable from `agentprobe`, `agentprobe.testing` and `agentprobe.errors`. Injected faults (`ToolCallError` and its subclasses) deliberately stay outside it, since they stand in for real tool failures. Existing `except` clauses are unaffected.

### Security
- Release workflow: every GitHub Action is pinned to a full commit SHA (Dependabot keeps them current), and the files attached to a GitHub release get a signed build-provenance attestation, verifiable with `gh attestation verify`. PyPI already stores provenance for each uploaded file; `SECURITY.md` shows how to check both.

### Fixed
- Redaction took quadratic time on base64 and similar text: the email and JWT patterns started a match at every word boundary (0.43 s for 100 KB of base64, minutes for an image). Both now start only where a run of their characters starts. Previews of whitespace-free values (minified JSON, base64) also no longer redact the whole value inside the run: 5 MB of base64 or minified JSON now adds tens of milliseconds with redaction on (a base64 run is cut only when nothing around it could continue it into an email or JWT). An email in quotes keeps its opening quote.
- `import agentprobe.config` raised `ValueError` when `AGENTPROBE_PROMETHEUS_PORT` wasn't a number, because settings were read at import. `agentprobe.config.settings` is now read on first use, with a clear error naming the variable.
- Security reports go through GitHub's private vulnerability reporting instead of a personal email address.
- A tool exception whose `__str__` raises reached the agent as a `RuntimeError` instead of the original exception: the probe's report formatting, and OpenTelemetry's span recording when an SDK is configured, both called `str()` on it. The agent now always receives the original exception, and reports show `<str() of NAME raised ERROR>`. An agent exception like this no longer makes `summary()`, `to_dict()` or `assert_no_crash()` raise.
- Summaries and assertion messages show previews of long answers, exception messages and regex matches (500, 300 and 200 characters) instead of the full text, which could put megabytes in a CI log; every assertion name and message is capped at 2,000 characters. With redaction on, a large tool result or answer is no longer redacted in full just to show its first 200–500 characters, which added about 2.4 s per 50 MB to the run time measured by `assert_within`. `to_dict()` keeps the full, redacted text.
- The scripted server records a request whose connection is reset part-way through its headers, which previously left no record (the gate passed) and printed a traceback.
- Redacting a value containing a backslash no longer emits `SyntaxWarning`.
- A result included the tool calls and scripted-model requests of earlier runs in the same probe, so `assert_called` (and other call assertions) on a later run could pass on a call that run never made. `result.calls` and `result.model_calls` now hold the calls since the previous result, and runs on one probe can no longer overlap (a run started while another is in progress raises `ProbeError`), since overlapping runs' calls can't be told apart.
- `assert_call_order([])` passed while checking nothing; it now raises `ProbeError`.
- Redaction gaps found in review: `Authorization` values with schemes other than `Bearer` (`Basic`, `Digest`, `Token`, ...) kept their credentials, PEM private-key blocks and passwords in URLs passed through, and fields named `passwd`, `pwd`, `passphrase`, `credentials`, `auth`, `ssn` or plurals such as `passwords` weren't recognized. A custom pattern that matched empty text put a marker between every character.
- `p.model()` on a probe that was never entered served steps with no gate to check them; it now raises `ProbeError`, like `p.run()`.
- The scripted server records a request that stalls or is reset inside its request line (the guide already said it did; only stalls in the headers were recorded), and records a chunked request once (its unread chunks were parsed as a second request).
- The scripted LangChain model sets `cache=False`, so a global LangChain cache can't answer repeated prompts and bypass the script.
- The scripted-model guide no longer says every concurrent model call is rejected: concurrent calls are served in arrival order, and `ScriptOverlap` only catches a request that overlaps a response being built.
- String arguments longer than 10,000 characters are stored as previews in call snapshots (exact copies keep the full value), so a multi-megabyte argument no longer adds redaction time to the run.

### Changed
- A wrapped tool that returns a lazy iterator (a generator, async generator, `map()`, `filter()`, a file, or any other iterator) is marked `unsupported` in the call log and fails the gate: errors raised while it is consumed are not observed, so it can't be evidence. The iterator itself is passed through unchanged; lists, tuples, dicts and `range` are unaffected.
- CI measures test coverage (lines and branches, 85.94% when added) and fails below 85%, and runs the AutoGen adapter tests in their own job (they need `openai<1`, so they skipped in the main job).
- Probe reports redact recognized secrets and email addresses by default (#102, #134): API keys, bearer and `Authorization` credentials (any scheme), JWTs, PEM private keys, passwords in URLs and values of sensitive-named fields, with additional regex patterns through `redact_patterns=[...]`, sensitive names through `redact_keys=[...]`, and an explicit `redact=False` opt-out. Redacted values have distinguishable per-probe IDs; redacting dictionary keys preserves entries.

> **Upgrading from 1.6.x:** redaction changes public report snapshots as well as displayed summaries. `CallRecord.args`, `kwargs`, `value`, `exception_message`, and standalone `CallRecord.to_dict()` exports now filter recognized sensitive values. `ProbeResult.summary()`, `to_dict()`, assertion messages and gate failures are filtered too. For example, a positional email in `call.args` becomes a `[REDACTED:email#...]` marker, while `call.raw_args` retains the original email. Tests or consumers that compare report strings must account for these markers; their IDs vary between probes. Use `probe(redact=False)` to restore unredacted reports for local debugging, keeping those reports out of shared logs and artifacts. Tools, agents and assertion comparisons still use original values; raw and exact argument evidence remains unredacted. These options and defaults are not in 1.6.x, whose reports are unredacted.
>
> Reports from `to_dict()` are schema 1.4: each call gains `unsupported` (`null` unless the call can't count as evidence). Tests that wrap a tool returning a lazy iterator now fail the gate; wrap a function that consumes it and returns a list or the result instead. A probe that runs the agent more than once now gets the calls since the previous result in each result; use `p.calls` for the whole probe's call log. Concurrent runs on one probe (gathered `arun` calls, threads) now raise `ProbeError`: use a probe per concurrent agent.

## [1.6.1] - 2026-11-29

Security fix for the demo agents, released from `release/1.6.x` (only this change on top of 1.6.0). No API changes.

### Security
- The calculator tool in the demo agents (`agentprobe.agents`: LangChain, LangGraph and AutoGen) ran `eval()` on the model's expression. A character allowlist blocked code, but not resource use: `9**9**9**9` ran for hours, and `(1,)*10**9` allocated a billion-element tuple, so a model, or text it read, could hang or exhaust the process. The calculator now evaluates the same arithmetic with a bounded parser: no `eval`, input up to 500 characters, integers under about 1,200 digits (a too-large power is refused before it is computed), and arithmetic on numbers only. Ordinary results are unchanged.

## [1.6.0] - 2026-11-27

Scripted models, for testing what your agent does with the model's responses (bad or malformed tool arguments, unknown tools, loops, empty replies), and fixes for ways a fault test could pass, or inject the wrong fault, without saying so.

> **Upgrading from 1.5:** two fixes can turn a test that passed by accident into a failing one. `p.run()` / `p.arun()` now raise `ProbeError` on a probe that was never entered (use `with probe() as p:`), and a blank answer (`""` or whitespace) now fails answer assertions like `None`. Reports from `result.to_dict()` are schema 1.3: `observed` gains `model_calls` and `model_problems`; existing fields are unchanged.

### Added
- Scripted models (#131): `p.model(script.tool_call(...), script.reply(...), max_calls=...)` serves fixed model responses in order, to test what your agent does when the model sends bad or malformed tool arguments, calls an unknown tool, loops, or replies with nothing. Steps: `script.tool_call` (with `raw_args` for malformed JSON, delivered unchanged), `script.tool_calls`, `script.reply` and `script.repeat`. Two front ends: `model.langchain()`, a LangChain chat model (`[langchain]` extra), and `model.serve()`, a local OpenAI Chat Completions endpoint on 127.0.0.1 (standard library, non-streaming, one documented surface). The gate fails on an unused step, a request after the script ran out (`ScriptExhausted`), a request over `max_calls` (`ModelBudgetExceeded`), an overlapping request (`ScriptOverlap`) or an unsupported request (streaming, an invalid request body, another endpoint or HTTP method; rejected before a step is used), even when the agent catches the exception. Tool-call IDs are unique within a script, so one call's result can't pass for another's. New assertions: `assert_model_calls_at_most`, `assert_model_received` and `assert_every_tool_call_answered`, which are unassessed, never passed, when the run ended before the evidence could exist. `result.model_calls` records every request; the JSON report's schema version is now 1.3. A script tests the agent's control flow, not model intelligence
- Guide: [Script the model](https://agentprobe-toolkit.pages.dev/guides/scripted-model/)

### Changed
- CI runs the full checks on every pull request, including PRs stacked on another PR's branch (it ran only for PRs into `main`)
- `ProbeError` is now defined in `agentprobe.errors` (still importable from `agentprobe.testing` and `agentprobe.probe`; it is the same class)

### Fixed
- `p.run()` and `p.arun()` on a probe that was never entered (no `with probe() as p:`) ran the agent with no faults and no gate, so the test could pass without testing anything. They now raise `ProbeError`
- `with_=<exception instance>` re-ran the exception's `__init__` on every injection: built-in faults such as `ToolCallAPIError(503)` were raised with a doubled message ("HTTP Tool API returned HTTP 503"), and an exception whose `__init__` takes other arguments raised `TypeError` instead of the configured fault. The instance is now copied without calling `__init__`: type, arguments, instance attributes, `__slots__`, the fields built-in exceptions store separately (`OSError.filename`, `ImportError.name`/`path`, `UnicodeDecodeError` codec fields, ...) and `__cause__`. The copy is checked against the original when the scenario is declared, and an instance whose copy would differ is rejected with `ProbeError`
- Objects with an `async def __call__` were wrapped as sync tools: the call log recorded a coroutine instead of the result, and `slow()` blocked the event loop. They are now wrapped as async tools
- A blank answer (`""` or whitespace) counted as an answer, so `assert_answer_not_contains`, `assert_answer_not_matches` and `assert_answer` could pass when the agent said nothing. It now fails like `None`; `result.answer` still reports what the agent returned
- An agent still running at its deadline kept the test process from exiting until it finished, because worker threads were joined at exit. `p.run(timeout=...)`, `p.arun()` with a sync agent and the benchmark runner now run it in a daemon thread. Threads or executors the agent starts itself can still delay exit, and daemon work is stopped abruptly at interpreter exit
- `result.calls` returned copies whose argument snapshots were shared with the probe's own log, so editing a result could rewrite the recorded evidence (and later assertions on it). The snapshots are now copied; the live objects your agent passed (`raw_args`, `raw_kwargs`) are still not

## [1.5.0] - 2026-11-20

A lighter install and sturdier assertions: `pip install agentprobe-toolkit` now pulls in no other packages, answers can be checked with patterns or functions instead of exact wording, and tool calls can be checked by arguments, order and count.

> **Upgrading from 1.4:** if you use the benchmark runner, framework adapters, fault injectors, tracer or `python -m agentprobe.demo`, install **`agentprobe-toolkit[research]`**. Without it they raise an ImportError naming the extra. `agentprobe.testing` (`probe()`, scenarios, assertions, reports) needs no extra, and import paths are unchanged. An `https://` OTLP endpoint now uses TLS; `http://` and scheme-less endpoints stay plaintext.

### Security
- Docs site: Material for MkDocs 9.7.7 fixes a DOM cross-site scripting issue in search suggestions (GHSA-xvg9-69gf-fjrf, CVE-2026-73295); the site was built with 9.7.6 for about a day. The `agentprobe-toolkit` package itself was not affected

### Changed
- **No required dependencies.** `pip install agentprobe-toolkit` now installs nothing else: `agentprobe.testing` (probe, scenarios, assertions, reports) runs on the standard library. The rest moved to extras: `[langchain]` (LangChain, LangGraph and the scripted test model), `[observability]` (tracer, OTLP and Prometheus exporters, injectors, failure classifier) and `[research]` (both, plus the framework adapters, benchmark runner, statistics and `python -m agentprobe.demo`); `[all]` installs everything. **If you use the benchmark, adapters, injectors, tracer or demo, install `agentprobe-toolkit[research]`.** Using one of them without its extra raises an ImportError that names the extra. Probe spans are still emitted whenever OpenTelemetry is installed. Import paths are unchanged; the built-in fault classes also live in the new `agentprobe.faults` and are exported from `agentprobe.testing`. `import agentprobe` no longer loads the research toolkit until you use it
- Research material moved under `research/`: the benchmark scripts and every result batch (`research/experiments/`), the paper source (`research/paper/`), the sample target agent (`research/samples/`) and the observability stack (`research/observability/`). The README now focuses on testing your own agent; the benchmark, taxonomy and reproduction steps moved to `research/README.md`. Run experiment scripts as `python research/experiments/<script>.py`.
- Type checking is now enforced: `mypy --strict` passes on the whole package and CI fails on any new error (it was advisory, with 55 known errors). `tests/test_public_types.py` checks the types users see
- `MetricsCalculator` labels (`framework`, `task`, `failure_type`) are always strings: a label present with the value `None` now falls back to the default (`unknown`/`none`) like a missing one, and other values are converted with `str()`. Before, `None` was passed through to `AgentMetrics`

### Added
- Answer assertions that tolerate varied wording: `assert_answer_matches(pattern, flags=0)` and `assert_answer_not_matches(pattern)` (regular expressions, `re.search`), and `assert_answer(check, description=None)` for any check function, such as parsing JSON. Like the other answer assertions, a crash, a `None` answer or a run still in progress never passes; a check that raises, or returns an awaitable (it would never run), fails; an invalid pattern raises `ProbeError`
- OTLP tracing over TLS: `AgentProbeTracer(..., insecure=None)`. An `https://` endpoint now uses TLS (it was always sent in plaintext before); the standard `OTEL_EXPORTER_OTLP_TRACES_INSECURE` / `OTEL_EXPORTER_OTLP_INSECURE` and certificate variables are respected; `http://` and scheme-less endpoints stay plaintext as before, so existing local setups are unchanged. `agentprobe.observer.tracer.otlp_insecure()` shows the decision for an endpoint. `insecure=True` with an `https://` endpoint raises `ValueError` (OpenTelemetry always uses TLS for `https://`). Requesting a different TLS setting for an endpoint that already has an exporter in the process raises `ValueError` instead of silently keeping the first one
- Docs site at https://agentprobe-toolkit.pages.dev/ (MkDocs on Cloudflare Pages, deployed from `main`; the earlier GitHub Pages address redirects there): getting started, task guides (retries, timeouts and rate limits, wrong data, LangGraph tool errors, real exception types, CI), scenario and assertion reference, and `llms.txt`. The guides' code examples run in the test suite (`tests/test_docs_examples.py`)
- Tool-call assertions on `ProbeResult`: `assert_called_with`, `assert_call_order`, `assert_called_times` and `assert_called_at_most` (#103). `assert_called_with` passes if any call had the given arguments; positional and keyword forms of an argument match when the tool's signature is known (plain functions and LangChain tools). Arguments are compared exactly against an immutable copy taken when the call started, never against the shortened report snapshot. Only built-in values are supported (matched by exact type); any other object, including dataclasses and pydantic models, makes the assertion `unassessed`, never passed, and is rejected as an expected value with `ProbeError`
- Case study (`docs/case-studies/agents-from-scratch.md`) and example (`examples/third_party_agent/`): fault tests on a third-party LangGraph agent without editing its code; found the unhandled tool exception reported upstream as langchain-ai/agents-from-scratch#70
- `examples/real_model_agent/`: fault tests on a real LLM agent (LangChain `create_agent` on local Ollama). Recovery is checked on the call log (right order, right arguments, confirmation before the receipt), not on wording. Includes `run_matrix.py` and the saved evidence for its results table across two models, two prompts and two tool-error messages. Live tests are marked `integration`; CI compiles the example and runs its offline call-log checks

### Fixed
- Async injector APIs had the wrong static types: `ToolFailureInjector.call_async()` was typed as returning a coroutine although it returns the awaited result, so `await injector.call_async(tool) + 1` failed type checking. `call_async` and both injectors' `wrap_async` now take `Callable[..., Awaitable[T]]` and return `T` / `Callable[..., Coroutine[Any, Any, T]]`
- The injected `ToolCallTimeout` can be caught with Python's `TimeoutError` as well as `ToolCallError`, allowing agents to exercise their usual timeout handler (#114).

## [1.4.0] - 2026-11-18

Test the agent you already have: wrap its tools, declare deterministic faults, and fail the test unless every fault actually fired. See the README and the tutorial in `examples/your_agent/`.

### Maintenance
- Include the typing marker and documentation in distributions; wheel checks now exercise the public probe API and offline demo, and source-archive checks run the tutorial tests.
- Remove unused imports, an unused AutoGen helper, and notebook-only development dependencies; use the public paper-task helper in the active experiment runner.
- Align contributor instructions and architecture/examples documentation with the own-agent workflow; correct API examples and metric units, run lint and format checks on examples, and use a matching calculator task in the benchmark quickstart.
- Set the async fixture loop scope explicitly and ignore generated coverage/JUnit output.

### Added
- **Test your own agent** with `agentprobe.testing.probe()`: wrap the tools your agent already uses (plain sync/async functions and LangChain tools; originals are never modified), declare deterministic fault scenarios, run the agent, and assert on the outcome (#63, #96)
- Scenarios: `fail_first(n)`, `fail_times(n).then_succeed()`, `always_fail()`, `returns(value)`, `slow(ms=...)`, `with_probability(p, seed=...)`, with any named fault or exception. Rules for one tool form a sequence (#65)
- **Scenario evidence**: each scenario records whether its tool was reached and its fault injected. A required scenario that never fired is `not_exercised` and fails the test, so an agent that bypasses a tool can't pass (#94)
- `ProbeResult` separates observed events (call log, answer, exception, timing, evidence), assertion results (`pass`/`fail`/`unassessed`/`error`) and inferred labels (retries, fallbacks); `summary()` and a versioned `to_dict()` (#66)
- Gate on probe exit: passes only when every required scenario was exercised and every required assertion passed
- Instrumentation contract (`docs/instrumentation.md`): no in-place patching, per-probe state, cleanup on exception and cancellation, and late tool calls from a still-running agent recorded as `after_probe_end` and never counted (#95)
- `await p.arun(...)` for async agents and async tests: invocation and any returned awaitable run in one task under one deadline; at the deadline the probe closes first, cancellation is requested with a bounded `cancel_grace`, and `cancel_requested` / `cancelled` (confirmed) / `still_running` are reported separately; cancelling the caller cancels the agent task and re-raises. `p.run()` rejects async agents inside a running loop before creating a coroutine
- Tool arguments are frozen as JSON-safe snapshots at the call boundary (`args`/`kwargs`); live references are kept separately in `raw_args`/`raw_kwargs` and never serialized
- Calls are recorded when they start (`status="pending"`/`"completed"`, entry-allocated `index`, `started_seq`/`completed_seq`); results are frozen snapshots; calls finishing after the probe closed are marked `completed_after_close`
- Answer assertions require an actual answer: a crash, `None`, a still-running or cancelled agent never passes `assert_answer_not_contains`
- Scenario validation at declaration: positive whole-number counts, finite delays and probabilities, and no rules after one that applies to every call
- `to_dict()` is always JSON-safe (schema 1.2)
- Tutorial and example (`examples/your_agent/`): an order-status agent, a deliberately broken version the tests catch, a cache-skipping agent the gate rejects, and a copyable CI workflow (#67)
- `python -m agentprobe.demo --json` writes the demo report as one JSON object (#100, thanks @Zlongyang for the first community contribution)
- `py.typed` marker: type checkers now use AgentProbe's annotations

### Changed
- The GitHub repository is now `chhayankjain/agentprobe-toolkit`, matching the PyPI name; old URLs redirect. The import name stays `agentprobe`
- The README leads with the developer workflow; the benchmark toolkit and paper reproduction moved to a "For researchers" section
- New pull requests automatically request a maintainer review (CODEOWNERS)
- Documented that unfaulted calls still run real tools (with their side effects) and that 1.4 reports are not redacted (#102)


## [1.3.0] - 2026-11-17

Hosted LLM backends, a no-model demo, and fixes from four rounds of code review that
make new benchmark results safer to trust. The published paper batches are unchanged
and still load and resume.

### Added
- `python -m agentprobe.demo`: a 60-second, network-free demo built on `agentprobe.fake_llm.ScriptedToolCallingModel`, a deterministic tool-calling chat model usable in CI and in users' own tests; `examples/quickstart.py` is the copyable version
- `assets/social-preview.png` for the GitHub repository card
- `agentprobe.llm`: provider-agnostic LLM construction (`LLMSpec`, `build_chat_model`, `autogen_llm_config`) with presets for Ollama, OpenAI, Groq, OpenRouter, Cerebras, Mistral, GitHub Models, Google AI Studio (`gemini` = OpenAI-compatible endpoint for AutoGen; `google` = native `langchain-google-genai` for LangGraph/LangChain, new `[google]` extra), Anthropic, and any OpenAI-compatible server.
- `agentprobe.agents.base.message_text()`: adapters return plain text even when a provider (Gemini, Anthropic) returns content blocks
- AutoGen compatibility shim restores provider extras (Gemini 3 thought signatures) on echoed function calls, which Gemini otherwise rejects with HTTP 400; Ollama requests are unchanged
- `AutoGenToolAgent(stop_on_final_answer=True)` (set automatically for `--provider gemini` via `autogen_agent_kwargs`) ends the two-agent chat at the first text-only reply, because Gemini rejects requests that end with a model turn; the paper's loop-until-`max_turns` behaviour remains the default
- All five experiment scripts take `--provider/--model/--base-url/--api-key-env/--rpm/--max-retries/--llm-timeout`; the default is byte-for-byte the paper's Ollama setup
- LLM backend errors (429/5xx/connection) are distinguished from injected tool faults: the runner re-dispatches the trial (`BenchmarkConfig.backend_error_retries`, backoff), then records `status="backend_error"` / category `infrastructure`; `MetricsCalculator` excludes them and reports `n_backend_errors`. `FailureClassifier` gains `FailureCategory.INFRASTRUCTURE`
- `experiment_metadata.json` records the exact backend (`llm_provider`, `model_id`, `llm_base_url`, key variable name, throttle); `--resume` rejects a changed provider or endpoint

### Changed
- `run_benchmarks.py --llm {ollama,openai,anthropic}` replaced by `--provider` (same defaults)
- Provider exceptions (`RateLimitError`, `APITimeoutError`, `APIConnectionError`, …) now classify as `infrastructure` instead of `tool_call`
- Behaviour changes to check when upgrading: `run_benchmarks.py` now exits nonzero when any condition is incomplete; `tool_call_count` in Phase 2 records is per trial (condition totals stay in `injector_calls`/`injector_injections`); adapters always install a pass-through injector, so baseline conditions report tool calls; Phase 2 metadata gains `protocol`, and `--resume` rejects a changed protocol

### Fixed
- The legacy benchmark CLI stops on incomplete conditions and exits nonzero after saving partial results. Its table shows executed/planned and excluded counts; empty samples display N/A. Recovery summaries use the assessable denominator, and v2 records preserve backend retry counts.
- LLM backend errors are identified at the **LLM-call boundary**, not by exception class: adapters wrap every model call in `agentprobe.llm.llm_call_boundary()` (LangGraph node, LangChain middleware, AutoGen shim). A real tool failing with `httpx.ReadTimeout` is now measured as an agent failure instead of being excluded. Custom agents should wrap their model calls the same way
- AutoGen no longer silently executes only the first of several parallel tool calls: such a turn raises `ParallelToolCallsUnsupported` and the trial is recorded as `status="harness_error"` (excluded, `n_harness_errors`). OpenAI, Groq and OpenRouter are asked for `parallel_tool_calls=false`
- Per-trial tool evidence: `trial_tool_calls`, `trial_injections`, `recovery_tool_calls`, `recovery_injections` on every record, from injector snapshots around each invocation; `tool_call_count` is now per trial. `injector_calls`/`injector_injections` keep their condition-total meaning. Adapters always install a pass-through injector, so baseline conditions also record tool calls (previously 0)
- `cohens_d` returns `(nan, "undefined")` for different constant groups instead of a misleading 0; statistics reject non-finite inputs; Kruskal-Wallis on all-identical data returns p=1 instead of raising
- Malformed payloads come from a separate seeded stream, reproducible from the seed without shifting the injection schedule
- `drop_fraction=0` keeps every message (any positive fraction still drops at least one)
- The source distribution includes the experiment scripts and examples its tests import; CI runs the test suite from the extracted sdist
- Experiment metadata records a `protocol` label (`phase1-discovery` with unmatched probabilities vs `phase2-matched`); `run_benchmarks.py` prints which one it runs, and resume rejects a protocol change
- AutoGen conditions no longer construct an unused LangChain model, so hosted AutoGen runs work in the `openai<1` environment
- LLM backend errors during the *recovery* call are retried with backoff and, if persistent, recorded as `recovery_status="unassessed"`; `MetricsCalculator` drops those from the recovery-rate denominator and reports `n_recovery_unassessed`. `RunResult` gains `recovery_status` (`recovered`/`failed`/`unassessed`/`not_attempted`/`n/a`)
- `run_experiment_v2.py --resume` with a subset of conditions rebuilds `combined_summary.json` and `manifest.json` from every checkpointed condition on disk instead of shrinking them; the manifest lists `completed_conditions` and `n_records_this_invocation`
- AutoGen honours `temperature`, `--rpm` (shim-level throttle) and `--max-retries` (bounded by the compatibility shim); `experiment_metadata.json` records `llm_autogen_effective`
- AutoGen retries are bounded for every transient provider error. pyautogen 0.1.14 retries `ServiceUnavailableError`, `APIConnectionError` and `APIError` with no limit; the shim now counts consecutive failures and raises `BackendRetriesExhausted` (an infrastructure error) after `--max-retries`
- AutoGen thought-signature cache keeps every repeated identical call in order and is cleared per conversation, so restored history can no longer swap ids/signatures
- `AgentProbeTracer` reuses one process-wide provider (or an SDK provider the application already registered); later instances attach exporters to it instead of creating a provider library spans bypass, and `shutdown()` only flushes
- `--resume` also rejects changed timeout, retry, throttle and temperature settings, comparing by key presence so an explicit `None` (unlimited RPM) counts as a value. Batches recorded before provider support are checked against the documented defaults they ran with (Ollama, temperature 0, no throttle)
- AutoGen throttle, retry limit and tool-call cache are per agent and per thread: each agent activates its own settings at the start of every conversation, `None` clears a previous throttle, the pyautogen retry window is set in each agent's own `llm_config` instead of on the global class, and concurrent conversations in different threads no longer share state
- Demo uses a calculator prompt matching its scripted model and reports correct final answers separately from execution success

## [1.2.0] - 2026-11-14

First release published to PyPI, as **`agentprobe-toolkit`** (the name `agentprobe` was already
taken by an unrelated project). The import name is unchanged: `import agentprobe`.

### Added
- PyPI distribution `agentprobe-toolkit` with Trusted Publishing release workflow
  (`.github/workflows/release.yml`): tag `vX.Y.Z` publishes to PyPI; manual dispatch publishes to TestPyPI
- Packaging check in CI (`python -m build`, `twine check`, wheel import smoke test)
- Python 3.14 in the CI matrix and classifiers

### Fixed
- `from agentprobe import ToolFailureInjector, AgentProbeTracer` (the README example) now works: the top-level package re-exports the public API
- Removed the duplicate Pydantic `ToolFailureConfig`/`ToolFailureType` in `agentprobe/injector/types.py`; `agentprobe.injector` now exports the dataclass versions the injector actually accepts (the old export crashed `ToolFailureInjector` with `AttributeError`)
- `BaseAgent` protocol now matches the real adapter surface (`invoke(dict) -> dict`, `reset()`, `get_injector_summary()`); all three adapters gained `reset()` and an `injector` property
- Dependency floors corrected: `langchain>=1.0.0`, `langchain-core>=1.0.0`, `langgraph>=1.0.0` (the LangChain adapter needs `create_agent`); unused `langchain-community` dropped
- Tracer no longer suggests a non-existent `agentprobe[otlp]` extra
- Runner progress summary uses the same ceiling nearest-rank P99 as `MetricsCalculator`

### Added (API)
- `agentprobe[autogen]` extra pinning `pyautogen==0.1.14` and `openai<1.0`
- `agentprobe.benchmark.tasks.get_task()` and `corpus_task_fn()` to run the 55-query graded corpora through `BenchmarkRunner`; `run_benchmarks.py --query-set corpus`
- `runner.PAPER_PROMPTS` / `paper_task_fn` naming the five-prompt set every published batch used

### Removed
- Dead Pydantic schema layer `agentprobe/benchmark/types.py` (`TaskType`, `AgentFramework`, Pydantic `RunResult`/`BenchmarkConfig`/`BenchmarkResults`/`BenchmarkMetrics`) that no runner code used

### Changed
- README rewritten to state which taxonomy categories, frameworks, and LLM backends were actually validated in the paper, with metric definitions
- `ROADMAP.md` replaced by a pointer to the GitHub roadmap issue (the file described a pre-v1.0 build plan)

## [1.1.0] - 2026-11-14

### Added
- Phase 2 experiment runner (`run_experiment_v2.py`) with matched injection probability and answer-presence grading
- Qualification runner (`run_qualification.py`) for deterministic pipeline validation at p=1.0
- Model smoke test (`smoke_test_model.py`) for quick tool-calling verification
- AutoGen diagnostic (`autogen_diagnostic.py`) comparing direct OpenAI client vs AutoGen shim
- Cross-model analysis tooling (`analyze_cross_model.py`) and data-driven figure generation
- Checkpoint validation with exact record count, run ID range, and condition identity matching
- Resume safety: reject metadata mismatches (model, seed, n_runs) on experiment resume
- Full experiment data for Llama 3.1, Mistral 7B, and Qwen2.5 7B (Phase 2, qualification, diagnostic)
- Phase 1 data archived to `experiments/archive_v1/`
- Paper source map (`paper_source_map.json`) for batch-to-table provenance
- ORCID identifiers in CITATION.cff

### Fixed
- AutoGen adapter: patch legacy `functions`/`function_call` format for Ollama compatibility
- AutoGen output extraction: select correct assistant message instead of empty tool-call messages
- Numeric answer validation: word-boundary regex to prevent substring false positives (e.g., "12000" matching "120000")
- `recovery_rate` returns `None` (not `0.0`) when no failures occur in a condition
- P99 percentile: switched from floor-based to ceiling nearest-rank
- `None` recovery rate handling in reporting scripts, plot generation, and analysis
- Figure output directory aligned with LaTeX `\graphicspath`
- Pilot hung-invocation control flow and empty-output parsing

### Changed
- Manuscript updated with two-phase study, cross-model validation, and MDPI/MAKE formatting
- Phase 1 latency ratio corrected from 7x to 11x
- Scope claims narrowed to experimentally validated fault categories
- Removed uninformative chi-square test from identical-implementation comparison
- LaTeX commands use `\providecommand` for Overleaf/mdpi.cls compatibility

## [1.0.0] - 2026-09-13

### Added
- Initial public release
- Five-category failure taxonomy (Tool Call, Orchestration, Context, Latency, Consistency)
- Tool call fault injectors: timeout, malformed output, rate limit, API error
- OpenTelemetry-based tracing with Jaeger/Prometheus integration
- Benchmark runner with MTTR, failure rate, and P99 latency metrics
- Agent adapters for LangGraph, LangChain, and AutoGen
- 15 benchmark queries across tool use, RAG, and multi-agent tasks
- Phase 1 experiment data (1,050 runs)

[Unreleased]: https://github.com/chhayankjain/agentprobe-toolkit/compare/v1.10.0...main
[1.10.0]: https://github.com/chhayankjain/agentprobe-toolkit/compare/v1.9.3...v1.10.0
[1.9.3]: https://github.com/chhayankjain/agentprobe-toolkit/compare/v1.9.2...v1.9.3
[1.9.2]: https://github.com/chhayankjain/agentprobe-toolkit/compare/v1.9.1...v1.9.2
[1.9.1]: https://github.com/chhayankjain/agentprobe-toolkit/compare/v1.9.0...v1.9.1
[1.9.0]: https://github.com/chhayankjain/agentprobe-toolkit/compare/v1.8.0...v1.9.0
[1.8.0]: https://github.com/chhayankjain/agentprobe-toolkit/compare/v1.7.1...v1.8.0
[1.7.1]: https://github.com/chhayankjain/agentprobe-toolkit/compare/v1.7.0...v1.7.1
[1.7.0]: https://github.com/chhayankjain/agentprobe-toolkit/compare/v1.6.1...v1.7.0
[1.6.1]: https://github.com/chhayankjain/agentprobe-toolkit/compare/v1.6.0...v1.6.1
[1.6.0]: https://github.com/chhayankjain/agentprobe-toolkit/compare/v1.5.0...v1.6.0
[1.5.0]: https://github.com/chhayankjain/agentprobe-toolkit/compare/v1.4.0...v1.5.0
[1.4.0]: https://github.com/chhayankjain/agentprobe-toolkit/compare/v1.3.0...v1.4.0
[1.3.0]: https://github.com/chhayankjain/agentprobe-toolkit/compare/v1.2.0...v1.3.0
[1.2.0]: https://github.com/chhayankjain/agentprobe-toolkit/compare/v1.1.0...v1.2.0
[1.1.0]: https://github.com/chhayankjain/agentprobe-toolkit/compare/v1.0.0...v1.1.0
[1.0.0]: https://github.com/chhayankjain/agentprobe-toolkit/releases/tag/v1.0.0
