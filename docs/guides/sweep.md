---
description: Run a LangChain or LangGraph agent through tool failures, invalid tool calls, a looping model and a broken follow-up in one pytest call, with no scenarios and no wiring.
---

# Sweep an agent for failures

!!! note "Stable since 1.12"
    `sweep()`, its options and its report follow the [API stability policy](../stability.md). A
    minor release may add scenarios and checks, so a sweep can find new problems in your app after
    an upgrade. `include=` keeps a CI test to the kinds of scenario you choose; a scenario or check
    added to one of those kinds still runs. `Probe.intercept()`, `compare` and the
    `agentprobe sweep` and `init` commands may still change.

The other guides test one failure at a time. A sweep runs your agent through a standard set of
failures in one call, without hand-written scenarios and without passing anything into your app:

```py
from agentprobe.sweep import sweep

from my_app import chat  # your entry point: chat(question) or chat(question, session_id)


def test_the_agent_survives_failures():
    sweep(chat, "Where is order 42?").assert_ok()
```

The runnable version is
[`examples/sweep`](https://github.com/chhayankjain/agentprobe-toolkit/tree/main/examples/sweep):
a LangGraph bot with a real `ChatOpenAI` model and real tools.

## Try it from the command line

Before writing a test, sweep the app as it is, from the project's folder and its Python
environment (*since 1.12*):

```text
agentprobe sweep my_app.chat:answer "Where is order 42?"
agentprobe sweep my_app.agent:support_agent.run "Where is order 42?" --tools-from my_app.tools:TOOLS
```

With [uv](https://docs.astral.sh/uv/), you can try it without adding a dependency to the project.
The first line is for a uv project, where uv may first create or update `.venv` and `uv.lock`, as with
any `uv run`. The second is for a project with a `requirements.txt`:

```text
uv run --with "agentprobe-toolkit>=1.12" agentprobe sweep my_app.chat:answer "Where is order 42?"
uv run --with-requirements requirements.txt --with "agentprobe-toolkit>=1.12" agentprobe sweep my_app.chat:answer "Where is order 42?"
```

`TARGET` is the function that answers a question (`module:function`), or an object's method
(`module:object.method`); an object with `invoke()` or `run()` is called through it. The CLI
supports these options from `sweep()`: `--tools-from`, `--include`, `--tools`, `--output-tools` and `--extra-tool-args`
(repeat them), `--max-tools N` (5 by default: raise it to sweep every tool; the report's tool-fault
line says when some weren't), `--tools-catch-errors NAME=MESSAGE` and `--overrides NAME=JSON`
(one value per tool), `--max-model-calls N` (a warning threshold for the stuck-model scenario), `--no-followup` and
`--timeout`. Use positive limits and synthetic data. The suggested command and files written
by `init` include your arguments. `--setup module:function`
runs first, to install the app's own test doubles; `--json PATH` also saves the report; `--table`
prints every scenario. `python -m agentprobe sweep` works too.

The app runs in its own Python process, **offline**. Before anything of the app is imported, the
command replaces provider API keys (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY` and others) with dummy
values and blocks all outbound traffic except loopback: a lookup, a connection or a datagram
(UDP) to another host fails at once. So does an HTTP request that asks a proxy on this machine for
another host, also when the app's own code names the proxy. The report lists each blocked host, even when the app caught the error,
and the error when the sweep can't run lists them too. Proxy settings (`HTTPS_PROXY` and the like, and the
system proxy that `urllib` and `requests` read) are cleared, so the app connects as it would without them.
The guard can't recognize requests to a SOCKS proxy, or to a proxy reached over TLS (`https://127.0.0.1:…`):
don't sweep an app that names one on loopback offline. The guard reads the start of each send: it misses a request
line that the app sends in pieces, and it blocks a body that itself starts with such a request line.
After app import and `--setup`, the guard blocks Python subprocess launches during the sweep.
On POSIX, AgentProbe first starts Python's resource tracker if needed so shared memory can
be registered for cleanup. If the tracker cannot start, the sweep stops before running the app's scenarios.
Programs started earlier can still access the network. Run only trusted apps and setup code.
The guard refuses new `multiprocessing` workers requested through "spawn" or "forkserver",
even if the forkserver started during setup. "fork" workers inherit the guard and share
their records of refused programs and blocked hosts with the parent. Wait for background
threads and workers to finish before returning from the agent. The CLI and saved reports use the same snapshot of refusals at
the end of the sweep. Later attempts remain blocked but fall outside that report.
If a worker cannot save a refused program’s name, the report still marks coverage as
incomplete and indicates that the name is unavailable.
If the snapshot includes a blocked launch, the sweep exits 1 and adds a `subprocess`
coverage gap to both explicit and automatically saved reports. The reloaded report has
`complete=False` and `assert_ok()` fails. Reports redact program names and show
`os.system` for shell commands to keep their text private.

If an existing audit hook prevents installation, the sweep exits 2 before running scenarios.
Use `--allow-subprocesses` only for programs you trust to stay offline. Loopback stays open,
so a local database or service the app talks to is reached. Use the app's own test doubles
for those.
`--allow-network` turns all of this off.

The exit status is 0 when every scenario that applies passed, 1 when one failed or wasn't
tested, and 2 when the sweep couldn't run (the target can't be imported, the app never called
a model the sweep serves, or the app ended the process itself, with `sys.exit()` or `os._exit()`:
an exit status only counts once the sweep has finished and reported).

### Keep it in CI

The command ends with the `agentprobe init` line for the same settings. It writes two files:

```text
agentprobe init my_app.chat:answer "Where is order 42?" --tools-from my_app.tools:TOOLS
```

- `tests/test_agentprobe_sweep.py`, a pytest test that runs exactly that `agentprobe sweep`
  command, so a local `pytest` reports what the command does;
- `.github/workflows/agentprobe.yml`, a workflow of its own, apart from the project's main CI. It
  has `permissions: contents: read`, its actions are pinned by commit SHA, and it installs
  AgentProbe as one wheel pinned by its hash, with `--no-deps` (the core package has no
  dependencies). It runs the sweep and adds the report to the job page.

`--install` sets the project's install command (by default `pip install -r requirements.txt`,
or `pip install .`), `--python` the Python version. Existing files are kept unless you pass
`--force`. The test skips where `agentprobe-toolkit` isn't installed, so the project's own CI
stays green; the workflow runs on pull requests and on pushes to the repository's default branch
(from git; `--branch` sets another). A question or option that contains `${{` or a line break is refused: the workflow's
`run:` step can't hold a line break, and GitHub Actions would evaluate `${{ … }}` before the
shell runs.

## What it does

- **Intercepts every LangChain chat model** in the process, wherever your app created it (at
  import time, in a factory, cached, compiled into a graph). The sweep answers every request
  itself, so no provider is called and no key is needed. Set a dummy key if your provider class
  insists on one at construction (`OPENAI_API_KEY=sk-dummy`).
- **Stubs every LangChain tool instance** before the agent runs: every tool alive when the sweep
  starts or created during it, through every entry point (`invoke`, `run`, and calling
  `tool.func` or `tool.coroutine` directly). Plain-function tools are stubbed when you name their
  registry with `tools_from`.
- **Finds your tools** from the schemas bound to the model, and generates valid arguments from
  them. A tool that no stub covers is **never run**: its scenarios are reported as not tested.
  The per-tool scenarios run for the first five tools the agent offers: raise `max_tools=` to
  test more, or name the ones you want in `tools=`. The report names any tool left out
  ("Tools: … (not tested: …)"). *Since 1.10.1 the report names them; before, they were left
  out silently.*

Then it runs each scenario in a fresh probe:

| Scenario | Fails when |
|---|---|
| each tool raises an error, times out, is rate limited | the request ends with the exception |
| each [MCP tool](#agents-with-mcp-tools) loses its server connection | the request ends with the exception |
| each tool returns nothing | the request ends with an exception |
| the model calls a tool that doesn't exist | the request ends with an exception |
| the model sends arguments that fail the tool's schema | the request ends with an exception |
| the model asks for two calls at once and one fails | a call that already succeeded runs again, or the request ends with the exception |
| the model keeps calling tools | the app doesn't stop it with a reply (the sweep stops answering after `loop_cap=60` calls) |
| the model returns an empty reply | the request ends with an exception |
| the model writes a line next to a tool call ("Let me check…"), then its turn after the result is empty (*since 1.12*) | the user gets that line as the answer, or no reply, or the request ends with an exception |
| the model answers one question, then returns an empty reply to the next one in the same session (*since 1.12*) | the user gets the first answer again, or no reply, or the request ends with an exception |
| the token limit cuts the model's reply off inside a tool call (*since 1.12*) | the app runs the tool with the half-written argument, never stops reading the stream, gives no reply, or the request ends with an exception |
| the model's provider refuses requests after a tool ran, as it does when you're rate limited (*since 1.13*) | the user gets no reply, or the provider's raw error as the reply, the app never stops asking, or the next question in the same session fails |
| with `side_effects=`, a tool's action goes through, but the app sees a timeout (*since 1.13*) | the app runs the action again by itself |
| with `slow_tool=`, one tool takes that many seconds | its result never reaches the model and the user gets no reply, or the request ends with an exception |

The tool faults are **raised in place of the tool**: its stub raises the error, and the tool's own
code never runs. So a failure there means the agent can't survive a tool that raises. If a tool
already catches its own errors (`except httpx.HTTPStatusError: return "(search failed: 503)"`),
it can't end the request this way, and the report doesn't know that. Check the tool's code before
treating the finding as a bug in your app.

In every scenario, a reply that's empty (no text, no exception) fails too: the user would see
nothing. That includes a streaming route that builds its reply from tokens and drops a message
the app adds itself, such as a limit reply. The sweep streams its scripted replies as tokens when
your app asks the model to stream, so streaming routes behave as they do with a real model.
*Since 1.9.1.*

The check reads what your entry point returns, so return the text the user sees for this turn.
If your app produces an `AIMessage`, a dict or a stream of events, return the final reply's text
from the current turn only (not the last non-empty message in the whole history, which can be
an earlier turn's answer). The streaming check sends each scripted reply as a single token; it
doesn't model partial streams or a stream that fails midway.

**Upgrading from 1.12:** a sweep without `include=` also runs `stopped_request`, for async apps that
take a session: an app that passed fails it when a request stopped while a tool runs leaves the session
unusable. It also runs `model_failure`, which fails when the user gets an empty reply or the provider's raw
error while the model is rate limited.

**Upgrading from 1.11:** a sweep without `include=` runs more scenarios, so an app that passed may now
fail one of them:

| Scenario | It fails when |
|---|---|
| `narration` | the user gets the line the model wrote next to a tool call ("Let me check...") as the answer |
| `stale_answer` | the user gets the first question's answer again for the second question |
| `cut_off_reply` | the app runs a tool call that the token limit cut off halfway |
| `tool_disconnect` (MCP tools only) | the request ends with an exception when the connection to the MCP server is lost |

Every scenario can also fail with the new cause `unpaired_tool_call`: the app sends the model a
[tool call without its result](#every-tool-call-keeps-its-result), which a provider refuses.

Each failure comes with its usual fix. To upgrade first and fix a new scenario's failure later, list the
kinds you already run in `include=`, and add the new ones when you're ready. That doesn't put off
`unpaired_tool_call`, which is checked in the scenarios you already run too: fix it when you upgrade.
`waive=` is for scenarios that weren't tested; it doesn't hide a failure.

**Upgrading from 1.9.0:** sweeps that passed may now fail with "The user gets an empty reply".
That's a real gap (the user saw nothing), not a flake: make the route return a visible reply,
such as a fallback message, for that case.

**Upgrading from 1.9:** some exceptions that used to be a *not tested* gap, which `waive=` could
hide, are now the `crash` cause, a failure it can't. The tool-failure finding is retitled "If a tool
raises, the request ends" (its key in `report.causes()` is still `tool_failure`). *Since 1.10.*

In the two-call scenario, the sweep tells the calls apart by the model's tool-call ID, which
LangChain passes to every tool run, so injected arguments and values your app sets itself don't
matter. Calls without one (plain functions, or a tool your app calls directly) are matched by the
arguments the model can see; if the sweep can't tell which call ran, the scenario is *not tested*
rather than passed. *Since 1.9.1.*

**The follow-up check.** If your entry point takes a session argument (`session_id`, `session`,
`thread_id` or `conversation_id`), every scenario also asks a second question in the same
session, and checks that it reaches the model and gets its own answer. This catches apps that
treat a failed step as an interrupt and "resume" it on the next message, answering the old
question and dropping the new one.

**An empty reply to the second question.** *Since 1.12.* One more scenario, `stale_answer`, answers
the first question normally and then returns nothing for the second. An app that looks back through
the session for the last reply with text sends the first answer again, as if it answered the new
question. With a single question there's no older answer to find, so the `empty_reply` scenario
can't show it. The scenario fails when the user gets the first answer again, their own question back, a
blank reply (also inside a response such as `{"answer": ""}`) or an exception. It passes when the app
asks the model again or sends its own message. It's reported as not tested when the first answer comes
back with new words around it, since the sweep can't tell a changing footer from a message that says
it's an earlier answer. It needs a session argument, and it doesn't apply when the app sends the second
question to the model without tools. `followup=False` turns it off.

**A request stopped while a tool runs.** *Since 1.13.* People press a stop button, close the tab or
press Ctrl-C while the agent is working. In an async app each of these cancels the request, often
after the model's tool call was saved and before its result was. OpenAI and Anthropic refuse a
conversation like that, so every later message in the session fails. The scenario, `stopped_request`,
cancels the first question's request while a tool is running, gives work the app left going (a task it
shields) up to half a second to finish once the tool has returned, and asks a second question in the
same session. It fails when:

- **the saved tool call has no result** (the cause `unpaired_tool_call`);
- **the second question doesn't get its answer**: the app resumes the old tool call instead, or
  ends with an exception.

Nothing is judged about the request that was stopped. The usual fix is to add a result such as
"Stopped by the user." for every open tool call before the next model request, or to save a turn only
when it's complete. The scenario needs a session argument and an async entry point, and it doesn't
apply when the tool blocks the app's event loop, since nothing can cancel the request then. Where it
doesn't apply, the report leaves it out, unless you ask for it with `include=`.
`followup=False` turns it off.

**The model is rate limited.** *Since 1.13.* Providers refuse requests when you reach a limit, often in
the middle of an answer. The scenario, `model_failure`, lets the model ask for a tool, and then raises the
provider's own exception (`openai.RateLimitError`, `anthropic.RateLimitError` or LiteLLM's) from every
request to that model until the turn ends, as the SDK does once its own retries are used up. Then the
model works again, and the sweep asks the second question. An app with no tool the sweep can call gets the
error on its first request. It fails when:

- **the user gets nothing, or the provider's raw error**, as the reply;
- **the app never stops asking** the model that is down;
- **the next question doesn't get its answer**, for apps that take a session.

A request that ends with the exception is a *warning*: the code that calls your app may turn it into a
message, and the sweep can't see that. So is a turn started again that runs the tool a second time. A
fallback to another model passes, since only the first one is down. An app that waits between
its own retries for longer than the sweep's `timeout=` is reported as not finishing in time. The sweep can build this error for the
OpenAI and Anthropic SDKs, their LangChain models, and LiteLLM. For other models the report leaves the
scenario out, unless you ask for it with `include=`. It doesn't play timeouts, server errors or a stream
that breaks halfway.

**A tool call cut off at the token limit.** *Since 1.12.* A model that reaches its output limit
while writing a tool call sends half of it: arguments that stop partway (`{"order_id": "ORDER-1`
for order `ORDER-1234`) and the finish reason `length`. The scenario, `cut_off_reply`, sends that reply once. It fails when:

- **the app runs the tool with the half-written value.** A lenient JSON parser turns
  `ORDER-1` into a valid argument, and the tool acts on the wrong order. LangChain does this
  when the model streams, so an ordinary LangGraph agent with `streaming=True` fails here;
- **the request never ends.** A streaming loop that waits for `stop` or `tool_calls` reads the
  finished stream forever. For OpenAI SDK streams the sweep stops the loop right away, instead of
  waiting for the timeout;
- **the request ends with an exception**, or the user gets no reply.

It passes when the app asks the model again, sends the model an error for the call, or replies
itself. The usual fix is to check the finish reason before running any tool call. The sweep cuts a
text argument, on the first working tool that has one. When none does (tools that take only numbers,
say), the arguments are complete except for the closing brace.

## Reading the report

`print(report)` starts with the counts and, under them, how many tools a fault actually ran on
(*since 1.12*). Read that line before the passes: a sweep where no tool fault ran says nothing yet
about failing tools, however many scenarios passed. The line is left out when the agent offered
no tools, or when the sweep asked for no tool fault (`include=["stuck"]`, say). Then it groups failed scenarios by cause, with
the usual fix for each:

```text
AgentProbe sweep: 16 scenarios (5 passed, 11 failed). Tools: lookup_order, refund
Tool faults ran on both tools.

3 problems found:

1. If a tool raises, the request ends (7 scenarios)
   Errors, timeouts and rate limits on both tools, and a failure in a two-call batch.
   e.g. lookup_order raises an error: raised in place of the tool, whose own code didn't run; the request ended with ToolCallAPIError: Tool API returned HTTP 503
   Usual fix: catch tool exceptions and send the error back to the model (...)
```

`report.table()` lists every scenario, and `report.causes()` returns the failed scenarios grouped
by cause. `report.to_markdown()` gives the same report as Markdown, and in GitHub Actions
`report.write_github_summary()` adds it to the job page (see
[Run it in CI](adopt.md#run-it-in-ci)).

**A sweep that didn't test something doesn't pass.** A scenario that applies to your agent but
couldn't be exercised is reported as *not tested*: a tool no stub covers, the fault scenarios of
a tool whose normal call already fails, a tool call the agent ignored, a finishing tool (like
`Done`) that ends the turn instead of running. A normal call that raises after the tool ran is a
gap too: the sweep's stub returns placeholder text in place of the tool's result, so an app that
reads fields of the real result (a tool that returns a dict) raises on the placeholder, and that's
no evidence of a bug. Waive it by the tool's name. `report.assert_ok()` fails on any failure and on any
of these gaps, and when no tool was found. Waive a gap explicitly when it's expected:

```py
sweep(chat, "Reply to this email").assert_ok(waive=["Done"])  # Done ends the turn by design
```

`waive` takes tool names, scenario names or scenario kinds, or `"refused:<endpoint>"` for a
scenario whose only gap is a refused request to that endpoint (see [Limits](#limits));
`allow_no_tools=True` accepts an agent
without tools. `waive` never hides a failure: an exception where the sweep made nothing fail and
before the stub ran (a normal call, a fault scenario, or two tool calls at once, that crash
before the tool is called) is a failure with the cause `crash`, not a gap. In a
full sweep, scenarios that don't apply to your agent (no tool takes arguments, say) are *not
applicable* and don't block. In a targeted sweep (below), a scenario you
asked for that doesn't apply is a coverage gap and fails `assert_ok()` unless waived.

### Save the report as JSON

`report.save("agentprobe-sweep.json")` writes the report as JSON, for a CI artifact or to compare
two runs. `SweepReport.load(path)` reads it back, and `report.to_dict()` gives the same data
without a file. *Since 1.11.*

```py
report = sweep(chat, "Where is order 42?")
report.save("agentprobe-sweep.json")
report.assert_ok()
```

It holds the tools, the counts per status and each scenario's name, status, detail, kind, tool,
fault, causes and model and tool call counts. Text is redacted as in the printed report, and the
agent's raw `answer` is left out. The layout carries `schema_version` (currently 1.1) and is
published as a [JSON Schema](../schemas/sweep-1.1.json), also in the package as
`agentprobe/schemas/sweep-1.1.json`. Within 1.x, fields are only added, and reports saved as
1.0 still load. Match scenarios on name, kind, tool and fault, since two can share a name.

Schema 1.1 adds `supported_kinds`: the scenario kinds the AgentProbe version that ran the
sweep supports, including those this sweep left out. `compare` uses it to tell a scenario the
base's version couldn't run from a new failure; for older reports it uses the saved
`agentprobe_version`. Keep baselines as the sweep wrote them: a report loaded and saved
again by a version before 1.12 loses `supported_kinds` and takes that version's number, so
`compare` would treat it as that version's report.

Schema 1.1 also adds `faults_asked` and `faulted_tools`: whether the sweep asked for tool
faults, and the tools a fault actually ran on. A loaded report prints the same tool-fault line
as the sweep did; for a report saved before 1.1, the line is inferred from its rows.

### Compare a pull request with main

`python -m agentprobe compare base.json head.json` compares two saved reports, scenario by
scenario: what newly fails, what is no longer tested, what was fixed, what's new or gone, and
which scenarios now take more model calls. It exits 1 when a scenario newly fails, or when the
newer report finds no tools where the older one found some (every tool's scenarios gone, so
nothing could fail). Failures the base branch already has don't block a pull request, and neither
does a failure of a scenario that the release which saved the base report didn't have yet (it's
listed under "Failing a scenario or check new in this AgentProbe version"). `--markdown` prints a table, and
`--summary` also adds it to the GitHub Actions job page. *Experimental since 1.11.*

```text
AgentProbe compare: REGRESSED.
Newly failing (1):
  - search times out: pass -> fail: the request ended with ToolCallTimeout: Tool call timed out
More model calls (1):
  - model keeps calling tools: pass -> pass (model calls 4 -> 17)
```

In Python, `agentprobe.compare.compare(base_report, head_report)` returns the same comparison:
`.newly_failing`, `.new_in_version`, `.newly_untested`, `.fixed`, `.new`, `.gone`, `.more_model_calls`, `.regressed`
and `.to_markdown()`.

In a pull request job, have the sweep test save its report to a path from the environment, run it
on the pull request and on the base branch, then compare:

```py
def test_chat_survives_standard_agent_failures():
    report = sweep(chat, "Where is order 42?")
    report.save(os.environ.get("AGENTPROBE_SWEEP_REPORT", "agentprobe-sweep.json"))
    report.assert_ok()
```

```yaml
      - run: AGENTPROBE_SWEEP_REPORT=$RUNNER_TEMP/head.json pytest tests/agent_failures || true
      - run: |
          git fetch --depth=1 origin "$GITHUB_BASE_REF"
          git worktree add "$RUNNER_TEMP/base" FETCH_HEAD
          cd "$RUNNER_TEMP/base"
          AGENTPROBE_SWEEP_REPORT=$RUNNER_TEMP/base.json pytest tests/agent_failures || true
      - run: python -m agentprobe compare "$RUNNER_TEMP/base.json" "$RUNNER_TEMP/head.json" --summary
```

The base run uses the base branch's code with this job's installed dependencies; install the
project from the base worktree first if they differ.

## Keep a finding as a regression test

*Since 1.9.* Once a sweep has found a problem and you've fixed it, keep that scenario running in CI with
`include`. Only the scenario kinds you name run, and failures still fail:

```py
def test_a_looping_model_is_stopped():
    sweep(chat, "Where is order 42?", include=["stuck"]).assert_ok()
```

The kinds are `normal_call`, `tool_fault`, `tool_disconnect` (MCP tools), `tool_empty`, `unknown_tool`, `invalid_args`, `batch`,
`stuck`, `empty_reply`, `narration`, `stale_answer`, `cut_off_reply`, `tool_error_reply`, `tool_slow`, `side_effect_timeout`, `stopped_request` and `model_failure` (`agentprobe.sweep.SCENARIO_KINDS`); the plain-reply
baseline always runs. `tool_slow` also needs `slow_tool=` (see [A tool that takes a
while](#a-tool-that-takes-a-while)), and `side_effect_timeout` needs `side_effects=` (see [Don't pay
twice](#dont-pay-twice)). A targeted sweep is strict about what you asked for: a requested kind that can't be
exercised, or doesn't apply to your agent, is reported as *not tested* and fails `assert_ok()`.
Tools need stubs only for the kinds you request: `empty_reply` or `unknown_tool` alone runs no
tool, so tools without a stub don't block it, while `normal_call`, `tool_fault`, `tool_disconnect`, `tool_empty`,
`tool_error_reply` and `tool_slow` still require a stub for every tool. An unknown kind or an empty list raises `ProbeError` before
the agent runs.

Hold the app to its own limits and check what it told the user. `over_budget="fail"` turns going
over `max_model_calls` in the stuck-model scenario into a failure (by default it's a warning), and
`report.result(...)` gives one scenario's result, by name or kind, including the agent's `answer`:

```py
def test_a_looping_model_is_stopped_at_the_limit():
    report = sweep(chat, "Where is order 42?", include=["stuck"],
                   max_model_calls=25, over_budget="fail")
    report.assert_ok()
    stuck = report.result("stuck")
    assert stuck.model_calls == 25
    assert "limit" in stuck.answer.lower()
```

### Don't pay twice

*Since 1.13.* A refund goes through, and the reply is lost on the way back. The app sees a timeout, tries
again, and the customer is paid twice. The final answer looks fine. Name the tools that act on the
outside world, and the sweep plays that lost reply for each of them:

```py
def test_a_refund_is_never_repeated():
    sweep(chat, "Refund order 42", side_effects=["refund"]).assert_ok()
```

It fails when the app runs the action again by itself, in a retry loop, a retry middleware or a restart
of the whole request. Tools you don't name are never judged: looking up a price twice is harmless.

The sweep compares that run with the same request when nothing fails. If your app normally runs the
action twice, two are expected, and a third fails. The table below is for an app that runs it once.

If your service ignores a repeated idempotency key, name the argument that carries it. Attempts with the
same key are then one effect, and the result says how many attempts there were:

```py
sweep(chat, "Refund order 42", side_effects={"refund": "idempotency_key"})
```

| After the timeout, the app | Result |
|---|---|
| tells the model or the user, and doesn't try again | pass |
| tries again with the same declared key | pass, "attempted 2 times with the same idempotency_key" |
| tries again with no key, or with a new one | **fail** (`duplicate_effect`) |
| calls another tool first (a status check), then tries again | not tested |
| runs the same tool call (same ID) again with other arguments | not tested |
| tries again with no key, or with a new one, and with an argument of its own class, which the sweep can't read | not tested |

A call with other arguments and no tool-call ID to match counts as another action: a plain function called
for another order is another refund.

After a status check, trying again is right if the first attempt never went through. The sweep's stubs return
placeholder text, so they can't answer that question. Test both answers with `probe()`, giving the
status tool's reply with [`returns()`](wrong-data.md).

What it doesn't see: your real service (it counts calls to the stub), a key the tool makes up inside its
own code, and a real model that asks for the refund again after reading the timeout.

### Every tool call keeps its result

OpenAI and Anthropic refuse a conversation (HTTP 400) that has a tool call with no result after
it, or a result whose call is gone. An app that catches a tool's exception, says "Sorry" and saves
the conversation as it is has given this answer, but the user's next message fails, and often every
one after it. The sweep reads each conversation the app sends in every scenario, the follow-up
question's included, and fails the scenario with the cause `unpaired_tool_call`. The usual ways to
get there:

- a tool raised, and no result was added for its call;
- the app stopped at a step limit before sending the last results;
- the token limit cut a call off, and the app kept it in the conversation;
- trimming the history removed a call and kept its result.

To fix it, add a result for every call before you save the conversation. An error message, or "not
run", will do. When the exception that ended the
request left the call behind, the report names that problem only, and `report.table()` still mentions the
call. Do both when you catch the exception: reply to the user, and add a result for the call. A call left over from another scenario isn't counted, and apps that use
`ChatOllama` aren't checked, because Ollama accepts such a conversation. *Since 1.12.*

If your own model class repairs the conversation just before sending it, the sweep reads it before
that repair and can report a problem the provider never sees: do the repair before calling the model.

### Check what the reply says, not only that there is one

Every scenario already fails when the reply is empty, because a user who sees nothing has been
told nothing. That check reads whether there is text, and nothing else: a route that answers
with "Done." passes it however little it explains. What the app promises to say is yours to
assert, and the report keeps each scenario's answer for exactly that.

Here the model returns nothing and the app answers with its own fallback. Pick that scenario,
then read the reply the app produced for it:

```py
def test_a_blank_model_reply_reaches_the_user_as_a_fallback():
    report = sweep(chat, "Where is order 42?", include=["empty_reply"])
    report.assert_ok()
    reply = report.result("empty_reply").answer
    assert "couldn't" in reply.lower()
```

`assert_ok()` is the sweep's own verdict: the request finished and the user got text. The second
check is yours: it reads `answer`, the app's output for that scenario, against what the app
claims it will say. Assert the app-specific outcome, such as its fallback wording, the failed
lookup's name, or the limit it told the user about; a green sweep says the app survived the
fault, not that it explained it.

The same check works wherever the app writes the reply itself. A tool fault whose error text the
app turns into its own message is read the same way, by the scenario's name:

```py
report = sweep(chat, "Where is order 42?", include=["tool_fault"])
report.assert_ok()
assert "couldn't" in report.result("lookup_order raises an error").answer.lower()
```

This is stable in CI because the reply under test is the app's own: a fallback, a limit message,
an error text. Where the words come from the model instead, they are the sweep's scripted replies,
so an assertion on that wording tests the script, not the app.

Answers are kept for your assertions only. They're the app's raw output, unredacted: the report
and `repr()` never print them, but `dataclasses.asdict()` on a result or report includes them, so
don't log or upload that output.

**The sweep stops** instead of carrying on when continuing could be unsafe or meaningless:

- a tool result reaches the model without going through a stub: some code answered the tool call
  outside AgentProbe Toolkit, so real tool code may have run (see *What isn't covered* below);
- a run doesn't finish within `timeout` (default 120 s). Its later model and tool calls are
  refused (see *Work that outlives the sweep*).

A pass means the agent handled the failure without crashing, looping, re-running a call or
losing the conversation. The model's replies are fixed text, so a sweep says nothing about
whether a real model would answer well.

## Tools that return their own errors

*Since 1.10.* Many tools catch their own failures and return a message instead of raising:

```py
async def web_search(query: str) -> str:
    try:
        ...
    except httpx.HTTPStatusError as e:
        return f"(search failed: {e.response.status_code})"
```

The sweep's raise scenarios don't apply to such a tool, because it can't end the request by
raising. What matters is what the agent does with the message. Declare each tool with the
message it really returns:

```py
report = sweep(chat, "What's new?", tools_catch_errors={"web_search": "(search failed: 503)"})
```

For each declared tool, the raise scenarios are *not applicable*, and two scenarios run instead.
In both, the sweep returns your message in place of the tool:

| Scenario | Passes when |
|---|---|
| the tool returns its error message, then a retry succeeds | the message reaches the model, the model's retry runs, and the retry's result reaches the model |
| the tool keeps returning its error message | every message reaches the model (the model retries twice), and the agent stops with a reply |

"Reaches the model" means the next model request carries the result under the tool-call ID the
model used. A message the agent swallows, answers itself, or files under another call's ID fails
with *A tool result doesn't reach the model*: an agent that tells the user "the search failed"
without the model seeing the message hasn't let the model react to it. An agent that raises on the message fails with *A
tool's error message ends the request*. An agent that doesn't run the model's retry has *not
tested* the retry. Any model request counts, with tools bound or not: a summarizer or a
structured-output call that reads the result received it. An agent with its own step limit that
runs the last call and then stops with a reply, without asking the model again, passes the
"keeps returning" scenario; if that happens on the retry, the retry is *not tested*. If the first
tool is declared to catch errors, the two-call batch returns its message instead of raising.

### Tools that catch some failures and not others

A tool often handles one failure and lets another escape: it returns a message when the service
answers with an error status, but a connection error or timeout still raises. Declare only the
faults it catches, each with its message (`"error"`, `"timeout"`, `"rate_limit"`, and `"disconnect"`
for an [MCP tool](#agents-with-mcp-tools)):

```py
report = sweep(
    chat,
    "Where is Berlin?",
    tools_catch_errors={"geocode": {"error": "Error querying the geocoding API."}},
)
```

The declared faults get the error-message scenarios above. The faults you don't name still
raise in place of the tool, so a timeout that would escape your tool is still tested. Faults that
share a message share one pair of scenarios; each different message gets its own pair.

In a targeted sweep, a requested raise scenario for a declared fault is *not applicable* when
the message declared for that same fault reached your agent in its place
(`include=["tool_fault", "tool_error_reply"]`). If that message was never returned (its
scenarios didn't run, or the request ended before the tool was called), nothing tested that
fault, and it's reported as *not tested*. The same goes for a declared tool whose normal call
ends the turn when `tool_error_reply` isn't requested: its faults are *not tested*, with a hint to
add it. With different messages for errors and timeouts,
each is tracked on its own.

These results are named **simulated error response, declared**, and the report lists the
declared tools. They rest on your declaration: the tool's own code never runs, so a pass says
the agent handles that message, not that the tool really catches its errors. Use the message
your tool actually returns. A name the sweep doesn't test, or an empty message, raises
`ProbeError`.

## Agents that stream their answer

Pass the streaming entry point itself: a function that yields the reply, an async generator, or a
LangGraph stream (*since 1.12*):

```py
report = sweep(lambda q: graph.stream({"messages": [("user", q)]}), "Where is order 42?")
```

The sweep reads the stream under its `timeout` and builds the answer from text it knows how to
read (see [Agents that stream their answer](../instrumentation.md#agents-that-stream-their-answer)).
A stream it can't read at all, such as LangGraph's `"debug"` mode, makes the scenario *not
tested*, so the sweep never passes on events it didn't understand.

## A tool that takes a while

*Since 1.10.* A streaming route often sends a keepalive while the agent is quiet, so a proxy
doesn't close the connection. If it waits with `asyncio.wait_for(stream.__anext__(), timeout=30)`,
every keepalive cancels the read it was waiting on. A tool that takes longer than that interval
is cut off: its result never reaches the model, and the user gets nothing. Fast tests never hit
it, because a stubbed tool returns at once.

`slow_tool=` makes one tool take that long, then return its usual result:

```py
def test_a_slow_tool_still_gets_an_answer():
    sweep(chat, "Where is order 42?", include=["tool_slow"], slow_tool=35).assert_ok()
```

It runs only when you ask for it, because it takes real time. A number slows the first tool whose
normal call works; `slow_tool={"search": 35}` picks the tool. Pick a delay just past your app's
quiet intervals (a keepalive, a proxy's idle timeout) and below your own tool deadline. If the
interval is a setting, lower it in the test and keep the delay small: what matters is the delay
compared with your timer, not the wall-clock time.

The result says how long the tool actually took, so you can see the delay happened and where the
app stopped waiting:

```text
FAIL  lookup takes 35 s to return: the app stopped the tool after 30.0 s of its 35 s
      (CancelledError); its result never reached the model, and the user got no reply
```

| Outcome | Status |
|---|---|
| the result reached the model under its tool-call ID, in the same turn | pass |
| the result never reached the model and the user got no reply | fail: "A slow tool's result never reaches the model" |
| the next request carried conflicting results under the call's ID | fail: "A tool result doesn't reach the model" |
| the request ended with an exception (a deadline that raises) | fail: "A slow tool ends the request" |
| the app replied without the result (a deadline with a message) | warning: check the reply tells the user the tool didn't finish |
| the app ran the call again and the re-run's result reached the model | warning: the slow call's own result was dropped |
| a tool without a tool-call ID that the model was asked for more than once | not tested: which call's result arrived can't be told |

Any model request in the turn counts as reaching the model, including a summarizer with no tools
bound and a structured-output call.

The fix for the keepalive case: keep one pending read and wait on it without cancelling it.

```py
pending = None
while True:
    pending = pending or asyncio.ensure_future(stream.__anext__())
    done, _ = await asyncio.wait({pending}, timeout=KEEPALIVE)
    if not done:
        yield ": keepalive\n\n"
        continue
    read, pending = pending, None
    try:
        event = read.result()
    except StopAsyncIteration:
        break
    ...
```

## Agents with MCP tools

*Since 1.12.* An agent that gets its tools from an MCP server through
[`langchain-mcp-adapters`](https://github.com/langchain-ai/langchain-mcp-adapters) is swept like any
other, with no extra setup:

```py
client = MultiServerMCPClient({"orders": {"transport": "stdio", "command": "python", "args": ["orders.py"]}})

async def answer(question: str) -> str:
    agent = create_agent(ChatOpenAI(model="gpt-4o-mini"), await client.get_tools())
    result = await agent.ainvoke({"messages": [("user", question)]})
    return result["messages"][-1].content

def test_agent_survives_failures():
    sweep(answer, "Where is order 42?").assert_ok()
```

The MCP server has to start, because the app asks it which tools it has. The sweep never calls those
tools: a call that works gets a text result in the installed adapter's format. From the
command line, a local (stdio) server needs `--allow-subprocesses`; it then runs outside
the command's network guard, so check that starting it is safe.

Each failure arrives the way a real one does:

| Failure | What the app gets | By default |
|---|---|---|
| The tool raises an error, or is rate limited | The adapter's own exception for the server's error result (`isError: true`) | The adapter sends it to the model, and the agent carries on (before 0.3, the request ends) |
| The call times out | `McpError` from the MCP client | The request ends |
| The server connection is lost (kind `tool_disconnect`) | `McpError` from the MCP client | The request ends |

So an agent with no error handling of its own usually passes the first row and fails the other two. To
fix those, catch the exception around the tool call and send the model a message, for example with
LangChain's `wrap_tool_call` middleware. With `handle_tool_errors=False` on the client, or an adapter older
than 0.3, the first row ends the request too, and the sweep reports it.

The adapter's `tool_interceptors` don't run in a sweep. If yours catch a failure, declare it in
[`tools_catch_errors`](#tools-that-return-their-own-errors). One message covers every fault, a lost
connection included; to declare that one alone, use the key `"disconnect"`. The message reaches the app
in the installed adapter's format.

## Agents that call the OpenAI or Anthropic SDK directly

The OpenAI SDK's `client.chat.completions.create()` and `parse()` are intercepted too, on every
client (sync and async, including Azure and OpenAI-compatible base URLs): the sweep returns real
`ChatCompletion` objects (chunks with `stream=True`), so your parsing code runs unchanged.

**No LangChain needed.** An app that only calls the OpenAI SDK installs the core package with
no extras (`pip install agentprobe-toolkit`): the sweep serves the SDK through its own
framework-neutral core, and LangChain's hooks are installed only when langchain-core is present.
*Since 1.11; before, the sweep needed the `[langchain]` extra even for these apps.*

**The Anthropic SDK and the OpenAI Responses API** are intercepted as well (*since 1.12*):

- Anthropic: `client.messages` and `client.beta.messages`, with `create()` (`stream=True`
  included), `stream()`, `parse()` and the SDK's tool runner.
- OpenAI: `client.responses`, with `create()` (`stream=True` included), `stream()`, `parse()` and
  `previous_response_id`.

Sync, async and raw responses work too. The sweep answers with the response body the provider
would send, and the installed SDK builds the objects and stream events your code gets from it.
Your client's key isn't used and nothing is sent. Token counting isn't a model reply, so it still
goes to the provider. A Responses API request with a custom tool (`"type": "custom"`) or with a
reference to an item from outside this run, or one to `/responses/compact`, is refused, and the sweep's report says so.

Tools are the difference. An agent that calls an SDK directly runs plain functions itself, which the sweep can't stub on
its own, so by default it **skips every scenario that would run a tool** and says so in the
report: no real tool code runs. Pass `tools_from` to name the agent's tool lookup;
the sweep stubs those functions
for each scenario:

```py
report = sweep(chat, "Weather in Austin?", tools_from=["my_app.tools:TOOLS"])
```

`tools_from` takes `"module:attribute"` entries naming a dict of `{name: function}`, a list, or a
single function. The stubs keep each function's signature, so arguments the model gets wrong still
raise `TypeError` the way the real function would, and the plain data your app attached to it
(`get_weather.tool_info = {...}`; *since 1.12*).

Name every place the app looks its tools up in. An agent module that does
`from my_app.tools import TOOLS` holds the dict under its own name, and a call through that name
would run the real tool:

```py
report = sweep(chat, "Weather in Austin?",
               tools_from=["my_app.tools:TOOLS", "my_app.agent:TOOLS"])
```

*Since 1.13*, the sweep looks for such places before it calls a tool, and again after the agent's
first run: a copy of the dict, a second name for it, a closure, a default argument or an object's
attribute that holds the function. A tool it finds there is **never called**. It's reported as
*not tested*, with the place. If the app copies the dict later, while it answers a tool call, its
copy holds that run's stubs. Later scenarios refuse calls through it, and a note in the report says
so.

*Since 1.13*, on Python 3.12 and later, the sweep also refuses a call to the function itself, such
as `from my_app.tools import charge` and then `charge(...)`. The app gets an error before the
function's first line runs, and each scenario where that happens is *not tested*, even if the app
catches the error. The app's own calls count too, such as a lookup before it asks the model. To
test such an app, name the place it calls the function from as well:

```py
report = sweep(chat, "Weather in Austin?",
               tools_from=["my_app.tools:TOOLS", "my_app.agent:get_weather"])
```

Such a call may come from an async function, a method or a function with a decorator. The sweep
uses `sys.monitoring` for this, with an ID that no debugger, profiler or coverage tool has (4 or
3), and gives it back afterwards.

A function kept in a dict beside its name or its schema, such as `{"name": "charge", "fn": charge}`,
needs no entry. The sweep puts its stub there too while it runs, so the tool is tested whether the
app calls it from there or not.

### Tool schemas with a field the app removes

The sweep checks that the schema names the registered function's parameters. A schema cannot
prove which callable the app dispatches to. Point `tools_from` at every lookup the app uses.
Some frameworks add
a field to every tool's schema, such as a `thought` the model fills in, and remove it before calling
the tool. Every tool scenario is then *not tested*, and the report names the field. If the app
really removes it, declare it (*since 1.12*):

```py
report = sweep(chat, "Where is order 42?", tools_from=["my_app.tools:TOOLS"],
               extra_tool_args=["thought"])
```

The sweep then leaves those names out when it ties the schema to the function, still fills them in
its scripted calls, and doesn't use them to tell two calls apart. Every parameter of the function
must still be in the schema. A declared name that no bound schema has is noted in the report, so a
misspelling doesn't go unnoticed.

With `extra_tool_args`, the sweep refuses a second, unregistered dict in the registry's module
that contains a callable under the same name. Register both maps if the app uses both.

## Agents that call LiteLLM

*Since 1.11.* `litellm.completion()` and `litellm.acompletion()` are intercepted for every
provider (an OpenAI, Anthropic or Ollama model, say), streaming included, as are calls through a
`litellm.Router` and a `completion` imported before the sweep (`from litellm import completion`).
The sweep answers through LiteLLM's own mock path, so your code gets LiteLLM's usual
`ModelResponse` or stream and nothing is sent. Frameworks that call models through LiteLLM are
covered the same way. Plain-function tools are named with `tools_from=`, as for the OpenAI SDK
above. No LangChain is needed.

`litellm.responses()` and `litellm.text_completion()` (and their async forms) are refused, never
sent, like the OpenAI APIs the sweep doesn't serve. A request with your own `mock_response` is
left alone. AgentProbe Toolkit never imports LiteLLM itself (importing it can download its price list):
it hooks LiteLLM when your app has imported it, or the moment it does. To keep that download
out of your tests too, set `LITELLM_LOCAL_MODEL_COST_MAP=True`: LiteLLM then uses the copy it
ships. A scripted step with
computed arguments can't be served through `acompletion()` yet: instead of blocking the event
loop, the request is recorded as unsupported, which fails the gate even if your app catches the
error, and `UnsupportedModelRequest` is raised. LiteLLM's logging callbacks (Langfuse, your own
loggers) never see a served request, since its conversation is scripted; where LiteLLM wouldn't
skip them (`litellm.global_disable_no_log_param`, a callback with `runs_on_no_log_requests`), the
request is refused instead. LiteLLM's cache is neither read nor written for a
request the sweep answers, so a cached reply can't stand in for the scripted one.

## Steering routers

Many apps call a model before the agent that uses tools:

- **A router that expects a label** (a plain completion with no tools): pass the label with
  `text_reply="complaint"`. The sweep answers tool-less requests with it.
- **Structured output** (`with_structured_output`): the sweep answers with an object generated
  from the schema, using the first value of each enum. Pick another value with
  `overrides={"RouterSchema": {"classification": "respond"}}`. `overrides` also sets tool
  arguments, by tool name.
- **Agents that must call a tool every turn** (`tool_choice="any"`) finish by calling a tool
  named like `Done`, `finish_task` or `final_answer` (a name, or a word after `_`, starting with
  `done`, `finish`, `final`, `complete` or `end`).
- **Structured output through a forced function** (pydantic-ai's `output_type=`, which forces a
  call to `final_result`; LangChain's `ToolStrategy`, which forces a call named after its schema):
  the sweep never calls a forced function it can't tie to a stub, since its real code could run.
  Declare the schema with `output_tools=["final_result"]`, with its values in `overrides=` when
  they steer the agent (`overrides={"final_result": {"action": "use_tools"}}`). Declared schemas
  end forced turns and get no tool scenarios of their own. The report names the forced function
  when this is what stopped the sweep.
  Declaring a name is your word that it has no code behind it, since the sweep will call it: only
  declare a schema, never a tool. A `tools_from` entry or a LangChain tool the sweep found raises
  `ProbeError`. *Since 1.11.*

## If no tools are found

The sweep sees tools only when they reach the model through `bind_tools()`. Test doubles often
drop them: a fake chat model whose `bind_tools()` returns itself hides every tool. The report
says so, names the fake model when it can, and `assert_ok()` fails. Run the agent with its real
provider model class and a dummy key instead; the sweep intercepts it.

## Using the interceptor in your own tests

`sweep()` is built on `Probe.intercept()`, which you can use with your own scripted model and
scenarios, still without wiring:

```py
from agentprobe.testing import probe, script

from my_app import answer


def test_a_refund_failure_is_reported():
    with probe() as p:
        model = p.model(
            script.tool_call("refund_order", {"order_id": "42", "reason": "damaged"}),
            script.reply("I couldn't start the refund yet."),
        )
        with p.intercept(model):  # LangChain models and tools, and the OpenAI SDK
            p.on("refund_order").always_fail(with_="api_error")
            result = p.run(answer, "Please refund order 42.")
    result.assert_no_crash()
```

`tools="probe"` (the default) records tool calls and applies `p.on(...)` scenarios; a tool with
no scenario runs for real. `tools="stub"` never runs the real tool. Everything is restored when
the `with` block ends, unless work started from it is still going (see [Work that outlives the
sweep](#work-that-outlives-the-sweep)). One intercept block can be active at a time per process.

## What isn't covered

The sweep stubs tools at the places it can see before anything runs. It can't see:

- **references taken before the sweep started**, such as `charge = charge_tool.func` stored in a
  module and called directly. Register the function's registry with `tools_from` instead.
- **plain functions** the agent runs itself, unless named with `tools_from`. Their scenarios are
  skipped as not tested, and never run.
- **a `tools_from` function called by its own name on Python 3.11**, or when other tools use both
  monitoring IDs. Every function is a global somewhere, so that alone doesn't show that the app
  calls it there. The same goes for a method called on its class or object, and for the function
  itself (not the dict's stub of it) that the app takes only while it answers a tool call. The
  sweep doesn't look into a paused generator or coroutine either.
- **a generator or coroutine of a tool that the app started before the sweep**, on any Python: the
  sweep refuses a start, not the rest of a run that was already under way.
- **a tool whose own code the sweep can't name**, on any Python: a class, a `functools.partial`, a
  function written in C, a method called on another object of its class, and a function inside a
  decorator that doesn't use `functools.wraps`.

Such a call runs the real code. The sweep notices it only when the call's result reaches the model:
it then reports it and stops once that run of the agent has ended, so the real code can have run
more than once by then. If the app returns its own reply without sending the result to the model,
the sweep goes on, and a later scenario can run the real code again.

## Work that outlives the sweep

Python can't stop a thread, and an agent can return while work it started is still going: a run
past its deadline, or a thread, thread-pool job or asyncio task it left running. Every later model
or tool call from that work is refused with `InterceptClosedError` instead of reaching a real
provider or tool. (A run past its deadline also stops the sweep.)

The registries named in `tools_from` stay stubbed until that work has finished, whether it's a
timed-out turn (the follow-up question included) or a thread or pool job a turn left running. Calls
from it are refused, calls from code outside any intercept block run the real tools, and the
original registry object is put back afterwards, unless something else replaced it in the meantime.

Work is recognised by the context it was started from. A thread started from a scenario carries
the scenario's context; a thread-pool job carries the context of the code that submitted it, so
pools that existed before the sweep count too; an asyncio task copies its context when it's
created. AgentProbe Toolkit's patches stay installed, passing everyone else's calls to the original
code, until all of that work has finished; then everything is restored.

Not recognised: work handed to a thread that existed before the sweep through your own queue,
callbacks scheduled with `loop.call_soon` or `call_later`, and other processes. A long-lived
worker thread that your app starts during the sweep keeps that scenario's context, so its later
calls are refused even when they serve a later scenario; start such workers before the sweep. For
hard isolation, run the sweep in its own process.

## Limits

- LangChain and LangGraph models and tools, the OpenAI SDK's chat completions, LiteLLM's
  `completion()`/`acompletion()` (*since 1.11*), and the OpenAI Responses API and the Anthropic
  SDK's messages (*since 1.12*) are intercepted. `litellm.responses()`, the older OpenAI
  completions API, Assistants runs, embeddings and non-chat LLMs aren't.
  While the sweep runs, a request to the OpenAI completions API or an Assistants run is refused,
  never sent to the provider, and the sweep's error names the API.
  A model-reply request through those two SDKs that the sweep didn't serve, such as one through a
  client method captured before the sweep started, is refused too; embeddings, moderation and token
  counting pass through. *Since 1.10.1.* A scenario in which the agent asked a refused API is
  *not tested*; if a side call (a title, say) is the only reason, waive just that endpoint with
  the key the report prints, `assert_ok(waive=["refused:POST /completions"])`. Each endpoint has
  one key, whether the call was direct or through a captured method; the method form
  (`"refused:client.completions.create()"`) works too, and IDs in a path are placeholders
  (`"refused:POST /threads/{thread_id}/runs"`). Batch
  jobs (OpenAI's `/batches`, Anthropic's `/messages/batches`) aren't blocked: they reach the
  provider and start real, billed work. Other clients aren't covered: Google's SDK, Bedrock,
  websocket APIs, and model calls an app sends itself over HTTP (`requests.post(".../chat/completions")`,
  `httpx` to `/v1/messages`) are neither answered nor refused, so they still reach the network.
  The sweep can't script those requests, and a scenario that needs one may wait on it until the
  timeout. **Block outbound network access in any test job you run as offline** (a
  `socket.socket.connect` guard in `conftest.py`, or a CI runner without egress), so such a call
  fails at once instead of reaching a provider.
- Infrastructure your app needs at runtime (a database checkpointer, a memory service) still
  needs a test stand-in; see [Use AgentProbe Toolkit with an existing app](existing-app.md).
- Of the model provider's errors, only a rate limit is swept (`model_failure`, *since 1.13*), as your
  app sees it once the SDK's own retries are used up. Interception skips those retries.
- Streaming is served as one chunk per response.
- Only native tool calls are scripted (the `tool_calls` field of a chat completion, or a LangChain
  `AIMessage.tool_calls`). Agents that prompt the model to write tool calls as text—for example,
  in a ReAct format (`Thought:` / `Action:` / `Action Input:`)—can't have those tools faulted by a
  sweep, because the app parses each call out of the reply text. Where the framework offers both
  modes, switch the agent to its native function-calling mode for the sweep.
