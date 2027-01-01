---
description: Add AgentProbe Toolkit's failure sweep to an existing agent project and keep it running in CI - what it installs, what it touches, how it stays compatible with new LangChain releases, and a ready-to-copy GitHub Actions job.
---

# Add AgentProbe Toolkit to an existing project

One test file and one dev dependency. This page answers what a maintainer asks before adding
them: what gets installed, what the tests touch, what happens when LangChain releases a new
version, and how to wire it into CI.

## The test

```py
# tests/test_agent_failures.py
from agentprobe.sweep import sweep
from my_app.chat import chat  # your agent's entry point: chat(question, session_id) -> reply

def test_chat_survives_standard_agent_failures():
    sweep(chat, "Where is order 42?").assert_ok()
```

That one call runs your agent through the standard failures for each tool the model is offered
(up to five by default; `max_tools=` raises it), including tools added later, with no scenarios to
write: tool errors, timeouts, rate limits and empty results, unknown tools and invalid
arguments, a model that keeps calling tools, an empty model reply (also after it narrates a tool
call, and to a second question), a tool call cut off at the token limit, and a follow-up
question in the same session. In one open-source app it ran 31 scenarios in about 3 seconds. See
[Sweep an agent for failures](sweep.md) for the report and the options, and
[Keep a finding as a regression test](sweep.md#keep-a-finding-as-a-regression-test) for targeted
tests that pin one fix.

### With a coding agent

The repository has an agent skill, [`skills/agentprobe-sweep/SKILL.md`](https://github.com/chhayankjain/agentprobe-toolkit/blob/main/skills/agentprobe-sweep/SKILL.md),
that walks a coding agent (Claude Code, or any agent that reads skill files) through these steps
in your repository: checking that the sweep can reach your agent, finding the entry point,
blocking the network before any of your code runs, writing the test, verifying each finding
before calling it a bug, and adding the CI job. Copy the `agentprobe-sweep` folder into your
project's `.claude/skills/` (or your agent's skills folder) and ask the agent to add an AgentProbe Toolkit
failure sweep.

## What it installs

The core package has **no required dependencies**. For an app that calls the OpenAI SDK
directly, that's all the sweep needs: install `agentprobe-toolkit` with no extras *(since 1.11)*.
For a LangChain or LangGraph app, the sweep uses the `[langchain]` extra, which
needs langchain-core 1.4.6, langchain 1.3.9 and langgraph 1.2.4 or later (see
[Framework versions](../reference/compatibility.md#framework-versions)). A project that's already
on those gets **one new package**: adding `agentprobe-toolkit[langchain]` to one open-source app's
dev dependencies added `agentprobe-toolkit` to its lockfile and changed no other version.

Add it to your dev or test dependencies only; your application never imports it:

=== "Poetry"

    ```bash
    poetry add --group dev "agentprobe-toolkit[langchain]==1.12.0"
    ```

=== "uv"

    ```bash
    uv add --dev "agentprobe-toolkit[langchain]==1.12.0"
    ```

=== "pip"

    ```text
    # requirements-dev.txt
    agentprobe-toolkit[langchain]==1.12.0
    ```

## What the tests touch

- **Offline failure testing.** AgentProbe Toolkit intercepts supported model calls (LangChain chat models
  and the OpenAI SDK) and replaces the tools it can see with local stubs, so the failure scenarios
  run without live provider requests or API costs. A dummy API key is enough for clients that
  insist on one. If a tool result ever reaches the model without going through a stub, the sweep
  stops instead of carrying on.
- **Scoped instrumentation.** The framework hooks are restored when the intercepted work finishes.
  Background work the agent started stays guarded until it completes, and its late model and tool
  calls are refused.
- **Compatibility checks.** Before activating interception, AgentProbe Toolkit checks the framework hooks
  it needs and reports a missing one with an actionable error, without patching anything.
  *(Since 1.9.)*

See [Sweep an agent for failures](sweep.md#what-isnt-covered) for the supported integrations and
where interception stops.

## When LangChain releases a new version

AgentProbe Toolkit runs nightly compatibility checks against the latest framework and provider SDK
releases, along with its minimum supported framework versions. The checks cover the unit tests
and examples, helping identify compatibility issues early. See
[Framework versions](../reference/compatibility.md#framework-versions) for the tested
configurations.

## Verify the package

Every release is built and published by this repository's release workflow, never from a
maintainer's machine, and each file carries a signed provenance attestation. See
[SECURITY.md](https://github.com/chhayankjain/agentprobe-toolkit/blob/main/SECURITY.md) for the
one-line checks for files from PyPI and from GitHub releases.

## Reading a failure

A failing sweep tells you what broke and how it's usually fixed, grouped by cause:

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

`print(report.table())` lists every scenario with its model and tool call counts.

## Run it in CI

The test is an ordinary pytest test, so the job you already have runs it once AgentProbe Toolkit is in your
dev dependencies. To give the sweep a job of its own, with its own line in the checks list, put
its tests in their own folder and add this workflow. It installs AgentProbe Toolkit explicitly, so it works
whichever package manager the project uses:

```yaml
# .github/workflows/agent-failures.yml
name: Agent failure sweep

on:
  push:
  pull_request:

permissions:
  contents: read

jobs:
  sweep:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1 # v7.0.1
        with:
          persist-credentials: false
      - uses: actions/setup-python@6d4fd22b20465ccc0f7354476588e8df7c9ca0e0 # v7.1.0
        with:
          python-version: "3.12"
      - run: pip install -e . "agentprobe-toolkit[langchain]==1.12.0" pytest
      - run: pytest tests/agent_failures -v
        env:
          OPENAI_API_KEY: sk-dummy # never used: the model is intercepted
```

A separate folder doesn't keep your regular job from collecting those tests: pytest still finds
them when it runs `tests/`. If the regular job shouldn't run them, have it skip the folder:
`pytest tests --ignore=tests/agent_failures`.

Every scenario is scripted, so there are no secrets to configure and no model output to vary: the
same code gives the same result on every run.

### Or use the GitHub Action

The AgentProbe Toolkit GitHub Action runs your tests, puts every sweep's report on the job page,
and on a pull request runs the same tests on the base branch and fails only on scenarios that
**newly** fail, so failures `main` already has don't block anyone. Your tests need no changes:
`sweep(...).assert_ok()` is enough.

```yaml
# .github/workflows/agent-failures.yml
name: Agent failure sweep

on:
  push:
  pull_request:

permissions:
  contents: read

jobs:
  sweep:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1 # v7.0.1
        with:
          persist-credentials: false
          fetch-depth: 0 # the base commit, for the comparison
      - uses: chhayankjain/agentprobe-toolkit@v1.12.0 # pin to a release (or its commit)
        with:
          tests: tests/agent_failures # pytest arguments
          install: pip install -e . # installs your project and its test dependencies
```

| Input | Default | |
|---|---|---|
| `tests` | `tests` | pytest arguments that select the AgentProbe Toolkit tests, split like a shell command line: quote a multiword value (`tests -k "chat and not slow"`) |
| `install` | `pip install -e .` | the command that installs your project, run in the repository and, on pull requests, in the base branch's copy |
| `python-version` | `3.12` | 3.11 or later |
| `compare` | `true` | on pull requests, compare with the base branch and fail only on new failures; `false` fails on any failure |

It installs the AgentProbe Toolkit version of the action's own release after your `install` command
(LangChain, if your app uses it, comes from that command), so a version your project pins doesn't replace it; if the tests
would still import another copy, it stops before running them. It needs only `contents: read`: it posts no comments, so it works on pull requests from forks. Each
sweep's report is saved (`AGENTPROBE_REPORT_DIR`, below) and uploaded as the `agentprobe-reports`
artifact. It runs on Linux and macOS runners.

How it decides:

- **On a push**, any test failure fails the job.
- **On a pull request**, it also runs the tests on the base branch, in a separate checkout and a
  separate Python environment, so neither install affects the other. The job fails when a sweep
  scenario newly fails, or when any test fails on the pull request that didn't fail on the base
  branch (compared test by test, so a new failure isn't hidden by a different failure the base
  branch had). Failures the base branch already has don't fail it.
- **Without a valid baseline**, it compares nothing and fails on any failure, as on a push: when
  the base commit can't be fetched or installed, or when pytest on the base branch doesn't finish
  with results (a collection error, an interrupted run, no tests).
- pytest collecting no tests on the pull request, or a comparison that can't run, fails the job.

The output `regressed` is `"true"` when it failed. *Since 1.11.*

Without the action, set `AGENTPROBE_REPORT_DIR` to a folder: every `sweep()` then saves its report
there. A report never holds a parameter value of the test, which may be private. Its `label`
shows the test with each parameter replaced by its position
(`tests/test_chat.py::test_chat[customer#0]`), for reading only. To match a test case across runs,
each report has a `test_id`: with `AGENTPROBE_REPORT_KEY` set, a hash of the full test ID and the
sweep's question and options, keyed with it, so each sweep is matched with itself even when
parameters or sweeps are reordered, and the hash means nothing without the key. The action sets a
random key per job for both runs. Without a key, a test without parameters is identified by its
name and the sweep's options, and a parametrized test has no identity. A sweep run from a script
outside pytest (`python tests/manual/agentprobe_sweep.py`) is identified by the script's path
relative to the working directory. A report without an identity (a parametrized test without a key,
a second sweep in the same test or script with the same question and options, or a sweep run from
`python -c` or a notebook) can't be matched, so `compare` refuses the folders and says which and
why, rather than pairing reports by order. Each report also records `key_id`, a fingerprint of the
key that reveals nothing about it: folders made with different keys are refused, while a sweep
whose question or options changed is compared as a new sweep (its failures count as new), and the
output says so. Timeout, session, per-tool delays and nested argument values are part of the comparison.
For nonempty `overrides` or `tools_catch_errors`, use the same private
`AGENTPROBE_REPORT_KEY` for both folders. Without it, or for settings that cannot be
represented as JSON with string keys, reports are saved but folder comparison exits 2.
Regenerate both folders together when upgrading so both use the same matching rules.
The key is read when pytest starts and when AgentProbe Toolkit
is imported, so an app that clears `*_KEY` variables later doesn't lose it. A pull request whose
sweep finds no tools at all, where the base branch found some, counts as a regression: the sweep no
longer reaches the agent's tools. A second sweep in the same test gets
`-2`, and an existing file is never overwritten. `python -m agentprobe summary FOLDER` adds the
reports to the job page, `python -m agentprobe compare BASE_FOLDER HEAD_FOLDER` compares two runs
report by report, and `python -m agentprobe compare-tests BASE.xml HEAD.xml` compares two pytest
`--junitxml` files test by test.

### See the results on the job page

In GitHub Actions, `report.write_github_summary()` adds the report to the job's summary page, so a
reviewer sees which failure scenarios failed, and the usual fix for each, without opening the log.
Outside GitHub Actions it writes nothing. Write the summary before `assert_ok()`, which raises on
a failure:

```py
def test_chat_survives_standard_agent_failures():
    report = sweep(chat, "Where is order 42?")
    report.write_github_summary(title="Chat agent")
    report.assert_ok()
```

The summary lists the problems found with the usual fix for each, then the scenarios that failed,
warned or weren't tested, and every scenario in a collapsed table. Its text is redacted like the
printed report, app text is escaped so it can't add HTML to the page, and it stays under 60,000
characters. `report.to_markdown()` returns the same Markdown, for a pull request comment, say.
*Since 1.11.*
