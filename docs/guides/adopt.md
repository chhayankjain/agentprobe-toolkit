---
description: Add AgentProbe's failure sweep to an existing agent project and keep it running in CI - what it installs, what it touches, how it stays compatible with new LangChain releases, and a ready-to-copy GitHub Actions job.
---

# Add AgentProbe to an existing project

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
arguments, a model that keeps calling tools, an empty model reply, and a follow-up question in the
same session. In one open-source app it ran 31 scenarios in about 3 seconds. See
[Sweep an agent for failures](sweep.md) for the report and the options, and
[Keep a finding as a regression test](sweep.md#keep-a-finding-as-a-regression-test) for targeted
tests that pin one fix.

### With a coding agent

The repository has an agent skill, [`skills/agentprobe-sweep/SKILL.md`](https://github.com/chhayankjain/agentprobe-toolkit/blob/main/skills/agentprobe-sweep/SKILL.md),
that walks a coding agent (Claude Code, or any agent that reads skill files) through these steps
in your repository: checking that the sweep can reach your agent, finding the entry point,
blocking the network before any of your code runs, writing the test, verifying each finding
before calling it a bug, and adding the CI job. Copy the `agentprobe-sweep` folder into your
project's `.claude/skills/` (or your agent's skills folder) and ask the agent to add an AgentProbe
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
    poetry add --group dev "agentprobe-toolkit[langchain]==1.10.1"
    ```

=== "uv"

    ```bash
    uv add --dev "agentprobe-toolkit[langchain]==1.10.1"
    ```

=== "pip"

    ```text
    # requirements-dev.txt
    agentprobe-toolkit[langchain]==1.10.1
    ```

## What the tests touch

- **Offline failure testing.** AgentProbe intercepts supported model calls (LangChain chat models
  and the OpenAI SDK) and replaces the tools it can see with local stubs, so the failure scenarios
  run without live provider requests or API costs. A dummy API key is enough for clients that
  insist on one. If a tool result ever reaches the model without going through a stub, the sweep
  stops instead of carrying on.
- **Scoped instrumentation.** The framework hooks are restored when the intercepted work finishes.
  Background work the agent started stays guarded until it completes, and its late model and tool
  calls are refused.
- **Compatibility checks.** Before activating interception, AgentProbe checks the framework hooks
  it needs and reports a missing one with an actionable error, without patching anything.
  *(Since 1.9.)*

See [Sweep an agent for failures](sweep.md#what-isnt-covered) for the supported integrations and
where interception stops.

## When LangChain releases a new version

AgentProbe runs nightly compatibility checks against the latest framework and provider SDK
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
AgentProbe sweep: 16 scenarios (7 passed, 9 failed). Tools: lookup_order, refund_order

3 problems found:

1. If a tool raises, the request ends (7 scenarios)
   Errors, timeouts and rate limits on both tools, and a failure in a two-call batch.
   e.g. lookup_order raises an error: raised in place of the tool, whose own code didn't run; the request ended with ToolCallAPIError: Tool API returned HTTP 503
   Usual fix: catch tool exceptions and send the error back to the model (LangGraph: ToolNode(handle_tool_errors=True), or try/except around each tool call). The sweep raised these errors in place of the tools, so their own code didn't run: a tool that already catches its errors and returns a message can't end the request this way.

2. A model that keeps calling tools isn't stopped cleanly (1 scenario)
   e.g. model keeps calling tools: not stopped: still calling tools after 60 model calls (the sweep's limit; raise loop_cap= if the agent has a higher one)
   Usual fix: set a step limit (LangGraph: recursion_limit) and return a clear reply when it's reached, instead of an error.

3. The user gets an empty reply (1 scenario)
   e.g. model returns an empty reply: the request ended without an error, but the user got no visible reply
   Usual fix: make every path end with a visible reply: the model's answer, or your own message when a limit or an error stops the run. A streaming route must send that message too, even when no tokens were streamed.
```

`print(report.table())` lists every scenario with its model and tool call counts.

## Run it in CI

The test is an ordinary pytest test, so the job you already have runs it once AgentProbe is in your
dev dependencies. To give the sweep a job of its own, with its own line in the checks list, put
its tests in their own folder and add this workflow. It installs AgentProbe explicitly, so it works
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
      - run: pip install -e . "agentprobe-toolkit[langchain]==1.10.1" pytest
      - run: pytest tests/agent_failures -v
        env:
          OPENAI_API_KEY: sk-dummy # never used: the model is intercepted
```

A separate folder doesn't keep your regular job from collecting those tests: pytest still finds
them when it runs `tests/`. If the regular job shouldn't run them, have it skip the folder:
`pytest tests --ignore=tests/agent_failures`.

Every scenario is scripted, so there are no secrets to configure and no model output to vary: the
same code gives the same result on every run.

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
