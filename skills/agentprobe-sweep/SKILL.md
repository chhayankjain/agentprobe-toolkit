---
name: agentprobe-sweep
description: Add AgentProbe Toolkit's offline failure sweep to a Python LLM agent's test suite. Use when someone wants to test how their agent handles tool errors, timeouts, rate limits, invalid tool arguments, runaway tool loops or empty model replies, or asks to add AgentProbe Toolkit to a repository. Covers checking fit, finding the entry point, keeping the run offline, writing the test, reading and verifying the report, regression tests and CI.
---

# Add an AgentProbe Toolkit failure sweep to a repository

AgentProbe Toolkit's `sweep()` runs an agent through standard failures in one pytest test: every tool
raises, times out, is rate limited and returns nothing; the model calls an unknown tool, sends
invalid arguments, keeps calling tools and replies with nothing. It scripts the model, so it needs
no API key and gives the same result every run. It tests the app's own handling code, not how a
real model reasons.

Docs: https://agentprobe-toolkit.pages.dev/guides/sweep/ and
https://agentprobe-toolkit.pages.dev/guides/adopt/. When this file and the docs disagree, the
docs for the installed version win.

## 1. Check that the sweep can reach the agent

Look at how the app calls its model before writing anything.

- **Supported:** LangChain or LangGraph chat models (any provider class, including `ChatOpenAI`
  and `ChatAnthropic`), and the OpenAI Python SDK's `client.chat.completions.create()` /
  `parse()`, sync or async, including Azure and OpenAI-compatible base URLs. Since 1.11, also
  LiteLLM's `completion()` / `acompletion()` for any provider (streaming and `Router` included).
  Since 1.12, also the Anthropic SDK called directly (`client.messages`, `client.beta.messages`)
  and the OpenAI Responses API (`client.responses`), streaming included.
- **Not supported yet:** LiteLLM's `responses()` and `text_completion()`, Google's SDK, Bedrock,
  and model calls the app sends itself over HTTP (`requests`, `httpx`). Inside a sweep, requests to
  the OpenAI completions API and those LiteLLM functions are
  refused, never sent; raw HTTP isn't, so the network guard below must be in place. If the
  agent's main model call goes through one of these, stop and tell the user: the sweep can't test
  that agent yet.
- Python 3.11 or later.

## 2. Install it as a test dependency only

The application never imports AgentProbe Toolkit. Pin it in the dev or test dependencies, using the
project's own tool (Poetry, uv, pip, `pyproject` extras). A LangChain or LangGraph app installs
the `[langchain]` extra:

```text
agentprobe-toolkit[langchain]==<latest release>; python_version >= "3.11"
```

From AgentProbe Toolkit 1.11, an app that calls the OpenAI SDK directly installs it with no extra
(`agentprobe-toolkit==<latest release>`): the sweep doesn't need LangChain. Before 1.11, use the
`[langchain]` extra for these apps too.

Keep the marker if the project's CI also runs Python 3.10: the test below then skips there.


## 3. Find the entry point

The sweep calls one function: `chat(question)` or `chat(question, session_id)`, returning the
text the user sees for this turn.

- Prefer the function the real route or handler calls (the HTTP handler, the CLI turn, the bot's
  message handler), so the app's own error handling and reply building are tested.
- If that function returns an `AIMessage`, a dict or a stream, write a small wrapper in the test
  that returns this turn's visible text only: the final reply of this turn, not the last
  non-empty message in the whole history, and for a streaming route the joined tokens it sent.
- A parameter named `session_id`, `session`, `thread_id` or `conversation_id` turns on the
  follow-up check (a second question in the same session). Pass it through when the app has
  sessions.
- Plain-function tools (an OpenAI-SDK agent's dict of functions) must be named with
  `tools_from=["module:ATTRIBUTE"]`, pointing at the dict, list or function the agent looks
  tools up in at call time. Without it, scenarios that would run a tool are skipped, never run.

## 4. Keep the run offline and side-effect free

The sweep answers every model request it intercepts and stubs every tool it can see, so a
correctly wired sweep never calls a provider or runs a real tool. Still, the app's import may
start clients, and a misdetected route could reach the network. Before running anything, add a
guard that loads before any app code:

```python
# tests/agent_failures/conftest.py
import os
import socket
import sys

LOCAL = {"127.0.0.1", "::1", "localhost", None}


def _block(event, args):
    if event == "socket.getaddrinfo" and args[0] not in LOCAL:
        raise ConnectionRefusedError(f"network blocked in the AgentProbe sweep: {args[0]!r}")
    if event == "socket.connect" and args[0].family in (socket.AF_INET, socket.AF_INET6):
        if args[1][0] not in LOCAL:
            raise ConnectionRefusedError(f"network blocked in the AgentProbe sweep: {args[1]!r}")


sys.addaudithook(_block)
# No real credential may reach the app: drop every API key, then set a dummy one for
# clients that insist on a key at construction.
for key in [k for k in os.environ if k.endswith("_API_KEY")]:
    del os.environ[key]
os.environ["OPENAI_API_KEY"] = os.environ["ANTHROPIC_API_KEY"] = "sk-dummy"
```

- The guard stays on for the rest of that pytest session (Python has no way to remove it), so keep
  the sweep tests in their own folder. If other tests in the same run need the network, run this
  folder in its own pytest invocation.
- Use dummy keys only. Never use, print or test a real credential found in the repository or
  environment.
- Tools with outside effects (payments, email, messages, shell, file writes, cloud APIs) must
  never run for real. LangChain tools are stubbed automatically; plain functions only through
  `tools_from`. If the report says a tool has no stub, its scenarios didn't run: leave it that way
  or add it to `tools_from`, never call the real tool.
- If the app needs a database or other services at import time, give it test doubles the
  project already uses (fixtures, in-memory stores) rather than real services.

## 5. Write the test

```python
# tests/agent_failures/test_agent_failures.py
import pytest

pytest.importorskip("agentprobe", minversion="<the pinned version>")
from agentprobe.sweep import sweep  # noqa: E402

from my_app.chat import chat  # the entry point from step 3  # noqa: E402


def test_chat_survives_standard_agent_failures():
    report = sweep(chat, "Where is order 42?")  # a question that makes the agent use its tools
    print(report)
    report.assert_ok()
```

- Use a question that leads the agent to its tools, in the app's own domain.
- More than five tools: raise `max_tools=` (the report names tools left out).
- Routers before the agent: `text_reply="<label>"` for a plain-text router,
  `overrides={"SchemaName": {"field": "value"}}` for structured output.
- Tools that catch their own errors and return a message: declare them with
  `tools_catch_errors={"tool": "<the exact message it returns>"}` (or per fault:
  `{"tool": {"error": "...", "timeout": "..."}}`).

## 6. Run it and verify every finding

Run only this test first (`pytest tests/agent_failures -s`). Read the report: problems are grouped
by cause, each with an example and the usual fix; `print(report.table())` lists every scenario.

Before calling anything a bug, check it:

1. **Read the code path** the scenario names, from the entry point to the reply.
2. **Tool faults are raised in place of the tool.** The tool's own code never ran. If the tool
   already catches that error and returns a message, it isn't a bug in the app: declare it with
   `tools_catch_errors` and rerun.
3. **Rule out the test wiring:** a wrong entry point, a wrapper that drops the reply, a fake model
   that hides tools (`bind_tools()` returning itself), a missing `tools_from`.
4. **Classify** each finding as a confirmed bug, a likely bug, a wiring problem in the test, a
   deliberate design choice (ask the user), or a wrong result from AgentProbe Toolkit. For a wrong
   result, write a local draft of an issue with a minimal repro and show it to the user; don't
   post it, or anything else, on the user's behalf without their approval. They can file it at
   https://github.com/chhayankjain/agentprobe-toolkit/issues.

Report the findings to the user with the code locations and the usual fix. Don't change app code
unless the user asks.

## 7. Gaps and waivers

A scenario that applies but couldn't be exercised is *not tested*, and `assert_ok()` fails until
it runs or is waived. Waive only what the user agrees is expected, by tool name, scenario name or
kind, with a comment saying why:

```python
report.assert_ok(waive=["Done"])  # Done ends the turn by design
```

A refused side call (a title through the older completions API, say) can be waived by the endpoint
key the report prints, such as `waive=["refused:POST /completions"]`. `waive` never hides a failure.

## 8. Keep a fix fixed

After a finding is fixed, keep its scenario as a fast regression test with `include=`:

```python
def test_a_looping_model_is_stopped():
    sweep(chat, "Where is order 42?", include=["stuck"]).assert_ok()
```

Kinds: `normal_call`, `tool_fault`, `tool_disconnect` (MCP tools), `tool_empty`, `unknown_tool`, `invalid_args`, `batch`,
`stuck`, `empty_reply`, `narration`, `stale_answer` and `cut_off_reply` (the last three since 1.12), `tool_error_reply`, `tool_slow` (needs `slow_tool=`),
`side_effect_timeout` (needs `side_effects=["refund"]`, since 1.13: the action goes through, the app sees a timeout and must not repeat it). To check what the
app told the user, assert on `report.result("<kind or scenario name>").answer`, but only where the
app wrote the text itself (a fallback, a limit message): wording that came from the scripted model
tests the script, not the app. Never log or upload `answer`: it's the app's raw, unredacted output.

## 9. Run it in CI

The test is an ordinary pytest test, so the existing test job runs it once AgentProbe Toolkit is in the
dev dependencies. For a separate job with its own line in the checks list, use the AgentProbe Toolkit
GitHub Action (1.11 or later). On pull requests it fails only on failures the base branch doesn't
have:

```yaml
jobs:
  agentprobe:
    runs-on: ubuntu-latest
    permissions:
      contents: read
    steps:
      - uses: actions/checkout@<commit of a v4+ release> # pin actions to commits
        with:
          persist-credentials: false
          fetch-depth: 0 # the base commit, for the comparison
      - uses: chhayankjain/agentprobe-toolkit@v1.12.0 # or a later release tag, or its commit
        with:
          tests: tests/agent_failures # the folder: the test and its network guard
          install: pip install -e ".[dev]" # installs the project and its test dependencies
```

It needs no secrets, and it runs its own release of AgentProbe Toolkit even when the project pins
another. Inputs and how it decides: https://agentprobe-toolkit.pages.dev/guides/adopt/.

## Don't

- Don't run the sweep without the network guard, or with real API keys.
- Don't stub, mock or monkeypatch the model yourself: the sweep intercepts the app's real model
  class. Run the app with its real provider class and a dummy key.
- Don't assert on wording the scripted model produced.
- Don't waive a gap to make the test pass without the user's agreement.
- Don't present a sweep pass as proof that a real model will answer well: it shows the app's
  handling survives the failures.
