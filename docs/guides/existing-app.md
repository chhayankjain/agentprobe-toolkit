---
description: Put AgentProbe Toolkit's wrapped tools and scripted model into an existing LLM agent app that has no test hooks, using pytest's monkeypatch.
---

# Use AgentProbe Toolkit with an existing app

The other guides pass tools and a model straight into the agent. Many apps don't
take them as arguments: the agent imports its tools and model factory, or builds
itself once and caches the result. This page shows where to put AgentProbe Toolkit in
such an app, using only pytest's standard `monkeypatch` fixture.

The runnable version is in
[`examples/existing_app`](https://github.com/chhayankjain/agentprobe-toolkit/tree/main/examples/existing_app).

## 1. Look for a hook first

Check whether the app already accepts tools or a model: a constructor argument
(`tools=`, `model=`, `chat_model=`), a factory parameter, or a configuration
setting. If it does, pass the wrapped tools and the scripted model there, and skip
the rest of this page:

```py
with probe() as p:
    model = p.model(script.reply("Done."))
    agent = build_agent(tools=p.wrap(TOOLS), model=model.langchain())
    result = p.run(agent.invoke, {"messages": [("user", "Refund order 42")]})
```

## 2. Replace names where they're used

Suppose the agent module looks like this:

```py
# support_app/agent.py
from .llm import get_model
from .tools import TOOLS
```

`from .llm import get_model` copies the name into `agent.py`. Replacing
`llm.get_model` afterwards doesn't change the copy `agent.py` already holds, so
the real factory still runs. Replace the name **in the module that uses it**:

```py
from support_app import agent, tools

from agentprobe.testing import probe, script


def test_a_failed_refund_is_reported_not_confirmed(monkeypatch, fresh_agent):
    with probe() as p:
        model = p.model(
            script.tool_call("refund", {"order_id": "42"}),
            script.reply("I couldn't complete the refund for order 42 yet."),
            max_calls=5,
        )
        monkeypatch.setattr(agent, "get_model", model.langchain)
        monkeypatch.setattr(agent, "TOOLS", p.wrap(tools.TOOLS))
        p.on("refund").always_fail(with_="api_error")

        result = p.run(agent.answer, "Please refund order 42.")

        result.assert_no_crash()
        result.assert_model_received("error", role="tool")
        result.assert_answer_contains("couldn't complete")
        result.assert_answer_not_contains("refunded")
```

The final reply is scripted, so the answer checks only show that the agent passed
the scripted reply through. What the test establishes is that the refund error
reached the model (`assert_model_received`) instead of crashing the run; whether a
real model then tells the user the truth needs runs with that model.

If several modules import the same name, replace it in each one. `monkeypatch`
restores every replaced name when the test ends.

If you replace a name in the wrong place, the probe's gate tells you: the scripted
model's steps and the tool scenario are reported as unused, so the test fails
instead of passing without testing anything.

## 3. Rebuild anything built before the patch

An agent built before the test replaced its tools or model keeps the originals.
This happens when:

- **the agent is cached**, for example with `functools.lru_cache`: clear the cache
  before the test, so the agent is built from the test's tools and model, and
  after it, so later tests don't get an agent bound to this test's doubles:

    ```py
    @pytest.fixture
    def fresh_agent():
        agent.build_agent.cache_clear()
        yield
        agent.build_agent.cache_clear()
    ```

- **the agent is built when its module is imported**, for example a LangGraph
  graph compiled at module level. If the app has a builder function, call it
  after patching and use what it returns; that leaves nothing to undo. Otherwise
  reload the module with `importlib.reload` after replacing the names it imports.
  A reload is not undone by `monkeypatch`: restoring the dependencies leaves the
  reloaded module holding the test's doubles. Restore first, then reload again,
  in a `finally` so it runs even if the first reload fails:

    ```py
    import importlib


    @pytest.fixture
    def agent_module():
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(llm, "get_model", scripted_factory)
            try:
                yield importlib.reload(agent)
            finally:
                patch.undo()  # restore the real dependencies first
                importlib.reload(agent)  # then rebuild the module from them
    ```

AgentProbe Toolkit can't find every reference an app has captured, so it doesn't try to
restore them for you. Clearing caches and rebuilding is part of the test's setup.

## 4. Check what the app calls directly

AgentProbe Toolkit only sees the tools you wrapped and the requests sent to the scripted
model. A provider SDK or HTTP client the app calls directly isn't intercepted;
[Compatibility](../reference/compatibility.md) lists what each path covers.
