"""Research prototype (#207): record and mutate what LangChain chat models are sent.

Loaded into the suite under test with ``-p agentprobe_mutation_plugin`` by ``mutate.py``;
not part of the agentprobe package. It patches ``BaseChatModel._generate_with_cache`` and
``_agenerate_with_cache``, so every LangChain chat model goes through it, including the
suite's own fake or scripted models, without any change to the suite.

Environment:
  APM_RECORD  path of a JSON-lines file to append events to (required)
  APM_MUTATE  JSON naming one site to mutate: {"op", "test", "request", "message", "fingerprint"}
  APM_ONLY    node ID of the one test to run; every other collected test is deselected

Events hold positions, roles, tool names, exception type names and outcomes, never message
content. Test node IDs are recorded for the driver, which must not export them: a parametrized
test's ID contains its parameter values. Each test also gets a ``label`` that is safe to show.
"""

from __future__ import annotations

import contextvars
import inspect
import json
import os
import threading
from typing import Any

import pytest

_LOCK = threading.Lock()
_STATE: dict[str, Any] = {"test": None, "requests": 0}
_RECORD = os.environ.get("APM_RECORD")
_MUTATE = json.loads(os.environ["APM_MUTATE"]) if os.environ.get("APM_MUTATE") else None
_ONLY = os.environ.get("APM_ONLY")
# Set while a LangChain chat model is being called, so the SDK call it makes underneath
# isn't also counted as an unsupported model call.
_IN_LANGCHAIN: contextvars.ContextVar[bool] = contextvars.ContextVar("apm_lc", default=False)


def _emit(event: dict[str, Any]) -> None:
    if not _RECORD:
        return
    with _LOCK, open(_RECORD, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(event) + "\n")


def _tool_sites(model: Any, messages: list[Any]) -> list[dict[str, Any]]:
    """Every tool result in one request, with a fingerprint that is stable between runs.

    The fingerprint leaves out content and tool-call IDs, which can be random per run."""
    sites, batch_pos = [], 0
    for index, message in enumerate(messages):
        if getattr(message, "type", None) == "tool":
            sites.append(
                {
                    "message": index,
                    "fingerprint": {
                        "model": type(model).__name__,
                        "role": "tool",
                        "tool": getattr(message, "name", None),
                        "batch_pos": batch_pos,
                    },
                }
            )
            batch_pos += 1
        else:
            batch_pos = 0
    return sites


def _before_request(model: Any, messages: Any) -> Any:
    messages = list(messages)
    with _LOCK:
        test = _STATE["test"]
        request = _STATE["requests"]
        _STATE["requests"] += 1
    sites = _tool_sites(model, messages)
    _emit(
        {
            "kind": "request",
            "test": test,
            "request": request,
            "model": type(model).__name__,
            "sites": sites,
        }
    )
    m = _MUTATE
    if m and m["test"] == test and m["request"] == request:
        found = next((s for s in sites if s["message"] == m["message"]), None)
        if found is None or found["fingerprint"] != m["fingerprint"]:
            _emit(
                {
                    "kind": "mismatch",
                    "test": test,
                    "request": request,
                    "expected": m["fingerprint"],
                    "found": found and found["fingerprint"],
                }
            )
        elif m["op"] == "drop-tool-result":
            del messages[m["message"]]
            _emit({"kind": "fired", "test": test, "request": request, "message": m["message"]})
    return messages


def _unsupported(sdk: str) -> None:
    if not _IN_LANGCHAIN.get():
        _emit({"kind": "unsupported", "test": _STATE["test"], "sdk": sdk})


def _watch(owner: Any, name: str, sdk: str) -> None:
    """Record calls a model SDK makes outside LangChain; they're seen but can't be mutated."""
    original = getattr(owner, name, None)
    if original is None:
        return
    if inspect.iscoroutinefunction(original):

        async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
            _unsupported(sdk)
            return await original(*args, **kwargs)

        setattr(owner, name, async_wrapper)
    else:

        def wrapper(*args: Any, **kwargs: Any) -> Any:
            _unsupported(sdk)
            return original(*args, **kwargs)

        setattr(owner, name, wrapper)


def _install_sdk_watchers() -> None:
    try:
        from openai.resources.chat import completions as oa
    except ImportError:
        pass
    else:
        _watch(oa.Completions, "create", "openai")
        _watch(oa.AsyncCompletions, "create", "openai")
    try:
        from anthropic.resources import messages as an
    except ImportError:
        pass
    else:
        _watch(an.Messages, "create", "anthropic")
        _watch(an.AsyncMessages, "create", "anthropic")


def _install() -> None:
    from langchain_core.language_models.chat_models import BaseChatModel
    from langchain_core.tools import BaseTool

    generate = BaseChatModel._generate_with_cache
    agenerate = BaseChatModel._agenerate_with_cache

    def _generate_with_cache(self, messages, *args, **kwargs):  # type: ignore[no-untyped-def]
        token = _IN_LANGCHAIN.set(True)
        try:
            return generate(self, _before_request(self, messages), *args, **kwargs)
        finally:
            _IN_LANGCHAIN.reset(token)

    async def _agenerate_with_cache(self, messages, *args, **kwargs):  # type: ignore[no-untyped-def]
        token = _IN_LANGCHAIN.set(True)
        try:
            return await agenerate(self, _before_request(self, messages), *args, **kwargs)
        finally:
            _IN_LANGCHAIN.reset(token)

    BaseChatModel._generate_with_cache = _generate_with_cache  # type: ignore[method-assign]
    BaseChatModel._agenerate_with_cache = _agenerate_with_cache  # type: ignore[method-assign]

    run, arun = BaseTool.run, BaseTool.arun

    def tool_run(self, *args, **kwargs):  # type: ignore[no-untyped-def]
        _emit({"kind": "tool", "test": _STATE["test"], "name": self.name})
        return run(self, *args, **kwargs)

    async def tool_arun(self, *args, **kwargs):  # type: ignore[no-untyped-def]
        _emit({"kind": "tool", "test": _STATE["test"], "name": self.name})
        return await arun(self, *args, **kwargs)

    BaseTool.run = tool_run  # type: ignore[method-assign]
    BaseTool.arun = tool_arun  # type: ignore[method-assign]


def pytest_configure(config: pytest.Config) -> None:
    # Lets the driver tell "the plugin ran and saw nothing" from "pytest never got this far".
    _emit({"kind": "configured"})
    _install_sdk_watchers()
    try:
        _install()
    except ImportError:
        _emit({"kind": "no-langchain"})


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if _ONLY is not None:
        keep = [i for i in items if i.nodeid == _ONLY]
        config.hook.pytest_deselected(items=[i for i in items if i.nodeid != _ONLY])
        items[:] = keep
    # A label without parameter values: "tests/test_x.py::test_y[param 2]".
    seen: dict[str, int] = {}
    for item in items:
        base, bracket, _ = item.nodeid.partition("[")
        if bracket:
            seen[base] = seen.get(base, 0) + 1
            label = f"{base}[param {seen[base]}]"
        else:
            label = base
        _emit({"kind": "collected", "test": item.nodeid, "label": label})


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_protocol(item: pytest.Item, nextitem: Any):  # type: ignore[no-untyped-def]
    with _LOCK:
        _STATE["test"], _STATE["requests"] = item.nodeid, 0
    yield
    with _LOCK:
        _STATE["test"] = None


_OUTCOMES: dict[str, dict[str, Any]] = {}


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item: pytest.Item, call: pytest.CallInfo[None]):  # type: ignore[no-untyped-def]
    outcome = yield
    report = outcome.get_result()
    if report.failed and call.excinfo is not None:
        # Only the exception's type name, never its message (which can hold test data).
        # An assertion failing is the test checking something; any other exception means the
        # run broke (often the suite's own fake model reading the data that was removed).
        kind = call.excinfo.type
        entry = _OUTCOMES.setdefault(item.nodeid, {"outcome": "passed", "duration": 0.0})
        entry.setdefault(
            "failure",
            "assertion" if issubclass(kind, AssertionError) else kind.__name__,
        )
        entry.setdefault("failed_in", call.when)


def pytest_runtest_logreport(report: pytest.TestReport) -> None:
    entry = _OUTCOMES.setdefault(report.nodeid, {"outcome": "passed", "duration": 0.0})
    entry["duration"] += report.duration
    if report.failed:
        entry["outcome"] = "failed"
        entry.setdefault("failure", "error")
        entry.setdefault("failed_in", report.when)
    elif report.skipped and entry["outcome"] == "passed":
        entry["outcome"] = "skipped"
    if report.when == "teardown":
        _emit({"kind": "result", "test": report.nodeid, **entry})
