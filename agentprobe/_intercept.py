"""Framework-level interception (experimental).

``Probe.intercept()`` patches LangChain's base classes for the duration of a ``with``
block, so every chat model and tool in the process goes through the probe, wherever
the app created, imported, cached or compiled it. Nothing is passed into the app.

- Chat models: ``BaseChatModel._generate_with_cache`` / ``_agenerate_with_cache`` (the
  path every ``invoke``/``ainvoke``/``batch``/``generate`` call takes) and
  ``stream``/``astream`` are served from a scripted model or a policy instead of the
  provider. A real provider is never called.
- Tools: every LangChain tool instance alive when the block starts (found through the
  garbage collector) or created during it is instrumented in place: ``_run``,
  ``_arun``, ``func`` and ``coroutine``, so calling a tool's function directly is
  covered too. Code that kept its own reference to a tool's function before the block
  isn't covered.

- The OpenAI Python SDK (``openai>=1``): ``chat.completions.create`` and ``parse`` on
  every client (sync and async, Azure and OpenAI-compatible base URLs included) are
  answered the same way, as ``ChatCompletion`` objects (chunks when ``stream=True``).
  Tools an SDK app runs itself are plain functions and aren't intercepted.

Lifetime: calls are attributed by the block's scope, a context variable. Work started
from the block carries it: the code in the block, runs started with ``p.run``/``p.arun``,
threads they start (the scope is passed on at ``Thread.start``), thread-pool jobs (at
``ThreadPoolExecutor.submit``, so pools that existed before the block count too) and
asyncio tasks (which copy their context). When the block ends, any of that work may
still be going: a run past its deadline, or a thread, job or task the agent left
running. Its model and tool calls are refused (``InterceptClosedError``) instead of
reaching a real provider or tool, and the patches stay installed, passing all other
calls straight to the original code, until all of it has finished. Then everything is
restored. Each wrapper keeps its own reference to the original it delegates to, so a
call that is in progress while the patches are removed still completes normally.

Intercepted: LangChain chat models and tools, the OpenAI SDK's chat completions, and
LiteLLM's completion()/acompletion(). Limits: the Anthropic SDK, the OpenAI Responses API,
raw HTTP to a provider, embeddings and non-chat LLMs are not intercepted;
one block at a time per process; a streamed response arrives as one chunk. Not
attributed: work handed to a thread that existed before the block through the app's
own queue, callbacks scheduled with ``loop.call_soon``/``call_later``, and other
processes. A long-lived worker thread started during a block keeps that block's scope,
so its later calls are refused even when they serve a later block.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
import contextvars
import functools
import gc
import importlib
import importlib.abc
import importlib.metadata
import importlib.util
import inspect
import json
import re
import sys
import threading
import time
import uuid
import weakref
from collections.abc import AsyncIterator, Callable, Iterator
from typing import TYPE_CHECKING, Any, cast

from agentprobe._messages import (
    Message,
    from_openai,
    from_served,
    normalize,
    to_langchain,
    tool_names,
)
from agentprobe._text import exc_text
from agentprobe.errors import AgentProbeError, ProbeError

if TYPE_CHECKING:  # pragma: no cover
    from agentprobe.probe import Probe

_LOCK = threading.RLock()


class EndpointNotInterceptedError(ProbeError):
    """A model request to an API AgentProbe doesn't intercept, made inside an intercept
    block that scripts the model. It is refused, never sent: letting it through would
    reach the real provider with the app's credentials, and the app would act on a real
    reply in the middle of a test."""


#: The model APIs the intercept serves, for messages.
SERVED = (
    "LangChain chat models, the OpenAI SDK (client.chat.completions and client.responses), "
    "the Anthropic SDK (client.messages) and LiteLLM's completion()/acompletion()"
)

#: Model APIs an intercept block refuses rather than lets through: (package, module,
#: classes, methods, what to call it). Those it serves are in :data:`SERVED`; these are the
#: other common ways an app asks a model for a reply.
_NOT_INTERCEPTED = (
    (
        "openai",
        "openai.resources.completions",
        ("Completions", "AsyncCompletions"),
        ("create",),
        ("the OpenAI completions API", "client.completions"),
    ),
)


def _not_intercepted_hooks() -> list[tuple[type, str, str]]:
    """(class, method, label) for each model API in ``_NOT_INTERCEPTED`` that is
    installed. A package that isn't installed has nothing to refuse."""
    hooks = []
    for package, module_name, classes, methods, label in _NOT_INTERCEPTED:
        if importlib.util.find_spec(package) is None:
            continue
        try:
            module = importlib.import_module(module_name)
        except ImportError:  # an SDK version without this API
            continue
        for cls_name in classes:
            cls = getattr(module, cls_name, None)
            if not isinstance(cls, type):
                continue
            for method in methods:
                if callable(getattr(cls, method, None)):
                    api, prefix = label
                    hooks.append((cls, method, f"{api} ({prefix}.{method}())"))
    return hooks


#: The model-reply endpoints, matched against the whole path (after a leading version such
#: as /v1): the backstop refuses only these. Other SDK calls (moderation, embeddings,
#: token counting, adding a message to an Assistants thread) pass through as before.
_REPLY_PATHS = re.compile(
    r"^/(chat/completions|responses(/compact)?|completions|messages|complete"
    r"|threads(/[^/]+)?/runs|threads/[^/]+/runs/[^/]+/submit_tool_outputs)$"
)
_VERSION = re.compile(r"^/v\d+[a-z0-9]*(?=/)")

#: Transport methods the backstop wraps: (package, module, classes, SDK name).
_TRANSPORTS = (
    ("openai", "openai._base_client", ("SyncAPIClient", "AsyncAPIClient"), "OpenAI"),
    ("anthropic", "anthropic._base_client", ("SyncAPIClient", "AsyncAPIClient"), "Anthropic"),
)


def _transport_hooks() -> list[tuple[type, str]]:
    """(class, label) for each installed SDK's transport class. Raises ProbeError if an SDK
    is installed but its transport changed: its requests would reach the network."""
    hooks = []
    for package, module_name, classes, sdk in _TRANSPORTS:
        if importlib.util.find_spec(package) is None:
            continue
        version = _version(package)
        if package == "openai" and version.split(".")[0] == "0":
            continue  # the legacy client has no such transport, and isn't intercepted
        try:
            module = importlib.import_module(module_name)
        except ImportError:
            module = None
        for cls_name in classes:
            cls = getattr(module, cls_name, None)
            if not (isinstance(cls, type) and callable(getattr(cls, "request", None))):
                raise ProbeError(
                    f"intercept() can't run with {package} {version}: {module_name}."
                    f"{cls_name}.request moved, so {sdk} SDK requests couldn't be intercepted. "
                    f"Nothing was patched and no request was sent. Use an {package} version "
                    "AgentProbe is tested against, or upgrade agentprobe-toolkit."
                )
            hooks.append((cls, sdk))
    return hooks


def _post_path(args: tuple[Any, ...], kwargs: dict[str, Any]) -> tuple[Any, str]:
    """A transport call's options, and the path it posts to ("" when it isn't a POST)."""
    options = kwargs.get("options", args[1] if len(args) > 1 else None)
    url = str(getattr(options, "url", "") or "")
    method = str(getattr(options, "method", "post") or "post").upper()
    return options, url.split("?", 1)[0].rstrip("/") if method == "POST" else ""


def _reply_endpoint(args: tuple[Any, ...], kwargs: dict[str, Any]) -> str | None:
    """The endpoint ("POST /chat/completions") when the transport call asks for a model
    reply, else None. Only a POST to a whole reply path counts (creating an Assistants run
    or submitting its tool outputs included), so /messages/count_tokens, adding a message
    to a thread (/threads/{id}/messages) and a GET listing are not reply requests."""
    _, path = _post_path(args, kwargs)
    return f"POST {path}" if _REPLY_PATHS.match(_VERSION.sub("", path)) else None


def _transport(original: Any, sdk: str) -> Any:
    """``original`` (an SDK's transport), with the endpoints in ``_sdk_http`` answered by
    the intercept's route. Any other model-reply request is refused: an endpoint the
    intercept doesn't serve, or a client method captured before the intercept started."""
    from agentprobe import _sdk_http

    package = sdk.lower()

    def target(args: tuple[Any, ...], kwargs: dict[str, Any]) -> tuple[Any, Any, dict[str, Any]]:
        """(route, endpoint, request body), or Nones to send the request on."""
        options, full = _post_path(args, kwargs)
        path = _VERSION.sub("", full)
        served = _sdk_http.endpoint(package, path)
        if served is None and _reply_endpoint(args, kwargs) is None:
            return None, None, {}
        what = f"the {sdk} API (POST {full})"
        action, scope = _decide()
        if action == "refuse":
            raise _closed(f"a request to {what}")
        if action != "route" or scope is None or scope.route is None:
            return None, None, {}
        body = _sdk_http.request_body(options) if served is not None else {}
        unserved = _sdk_http.unserved(package, body, scope.route.history)
        if served is not None and unserved is None:
            return scope.route, served, body
        if what not in scope.refused:
            scope.refused.append(what)
        if unserved is not None:
            raise EndpointNotInterceptedError(
                f"refused a request to {what}: it has {unserved}. The intercept can't answer it, "
                "so it was not sent to the real provider"
            )
        raise EndpointNotInterceptedError(
            f"refused a request to {what}: the intercept didn't serve it (a client "
            "method captured before the intercept started, or an endpoint it doesn't "
            "intercept), so it was not sent to the real provider"
        )

    def client(body: dict[str, Any], content: bytes, is_async: bool) -> Any:
        return _sdk_http.offline_client(package, is_async, content, bool(body.get("stream")))

    if inspect.iscoroutinefunction(original):

        async def request_async(self: Any, *args: Any, **kwargs: Any) -> Any:
            route, served, body = target(args, kwargs)
            if route is None:
                return await original(self, *args, **kwargs)
            messages, request = served.read(body, route.history)
            message, returned = await route.aparts(served.owner, messages, request)
            content = served.write(message, body, route.history)
            result = await original(client(body, content, True), *args, **kwargs)
            returned()
            return _bounded(result)

        return request_async

    def request_sync(self: Any, *args: Any, **kwargs: Any) -> Any:
        route, served, body = target(args, kwargs)
        if route is None:
            return original(self, *args, **kwargs)
        messages, request = served.read(body, route.history)
        message, returned = route.parts(served.owner, messages, request)
        content = served.write(message, body, route.history)
        result = original(client(body, content, False), *args, **kwargs)
        returned()
        return _bounded(result)

    return request_sync


def _bounded(result: Any) -> Any:
    """An SDK stream that stops an app reading it in a loop after it ended (see
    :class:`_Stream`); anything else as it is."""
    cls = type(result)
    if cls.__name__.endswith("APIResponse"):  # with_raw_response: the stream is in parse()
        parse = result.parse
        if inspect.iscoroutinefunction(parse):

            async def parse_async(*args: Any, **kwargs: Any) -> Any:
                return _bounded(await parse(*args, **kwargs))

            result.parse = parse_async
        else:
            result.parse = lambda *args, **kwargs: _bounded(parse(*args, **kwargs))
        return result
    if cls.__name__ not in ("Stream", "AsyncStream") or hasattr(cls, "_agentprobe_bounded"):
        return result
    scope, starts = current_scope(), [0]

    def start() -> None:
        starts[0] += 1
        if starts[0] > _EMPTY_READS:
            raise _endless(scope)

    class Bounded(cls):  # type: ignore[misc,valid-type]
        _agentprobe_bounded = True

        if hasattr(cls, "__aiter__"):

            async def __anext__(self) -> Any:
                try:
                    return await super().__anext__()
                except StopAsyncIteration:
                    start()
                    raise

            def __aiter__(self) -> Any:
                start()
                return super().__aiter__()

        else:

            def __next__(self) -> Any:
                try:
                    return super().__next__()
                except StopIteration:
                    start()
                    raise

            def __iter__(self) -> Any:
                start()
                return super().__iter__()

    Bounded.__name__ = cls.__name__
    Bounded.__qualname__ = cls.__qualname__
    result.__class__ = Bounded
    return result


def _is_validation_error(exc: Exception) -> bool:
    """Pydantic's, v1's too. Checked by name: importing ``pydantic.v1`` warns on new Pythons."""
    return any(
        c.__name__ == "ValidationError" and c.__module__.split(".")[0].startswith("pydantic")
        for c in type(exc).__mro__
    )


def _refusal(exc: Exception) -> str:
    """Why a tool refused its arguments: the field and the message of each validation error,
    without the values, which the error's own text repeats."""
    try:
        errors = exc.errors()  # type: ignore[attr-defined]
        return "; ".join(f"{'.'.join(map(str, e['loc'])) or 'input'}: {e['msg']}" for e in errors)
    except Exception:  # noqa: BLE001 - not a validation error
        return exc_text(exc)


class _ReadOnce:
    """Stop an app that keeps polling an exhausted SDK stream or HTTP body reader."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self._scope = current_scope()
        self._empty_reads = 0

    def __getattr__(self, name: str) -> Any:  # a generator's close() and aclose()
        return getattr(self._inner, name)

    def _end(self) -> None:
        self._empty_reads += 1
        if self._empty_reads > _EMPTY_READS:
            raise _endless(self._scope)

    def __iter__(self) -> _ReadOnce:
        return self

    def __next__(self) -> Any:
        try:
            return next(self._inner)
        except StopIteration:
            self._end()
            raise

    def __aiter__(self) -> _ReadOnce:
        return self

    async def __anext__(self) -> Any:
        try:
            return await self._inner.__anext__()
        except StopAsyncIteration:
            self._end()
            raise


#: The SDKs' stream helpers, and the methods that make the iterators they read through.
_STREAM_HELPERS = (
    ("anthropic.lib.streaming", ("MessageStream", "AsyncMessageStream")),
    ("anthropic.lib.streaming", ("BetaMessageStream", "BetaAsyncMessageStream")),
    ("openai.lib.streaming.responses._responses", ("ResponseStream", "AsyncResponseStream")),
)


def _stream_helper_hooks() -> dict[tuple[type, str], Any]:
    """Stop an app that reads a finished stream helper in a loop. An SDK without one of
    these has no guard for it: the sweep's own timeout still ends the scenario."""

    def guarded(original: Any) -> Any:
        @functools.wraps(original)
        def make(self: Any) -> Any:
            inner = original(self)
            raw = type(getattr(self, "_raw_stream", None))
            return _ReadOnce(inner) if hasattr(raw, "_agentprobe_bounded") else inner

        return make

    hooks = {}
    for module_name, classes in _STREAM_HELPERS:
        if importlib.util.find_spec(module_name.split(".")[0]) is None:
            continue
        try:
            module = importlib.import_module(module_name)
        except ImportError:
            continue
        for cls in (getattr(module, name, None) for name in classes):
            for attr in ("__stream__", "__stream_text__"):
                if cls is not None and attr in vars(cls):
                    hooks[(cls, attr)] = guarded(vars(cls)[attr])
    return hooks


def _refusing(original: Any, what: str) -> Any:
    """``original``, refused inside a block that scripts the model."""

    def check() -> None:
        action, scope = _decide()
        if action == "refuse":
            raise _closed(f"a request to {what}")
        if action == "route" and scope is not None and scope.route is not None:
            if what not in scope.refused:
                scope.refused.append(what)
            raise EndpointNotInterceptedError(
                f"refused a request to {what}: AgentProbe doesn't intercept this API, so "
                f"the request was not sent to the real provider. It intercepts {SERVED}."
            )

    if inspect.iscoroutinefunction(original):

        async def refuse_async(self: Any, *args: Any, **kwargs: Any) -> Any:
            check()
            return await original(self, *args, **kwargs)

        return refuse_async

    def refuse(self: Any, *args: Any, **kwargs: Any) -> Any:
        check()
        return original(self, *args, **kwargs)

    return refuse


class EndlessStreamError(AgentProbeError):
    """The app keeps reading a model stream that has finished: a loop with no end. The app
    gets it as an error of its own request, like the sweep's model-call cap, so a run
    records it instead of stopping the test."""


class KeptStandInError(AgentProbeError):
    """The app called a sweep's stand-in that it kept from an earlier run. The app gets it
    as the tool's error, so a run records it instead of stopping the sweep."""


class RealToolError(AgentProbeError):
    """The app called a tool's real function, past the sweep's stub. The app gets it as the
    tool's error, before the function's first line runs."""


#: How an app can reach a tool past this run's stub, as a report says it.
KEPT = "through a stand-in it kept from an earlier run"
OWN_NAME = "directly, not through tools_from"


class InterceptClosedError(ProbeError):
    """A model or tool call came from work that outlived its intercept block (a run past
    its deadline, or a thread, thread-pool job or task the agent left running): it is
    refused rather than sent to the real provider or tool."""


_TASK_CONTEXT = hasattr(asyncio.Task, "get_context")  # Python 3.12+
_POOL = threading.local()  # .submitting > 0 while ThreadPoolExecutor.submit starts workers


def _in_pool_submit() -> bool:
    """A ThreadPoolExecutor is starting a worker thread (from inside submit)."""
    return int(getattr(_POOL, "submitting", 0)) > 0


def _running_loop() -> asyncio.AbstractEventLoop | None:
    try:
        return asyncio.get_running_loop()
    except RuntimeError:
        return None


def _settle(_: Any = None) -> None:
    """A piece of tracked work finished: restore everything if nothing else remains."""
    _prune()


class _Scope:
    """One ``with p.intercept(...)`` block, and the work started from it."""

    def __init__(self, probe: Any, route: _Route | None, tools: str, stub_result: Any) -> None:
        self.probe = probe
        self.route = route
        self.tools = tools
        self.stub_result = stub_result
        self.active = True
        #: Model APIs the block refused because it doesn't intercept them (labels, in
        #: order, once each).
        self.refused: list[str] = []
        #: LangChain tools that refused a call's arguments, so no tool code ran: name to why.
        self.rejected: dict[str, str] = {}
        #: Tools the app called past this block's stub, and how (KEPT, OWN_NAME): refused.
        self.kept: dict[str, str] = {}
        #: The app kept reading a finished OpenAI SDK stream in a loop (see _Stream).
        self.looped_stream = False
        #: Done-checks for runs that outlived the block (the probe's timed-out runs).
        self.stragglers: list[Callable[[], bool]] = []
        #: Done-checks for threads and thread-pool jobs started from the block's context.
        self.children: list[Callable[[], bool]] = []
        #: The event loop the block runs in, if any: its tasks carry the scope too.
        self.loop = _running_loop()
        # Python 3.11 can't read a task's context: count tasks started since the block began.
        self._tasks_before: weakref.WeakSet[Any] = weakref.WeakSet(
            asyncio.all_tasks(self.loop) if self.loop is not None and not _TASK_CONTEXT else ()
        )
        self._watched: weakref.WeakSet[Any] = weakref.WeakSet()

    def add_child(self, done: Callable[[], bool]) -> None:
        with _LOCK:
            self.children = [d for d in self.children if not d()]
            self.children.append(done)
            if not self.active and self not in _STATE.lingering:
                _STATE.lingering.append(self)  # a closed block's work keeps the patches

    def settled(self) -> bool:
        """Nothing started from this block can still make a call."""
        if not all(done() for done in self.stragglers):
            return False
        self.children = [d for d in self.children if not d()]
        return not self.children and not self._pending_tasks()

    def _pending_tasks(self) -> bool:
        loop = self.loop
        if loop is None or loop.is_closed():
            return False  # a closed loop's tasks can never run again
        try:
            tasks = asyncio.all_tasks(loop)
        except Exception:  # noqa: BLE001 - can't tell, so assume work remains
            return True
        mine = [t for t in tasks if not t.done() and self._owns(t)]
        if mine and _running_loop() is loop:  # callbacks only from the loop's own thread
            for task in mine:
                if task not in self._watched:
                    self._watched.add(task)
                    task.add_done_callback(_settle)
        return bool(mine)

    def _owns(self, task: Any) -> bool:
        if _TASK_CONTEXT:
            return task.get_context().get(_SCOPE) is self
        return task not in self._tasks_before


_SCOPE: contextvars.ContextVar[_Scope | None] = contextvars.ContextVar(
    "agentprobe_intercept_scope", default=None
)


#: The structured-output marker of the chat-model request being made in this context
#: (see the wrapper on langchain-core's _format_ls_structured_output in _install).
_STRUCTURED_FORMAT: contextvars.ContextVar[dict[str, Any] | None] = contextvars.ContextVar(
    "agentprobe_structured_format", default=None
)


class _State:
    active: _Scope | None = None
    lingering: list[_Scope] = []
    originals: dict[tuple[type, str], Any] = {}
    #: Name -> the tool instances instrumented under it (to check a binding against).
    covered_tools: dict[str, list[Any]] = {}
    #: Schemas converted from LangChain tool instances while installed, by id (kept, so
    #: an id isn't reused): a request's tool built from one of these is a stubbed tool.
    traced: dict[int, Any] = {}
    traced_tools: dict[int, Any] = {}  # the same ids -> the tool each schema came from
    #: Module-level functions replaced while installed: (module, name, original).
    module_originals: list[tuple[Any, str, Any]] = []
    undo_tools: list[Any] = []
    covered: set[str] = set()  # names of the tool instances instrumented so far
    #: Run once everything is restored: work from every block has finished.
    cleanups: list[Callable[[], None]] = []


_STATE = _State()


def _as_is(message: Any) -> Any:
    return message


class _Route:
    """Where an intercepted chat-model request is served from."""

    def __init__(self, model: Any) -> None:
        from agentprobe.scripted_model import ScriptedModel

        self._chat: Any = None
        self._script: ScriptedModel | None = None
        self._respond: Callable[..., Any] | None = None
        #: Responses API conversations the provider would keep: response ID -> messages.
        self.history: dict[str, list[Any]] = {}
        if isinstance(model, ScriptedModel):
            if _langchain() is not None:
                self._chat = model.langchain()
            else:  # no LangChain installed: the script serves through its own core
                self._script = model
        elif callable(getattr(model, "respond", None)):
            self._respond = model.respond
        else:
            raise ProbeError(
                "intercept(model=...) takes a scripted model from p.model(...), or None "
                f"to leave chat models alone; got {type(model).__name__}"
            )

    def result(
        self,
        owner: Any,
        messages: list[Any],
        kwargs: dict[str, Any],
        build: Callable[[Any], Any] = _as_is,
    ) -> Any:
        """The reply message (a LangChain ``AIMessage`` or a :class:`Message`), passed
        through *build* when given: a front end that turns it into its own response object
        builds it here, so a scripted reply counts as returned only once it's built."""
        built, returned = self.parts(owner, messages, kwargs, build)
        returned()
        return built

    def parts(
        self,
        owner: Any,
        messages: list[Any],
        kwargs: dict[str, Any],
        build: Callable[[Any], Any] = _as_is,
    ) -> tuple[Any, Callable[[], None]]:
        """:meth:`result` without recording the reply as returned: the caller runs the
        function it gets back just before handing the reply to the app (after any streaming
        callbacks and the response it builds around the reply)."""
        return self._parts(owner, messages, kwargs, build)

    def _parts(
        self,
        owner: Any,
        messages: list[Any],
        kwargs: dict[str, Any],
        build: Callable[[Any], Any],
        abandoned: threading.Event | None = None,
    ) -> tuple[Any, Callable[[], None]]:
        """The built reply, and the function that records it as returned: the caller runs
        it just before handing the reply to the app."""
        if self._chat is not None:
            return cast(
                tuple[Any, Callable[[], None]],
                self._chat._serve_parts(list(messages), kwargs, abandoned, build),
            )
        if self._script is not None:
            return _serve_script(self._script, list(messages), kwargs, abandoned, build)
        assert self._respond is not None
        return build(self._respond(owner, list(messages), kwargs)), _no_op

    @property
    def script(self) -> Any:
        """The scripted model serving requests, or None for the sweep's policy."""
        return self._chat.script if self._chat is not None else self._script

    def computes(self) -> bool:
        """The scripted step the next request gets has computed arguments."""
        return self.script is not None and bool(self.script._next_step_computes())

    async def aresult(
        self,
        owner: Any,
        messages: list[Any],
        kwargs: dict[str, Any],
        build: Callable[[Any], Any] = _as_is,
    ) -> Any:
        """:meth:`result` for an async caller. A scripted step whose arguments are computed
        runs the user's function, which may block: it runs off the event loop, so the run's
        deadline can still fire, and a reply the caller stopped waiting for is recorded as
        late, not served (as the scripted LangChain model does on its own). Its reply counts
        as returned once the event loop has it back, not when the worker thread is done."""
        built, returned = await self.aparts(owner, messages, kwargs, build)
        returned()
        return built

    async def aparts(
        self,
        owner: Any,
        messages: list[Any],
        kwargs: dict[str, Any],
        build: Callable[[Any], Any] = _as_is,
    ) -> tuple[Any, Callable[[], None]]:
        """:meth:`aresult` without recording the reply as returned (see :meth:`parts`)."""
        script = self._chat.script if self._chat is not None else self._script
        if script is None or not script._next_step_computes():
            return self.parts(owner, messages, kwargs, build)
        abandoned = threading.Event()
        try:
            parts: tuple[Any, Callable[[], None]] = await asyncio.to_thread(
                self._parts, owner, list(messages), kwargs, build, abandoned
            )
        except asyncio.CancelledError:
            abandoned.set()
            raise
        return parts


def _serve_script(
    script: Any,
    messages: list[Any],
    kwargs: dict[str, Any],
    abandoned: threading.Event | None = None,
    build: Callable[[Any], Any] = _as_is,
) -> tuple[Any, Callable[[], None]]:
    """A scripted model's reply without LangChain (the same core its LangChain model and
    its server use), built by *build*, and the function that records it as returned. A
    reply whose build fails was never returned."""
    normalized = [normalize(m) for m in messages]
    tools = tool_names(kwargs.get("tools"))
    if not normalized:
        raise script._reject_unsupported([], tools, "langchain", "the request has no messages")
    record, served = script._begin(normalized, tools, "langchain", abandoned=abandoned)
    try:
        if served.exception is not None:
            raise served.exception
        return build(from_served(served)), functools.partial(script._handed_back, record)
    finally:
        script._end()


def _chat_result(message: Any) -> Any:
    """A reply message as the ChatResult LangChain's chat-model hooks return."""
    from langchain_core.outputs import ChatGeneration, ChatResult

    return ChatResult(generations=[ChatGeneration(message=to_langchain(message))])


@functools.cache
def _langchain() -> Any:
    """``langchain_core``, or None when it isn't installed: then there are no LangChain
    models or tools to intercept, and only the SDK hooks are installed. Looked up once per
    process: without LangChain, retrying the import on every request costs a failed
    import each time."""
    try:
        return importlib.import_module("langchain_core")
    except ImportError:
        return None


def _chunk(message: Any) -> Any:
    from langchain_core.messages import AIMessageChunk
    from langchain_core.messages.tool import tool_call_chunk

    chunks = [
        tool_call_chunk(name=c["name"], args=json.dumps(c["args"]), id=c["id"], index=i)
        for i, c in enumerate(getattr(message, "tool_calls", None) or [])
    ]
    # Arguments that aren't complete JSON go out as they are, as a provider streams them.
    # LangChain then parses what it can: a value cut in half becomes the call's argument.
    chunks += [
        tool_call_chunk(name=c.get("name"), args=c.get("args"), id=c.get("id"), index=i)
        for i, c in enumerate(getattr(message, "invalid_tool_calls", None) or [], len(chunks))
    ]
    # The stream's last (here, only) chunk carries the finish reason, as from a real
    # provider: an app that refuses a stream without one would fail every turn.
    metadata = dict(getattr(message, "response_metadata", None) or {})
    metadata.setdefault("finish_reason", "tool_calls" if chunks else "stop")
    return AIMessageChunk(
        content=message.content, tool_call_chunks=chunks, response_metadata=metadata
    )


def _streams(model: Any, run_manager: Any, *, async_api: bool, kwargs: dict[str, Any]) -> bool:
    """The caller is listening for tokens (LangGraph's "messages" stream mode, a streaming
    callback): a real model would stream this response."""
    if run_manager is None:
        return False
    try:
        return bool(model._should_stream(async_api=async_api, run_manager=run_manager, **kwargs))
    except Exception:  # noqa: BLE001 - an odd model: answer without streaming
        return False


def _streamed_result(message: Any, chunk: Any) -> Any:
    """The ChatResult of a streamed reply. LangChain builds it from the chunks, so a tool
    call with incomplete arguments becomes a call with the part it could parse, where a
    reply that wasn't streamed lists it in ``invalid_tool_calls``."""
    if not getattr(message, "invalid_tool_calls", None):
        return _chat_result(message)
    from langchain_core.messages import message_chunk_to_message

    return _chat_result(message_chunk_to_message(chunk.message))


def _streamed_reply(model: Any, message: Any, *, async_api: bool, kwargs: dict[str, Any]) -> Any:
    """What ``stream()`` yields: one chunk, or, for a model set not to stream
    (``streaming=False``), the whole message, which LangChain gets from ``invoke()``. Only a
    tool call with incomplete arguments reads differently in the two."""
    if getattr(message, "invalid_tool_calls", None):
        try:
            streams = model._should_stream(async_api=async_api, **{**kwargs, "stream": True})
        except Exception:  # noqa: BLE001 - an odd model: stream, as the app asked
            streams = True
        if not streams:
            return to_langchain(message)
    return _chunk(message)


def _same_id(result: Any, chunk: Any, run_manager: Any) -> None:
    """Give the streamed chunk and the final message one ID, LangChain's for this run, as a
    real provider's stream has: a consumer that drops a message it already streamed (such
    as LangGraph's "messages" stream mode) then shows the reply once, not twice."""
    message = result.generations[0].message
    run_id = getattr(run_manager, "run_id", None)
    # LangChain's own form for a run's message ID (``LC_ID_PREFIX``, "lc_run-").
    message_id = message.id or (f"lc_run--{run_id}" if run_id is not None else None)
    if message_id is not None:
        message.id = message_id
        chunk.message.id = message_id


def _token(message: Any) -> tuple[str, Any]:
    """The scripted response as one streamed token: its text and chunk."""
    from langchain_core.outputs import ChatGenerationChunk

    chunk = _chunk(message)
    text = chunk.content if isinstance(chunk.content, str) else ""
    return text, ChatGenerationChunk(message=chunk)


def _version(package: str) -> str:
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:  # pragma: no cover - vendored copies
        return "unknown"


def _missing_hooks(package: str, hooks: list[tuple[Any, tuple[str, ...]]]) -> ProbeError | None:
    """An error naming what's gone, if any hook AgentProbe patches is missing: patching
    half of them would let some requests or tool calls through unintercepted."""
    missing = [
        f"{cls.__name__}.{attr}"
        for cls, attrs in hooks
        for attr in attrs
        if not callable(getattr(cls, attr, None))
    ]
    if not missing:
        return None
    return ProbeError(
        f"intercept() can't run with {package} {_version(package)}: "
        f"{', '.join(missing)} {'is' if len(missing) == 1 else 'are'} missing or not "
        "callable. AgentProbe "
        f"hooks these {package} internals, and this release changed them, so nothing was "
        f"patched and no request was sent. Use a {package} version AgentProbe is tested "
        "against (see the compatibility reference), or upgrade agentprobe-toolkit."
    )


def _openai_classes() -> tuple[Any, Any] | None:
    """``Completions`` and ``AsyncCompletions`` from openai>=1, or None when openai>=1 isn't
    installed. Raises ProbeError if it is installed but those classes changed: its requests
    would otherwise reach the network unintercepted."""
    try:
        import openai
    except ImportError:
        return None
    version = _version("openai")
    if version == "unknown":
        version = str(getattr(openai, "__version__", ""))
    major = version.split(".")[0]
    if not major.isdigit():
        raise ProbeError(
            f"intercept() can't tell which openai SDK is installed (version {version!r}), so "
            "it can't tell whether its requests would be intercepted. Nothing was patched and "
            "no request was sent. Install openai from PyPI, or uninstall it if the agent "
            "doesn't use it."
        )
    if int(major) < 1:
        return None  # the legacy 0.x client: not intercepted (the AutoGen extra uses it)
    try:
        module = importlib.import_module("openai.resources.chat.completions")
        classes = (module.Completions, module.AsyncCompletions)
    except (ImportError, AttributeError):
        raise ProbeError(
            f"intercept() can't run with openai {_version('openai')}: "
            "openai.resources.chat.completions.Completions moved, so OpenAI SDK requests "
            "couldn't be intercepted. Nothing was patched and no request was sent. Use an "
            "openai version AgentProbe is tested against, or upgrade agentprobe-toolkit."
        ) from None
    error = _missing_hooks("openai", [(cls, ("create",)) for cls in classes])
    if error is not None:
        raise error
    return classes


def _given(value: Any) -> bool:
    return value is not None and type(value).__name__ not in ("NotGiven", "Omit")


def _text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            str(part.get("text", "")) if isinstance(part, dict) else str(getattr(part, "text", ""))
            for part in content
        )
    return str(content)


def _finish_reason(message: Any, calls: bool) -> str:
    """ "length" for a reply cut off at the token limit; else what its content says."""
    metadata = getattr(message, "response_metadata", None) or {}
    if metadata.get("finish_reason") == "length":
        return "length"
    return "tool_calls" if calls else "stop"


def _payload(message: Any, model: Any) -> dict[str, Any]:
    calls = [
        {
            "id": c.get("id") or f"call_{uuid.uuid4().hex[:16]}",
            "type": "function",
            "function": {"name": c["name"], "arguments": json.dumps(c["args"])},
        }
        for c in getattr(message, "tool_calls", None) or []
    ]
    calls += [
        {
            "id": c.get("id") or f"call_{uuid.uuid4().hex[:16]}",
            "type": "function",
            "function": {"name": c.get("name") or "", "arguments": c.get("args") or ""},
        }
        for c in getattr(message, "invalid_tool_calls", None) or []
    ]
    content = _text(message.content)
    return {
        "id": f"chatcmpl-agentprobe-{uuid.uuid4().hex[:12]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": str(model) if _given(model) else "agentprobe",
        "choices": [
            {
                "index": 0,
                "finish_reason": _finish_reason(message, bool(calls)),
                "logprobs": None,
                "message": {
                    "role": "assistant",
                    "content": content if (content or not calls) else None,
                    "tool_calls": calls or None,
                    "refusal": None,
                },
            }
        ],
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
    }


def _chunks(payload: dict[str, Any]) -> list[dict[str, Any]]:
    choice = payload["choices"][0]
    message = choice["message"]
    head = {k: payload[k] for k in ("id", "created", "model")}
    delta: dict[str, Any] = {"role": "assistant", "content": message["content"]}
    if message["tool_calls"]:
        delta["tool_calls"] = [{"index": i, **tc} for i, tc in enumerate(message["tool_calls"])]
    first = {
        **head,
        "object": "chat.completion.chunk",
        "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
    }
    last = {
        **head,
        "object": "chat.completion.chunk",
        "choices": [{"index": 0, "delta": {}, "finish_reason": choice["finish_reason"]}],
    }
    return [first, last]


class _RawResponse:
    """Enough of the SDK's ``LegacyAPIResponse`` for ``with_raw_response`` callers."""

    status_code = 200
    request_id = None
    retries_taken = 0

    def __init__(self, parsed: Any) -> None:
        import httpx

        self._parsed = parsed
        # What a real response carries, with rate limits nowhere near reached, so an app
        # that reads them (to pace itself) gets numbers, not None.
        self.headers = httpx.Headers(
            {
                "content-type": "application/json",
                "x-request-id": f"req_agentprobe_{uuid.uuid4().hex[:12]}",
                "x-ratelimit-limit-requests": "10000",
                "x-ratelimit-remaining-requests": "9999",
                "x-ratelimit-reset-requests": "6ms",
                "x-ratelimit-limit-tokens": "10000000",
                "x-ratelimit-remaining-tokens": "9999000",
                "x-ratelimit-reset-tokens": "6ms",
            }
        )

    def parse(self, *args: Any, **kwargs: Any) -> Any:
        return self._parsed


def _raw_if_asked(kwargs: dict[str, Any], result: Any) -> Any:
    """``result``, or the SDK's raw response around it for a
    ``client.chat.completions.with_raw_response.create(...)`` call, which the app reads
    with ``.parse()``."""
    headers = kwargs.get("extra_headers") or {}
    if str(headers.get("X-Stainless-Raw-Response", "")).lower() == "true":
        return _RawResponse(result)
    return result


#: Reads of a finished stream after which the app is in a loop that can't end.
_EMPTY_READS = 1000


def _endless(scope: Any) -> EndlessStreamError:
    if scope is not None:
        scope.looped_stream = True
    return EndlessStreamError(
        f"the app read a finished model stream {_EMPTY_READS:,} more times without "
        "sending another request: a loop that never ends. End it when the stream "
        "ends, whatever the finish reason."
    )


@functools.cache
def _bounded_response(cls: type[Any]) -> type[Any]:
    """Guard the raw iterators too: polling a finished async reader can block its own timeout."""

    def bounded(reader: Callable[..., Any]) -> Callable[..., _ReadOnce]:
        @functools.wraps(reader)
        def read(*args: Any, **kwargs: Any) -> _ReadOnce:
            return _ReadOnce(reader(*args, **kwargs))

        return read

    readers = (
        "iter_lines",
        "aiter_lines",
        "iter_bytes",
        "aiter_bytes",
        "iter_text",
        "aiter_text",
        "iter_raw",
        "aiter_raw",
    )
    return type(cls.__name__, (cls,), {name: bounded(getattr(cls, name)) for name in readers})


class _Stream(_ReadOnce):
    """The SDK reads the very same HTTP body as the app, so it owns consumption and cleanup.
    As with raw readers, stop an app that keeps reading past the end (see ``_ReadOnce``)."""

    def __init__(self, client: Any, chunks: list[dict[str, Any]], *, is_async: bool) -> None:
        from agentprobe._sdk_http import chat_stream_response

        sdk = importlib.import_module("openai")
        chunk = importlib.import_module("openai.types.chat").ChatCompletionChunk
        response = chat_stream_response(chunks, is_async=is_async)
        response.__class__ = _bounded_response(response.__class__)
        stream = sdk.AsyncStream if is_async else sdk.Stream
        super().__init__(stream(cast_to=chunk, response=response, client=client))
        self._is_async = is_async

    def __enter__(self) -> _Stream:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    async def __aenter__(self) -> _Stream:
        return self

    async def __aexit__(self, *exc: Any) -> None:
        await self.close()

    def close(self) -> Any:
        if hasattr(self._inner, "close"):
            return self._inner.close()
        # The earliest OpenAI 1.x streams only exposed the response's close methods.
        return self.response.aclose() if self._is_async else self.response.close()


def _openai_request(kwargs: dict[str, Any]) -> tuple[list[Message], dict[str, Any]]:
    """An OpenAI SDK request's messages, and the options the route reads."""
    request = {
        k: kwargs[k]
        for k in ("tools", "tool_choice", "response_format", "parallel_tool_calls")
        if _given(kwargs.get(k))
    }
    return from_openai(kwargs.get("messages")), request


def _openai_builder(
    resource: Any, kwargs: dict[str, Any], *, parse: bool, is_async: bool
) -> Callable[[Any], Any]:
    """Only a stream needs the SDK client and the choice of sync or async reader."""
    stream = kwargs.get("stream")
    if not _given(stream) or not stream:
        return lambda message: _openai_response(message, kwargs, parse=parse)

    def build(message: Any) -> _Stream:
        payload = _payload(message, kwargs.get("model"))
        return _Stream(resource._client, _chunks(payload), is_async=is_async)

    return build


def _openai_response(message: Any, kwargs: dict[str, Any], *, parse: bool) -> Any:
    """The SDK's non-streaming response object for the reply *message*."""
    types = importlib.import_module("openai.types.chat")
    payload = _payload(message, kwargs.get("model"))
    if not parse:
        return types.ChatCompletion.model_validate(payload)
    completion = types.ParsedChatCompletion.model_validate(payload)
    if completion.choices[0].finish_reason == "length":  # as the SDK's own parse() does
        raise importlib.import_module("openai").LengthFinishReasonError(completion=completion)
    schema = kwargs.get("response_format")
    parsed = message.additional_kwargs.get("parsed")
    if parsed is None and payload["choices"][0]["message"]["content"]:
        try:
            parsed = json.loads(payload["choices"][0]["message"]["content"])
        except ValueError:
            parsed = None
    if isinstance(schema, type) and hasattr(schema, "model_validate") and isinstance(parsed, dict):
        parsed = schema.model_validate(parsed)
    completion.choices[0].message.parsed = parsed
    return completion


# ---- LiteLLM ---------------------------------------------------------------------------
#
# Every public LiteLLM call goes through its ``@client`` decorator, which calls
# ``litellm.utils.function_setup`` (looked up when it's called) and then the real function
# with the kwargs it returns. For ``completion``/``acompletion``, the intercept puts its reply
# there as ``mock_response``: LiteLLM's own mock path then returns it, as a ModelResponse or
# a stream, for every provider, and nothing is sent. Functions imported before the block
# (``from litellm import completion``) go through the same decorator, so they're covered.

#: LiteLLM calls that ask a model for a reply the intercept doesn't serve: refused.
_LITELLM_REFUSED = {
    "text_completion": "litellm.text_completion()",
    "atext_completion": "litellm.atext_completion()",
    "responses": "litellm.responses()",
    "aresponses": "litellm.aresponses()",
}


class LiteLLM:
    """Names LiteLLM as the model client in the sweep's notes."""


#: LiteLLM's lists of logging callbacks, global and per request.
_LITELLM_CALLBACK_LISTS = (
    "callbacks",
    "success_callback",
    "_async_success_callback",
    "failure_callback",
    "_async_failure_callback",
    "input_callback",
    "_async_input_callback",
    "service_callback",
)


def _litellm_unlogged_reason(kwargs: dict[str, Any]) -> str | None:
    """Why LiteLLM would log this request despite "no-log", or None when it won't."""
    litellm = sys.modules["litellm"]
    logging_cls = getattr(
        sys.modules.get("litellm.litellm_core_utils.litellm_logging"), "Logging", None
    )
    if logging_cls is None or not hasattr(logging_cls, "should_run_callback"):
        return "this LiteLLM version can't skip logging for one request"
    if getattr(litellm, "global_disable_no_log_param", False):
        return "litellm.global_disable_no_log_param is set"
    for source, names in ((litellm, _LITELLM_CALLBACK_LISTS), (kwargs, _LITELLM_CALLBACK_LISTS)):
        for attr in names:
            found = kwargs.get(attr) if source is kwargs else getattr(source, attr, None)
            for callback in found if isinstance(found, (list, tuple)) else ():
                if getattr(callback, "runs_on_no_log_requests", False):
                    return f"the logging callback {type(callback).__name__} runs on no-log requests"
    return None


def _no_op(*args: Any, **kwargs: Any) -> None:
    return None


def _litellm_setup(original: Any) -> Any:
    def function_setup(
        call_type: Any, rules_obj: Any, start_time: Any, *args: Any, **kwargs: Any
    ) -> Any:
        name = str(getattr(call_type, "value", call_type))
        if (name not in ("completion", "acompletion") and name not in _LITELLM_REFUSED) or (
            kwargs.get("mock_response") is not None  # the app's own mock: nothing is sent
        ):
            return original(call_type, rules_obj, start_time, *args, **kwargs)
        action, scope = _decide()
        if action == "refuse":
            raise _closed("a LiteLLM request")
        if action != "route" or scope is None or scope.route is None:
            return original(call_type, rules_obj, start_time, *args, **kwargs)
        if name not in _LITELLM_REFUSED:
            # A served reply is scripted: LiteLLM's logging callbacks (tracing services,
            # the app's own loggers) must never get it. LiteLLM's "no-log" flag skips them,
            # set before it builds the request's logging object; where LiteLLM wouldn't
            # honor it, the request is refused instead of served.
            unlogged = _litellm_unlogged_reason(kwargs)
            if unlogged:
                what = f"litellm.{name}() ({unlogged})"
                if what not in scope.refused:
                    scope.refused.append(what)
                raise EndpointNotInterceptedError(
                    f"refused {what}: its logging would get the scripted conversation, so "
                    "the request was neither served nor sent."
                )
            kwargs = {**kwargs, "no-log": True}
        logging_obj, call_kwargs = original(call_type, rules_obj, start_time, *args, **kwargs)
        if name in _LITELLM_REFUSED:
            what = _LITELLM_REFUSED[name]
            if what not in scope.refused:
                scope.refused.append(what)
            raise EndpointNotInterceptedError(
                f"refused {what}: the intercept serves LiteLLM's completion() and acompletion() "
                "only, so this request was not sent to the real provider."
            )
        model = args[0] if args else call_kwargs.get("model")
        messages = args[1] if len(args) > 1 else call_kwargs.get("messages")
        if name == "acompletion" and scope.route.computes():
            # Recorded on the script before raising, so the gate fails even when the app
            # catches the error and carries on.
            raise scope.route.script._reject_unsupported(
                [normalize(m) for m in from_openai(messages)],
                tool_names(call_kwargs.get("tools")),
                "langchain",
                "a scripted step with computed arguments can't be served through LiteLLM's "
                "acompletion() yet: the function could block the event loop past the run's "
                "deadline. Use fixed arguments, or litellm.completion().",
            )
        request = {
            k: call_kwargs[k]
            for k in ("tools", "tool_choice", "response_format", "parallel_tool_calls")
            if _given(call_kwargs.get(k))
        }
        response = scope.route.result(
            LiteLLM(),
            from_openai(messages),
            request,
            lambda m: sys.modules["litellm"].ModelResponse(**_payload(m, model)),
        )
        # LiteLLM's cache is checked after this hook: a cached reply would replace the
        # scripted one while the call log says it was served, and the scripted reply would
        # be stored for later real calls. Neither read nor write it for this request.
        cache = call_kwargs.get("cache")
        cache = {**(cache if isinstance(cache, dict) else {}), "no-cache": True, "no-store": True}
        # "no-log" covers LiteLLM's success and failure callbacks, not its pre-call hook
        # (log_pre_api_call, which gets the request): skipped for this request only. It
        # only records details for those logs, which this request doesn't get.
        for hook in ("pre_call", "async_pre_call"):
            if callable(getattr(logging_obj, hook, None)):
                setattr(logging_obj, hook, _no_op)
        return logging_obj, {
            **call_kwargs,
            "mock_response": response,
            "cache": cache,
            "no-log": True,
        }

    function_setup.__agentprobe_original__ = original  # type: ignore[attr-defined]
    return function_setup


def _patch_litellm(utils: Any) -> None:
    """Route ``utils.function_setup`` (``litellm.utils``) through the intercept."""
    original = getattr(utils, "function_setup", None)
    if getattr(original, "__agentprobe_original__", None) is not None:
        return  # already patched
    if not callable(original):
        raise ProbeError(
            f"intercept() can't run with litellm {_version('litellm')}: "
            "litellm.utils.function_setup is missing, so LiteLLM requests couldn't be "
            "intercepted. Use a litellm version AgentProbe is tested against."
        )
    _STATE.module_originals.append((utils, "function_setup", original))
    utils.function_setup = _litellm_setup(original)


class _LiteLLMImport(importlib.abc.MetaPathFinder):
    """Patches ``litellm.utils`` when the app imports LiteLLM during a block. AgentProbe
    never imports LiteLLM itself: importing it can download its model price list."""

    def find_spec(self, name: str, path: Any, target: Any = None) -> Any:
        if name != "litellm.utils":
            return None
        for finder in sys.meta_path:
            if finder is self or not hasattr(finder, "find_spec"):
                continue
            spec = finder.find_spec(name, path, target)
            if spec is not None:
                break
        else:
            return None
        loader = spec.loader
        exec_module = getattr(loader, "exec_module", None)
        if loader is None or exec_module is None:
            return spec

        def exec_and_patch(module: Any) -> None:
            exec_module(module)
            if _STATE.originals:  # still installed
                _patch_litellm(module)

        setattr(loader, "exec_module", exec_and_patch)  # noqa: B010 - an instance override
        return spec


_LITELLM_IMPORT = _LiteLLMImport()


def _check_litellm() -> None:
    """Fail before anything is patched if an imported LiteLLM lacks the hook."""
    utils = sys.modules.get("litellm.utils")
    if utils is not None and not callable(getattr(utils, "function_setup", None)):
        _patch_litellm(utils)  # raises the error naming what's missing


def _install_litellm() -> None:
    utils = sys.modules.get("litellm.utils")
    if utils is not None:
        _patch_litellm(utils)
    elif importlib.util.find_spec("litellm") is not None and _LITELLM_IMPORT not in sys.meta_path:
        sys.meta_path.insert(0, _LITELLM_IMPORT)


def _decide() -> tuple[str, _Scope | None]:
    """How to treat a call right now: ("route", scope), ("refuse", scope) or ("original", None)."""
    scope = _SCOPE.get()
    if scope is not None:
        return ("route", scope) if scope.active else ("refuse", scope)
    active = _STATE.active
    if active is not None:
        return "route", active
    if _STATE.lingering:
        _prune()  # safe mid-call: every wrapper holds its own original
    return "original", None


def _closed(what: str) -> InterceptClosedError:
    return InterceptClosedError(
        f"refused {what}: it came from work that outlived its intercept block (a run past "
        "its deadline, or a thread, thread-pool job or task started from the block). It was "
        "not sent to the real provider or tool."
    )


def _resolve_tool(name: str, tool: Any) -> tuple[str, Any, Any]:
    from agentprobe._mcp import is_mcp_tool, mcp_result

    action, scope = _decide()
    if action == "refuse":
        raise _closed(f"a call to tool {name!r}")
    if action == "original" or scope is None or scope.tools == "off":
        return "original", None, None
    scope.probe._register(name, tool)  # idempotent
    if scope.tools == "stub":
        value = scope.stub_result
        if is_mcp_tool(tool):
            return "route", scope.probe, (lambda: mcp_result(value))
        return "route", scope.probe, (lambda: value)
    return "route", scope.probe, None


def _instrument(tool: Any) -> None:
    from agentprobe._probe.tools import _WRAPPED_MARK

    # The scope of the code creating or calling the tool (so a tool made by work that
    # outlived its block is refused too), else the active block.
    scope = _SCOPE.get() or _STATE.active
    if scope is None or _WRAPPED_MARK in tool.__dict__:
        return  # nothing to route to, or already wrapped (by p.wrap() or earlier)
    undo = scope.probe._instrument_langchain(
        tool, resolve=lambda name, t=tool: _resolve_tool(name, t)
    )
    _STATE.undo_tools.append(undo)
    _STATE.covered.add(tool.name)
    _STATE.covered_tools.setdefault(tool.name, []).append(tool)


def _scan_tools() -> None:
    """Instrument every LangChain tool alive now, so even a direct ``tool.func()`` call
    made later in the block reaches the probe."""
    from langchain_core.tools import BaseTool

    for obj in gc.get_objects():
        # The type's MRO, not isinstance(): pydantic's metaclass answers isinstance() by
        # probing the object's attributes, and some objects (SQLAlchemy's class registry)
        # raise from that.
        try:
            is_tool = BaseTool in type(obj).__mro__
        except Exception:  # noqa: BLE001 - an odd type is simply not a tool
            continue
        if is_tool:
            _instrument(obj)


def _install() -> None:
    if _STATE.originals:
        return
    _check_litellm()
    sdk = _openai_classes()
    transports = _transport_hooks()  # raises before anything is patched
    thread_start_original = threading.Thread.start
    pool_submit = concurrent.futures.ThreadPoolExecutor.submit

    def thread_start(self: Any, *args: Any, **kwargs: Any) -> Any:
        """A thread started from a block's context carries the block's scope, and the
        block's cleanup waits for it. A thread-pool worker doesn't: each job carries the
        scope of whoever submitted it (see submit below)."""
        scope = _SCOPE.get()
        if scope is None or _in_pool_submit():
            return thread_start_original(self, *args, **kwargs)
        finished = threading.Event()
        inner = self.run

        def run_in_scope() -> None:
            token = _SCOPE.set(scope)
            try:
                inner()
            finally:
                _SCOPE.reset(token)
                finished.set()
                _settle()

        self.run = run_in_scope
        scope.add_child(finished.is_set)
        try:
            return thread_start_original(self, *args, **kwargs)
        except BaseException:
            finished.set()  # it never started
            raise

    def submit(self: Any, fn: Any, /, *args: Any, **kwargs: Any) -> Any:
        """A job runs with its submitter's scope (or none), whichever worker runs it."""
        scope = _SCOPE.get()

        def job(*a: Any, **k: Any) -> Any:
            token = _SCOPE.set(scope)
            try:
                return fn(*a, **k)
            finally:
                _SCOPE.reset(token)

        _POOL.submitting = getattr(_POOL, "submitting", 0) + 1
        try:
            future = pool_submit(self, job, *args, **kwargs)
        finally:
            _POOL.submitting -= 1
        if scope is not None:
            scope.add_child(future.done)
            future.add_done_callback(_settle)
        return future

    patched: dict[tuple[type, str], Any] = {
        (threading.Thread, "start"): thread_start,
        (concurrent.futures.ThreadPoolExecutor, "submit"): submit,
    }

    # LangChain's chat models and tools, when langchain-core is installed. Without it
    # there are none to intercept, and the sweep serves the OpenAI SDK alone.
    if _langchain() is not None:
        from langchain_core.language_models.chat_models import BaseChatModel
        from langchain_core.tools import BaseTool

        from agentprobe._scripted_langchain import ScriptedChatModel
        from agentprobe.probe import _TOOL_CALL_ID

        # Check every hook before patching any: a half-installed intercept would let some
        # model requests or tool calls through.
        error = _missing_hooks(
            "langchain-core",
            [
                (
                    BaseChatModel,
                    ("_generate_with_cache", "_agenerate_with_cache", "stream", "astream"),
                ),
                (BaseTool, ("run", "arun")),
            ],
        )
        if error is not None:
            raise error
        chat_models = importlib.import_module("langchain_core.language_models.chat_models")
        format_original = getattr(chat_models, "_format_ls_structured_output", None)

        # What each wrapper delegates to, captured now, in the wrappers' closures: cleanup can
        # run in the middle of a call (the call that finds the last piece of work finished),
        # and that call must still reach the original.
        generate = BaseChatModel._generate_with_cache
        agenerate = BaseChatModel._agenerate_with_cache
        stream_original = BaseChatModel.stream
        astream_original = BaseChatModel.astream
        tool_run = BaseTool.run
        tool_arun = BaseTool.arun
        tool_init_original = BaseTool.__init__

        def model_target(self: Any, kwargs: dict[str, Any]) -> tuple[Any, dict[str, Any]]:
            """(route, kwargs) when the scripted model or policy answers; else (None, ...)."""
            # The marker belongs to this request only, whichever way it's answered (a scripted
            # model, a cached reply, a refusal): taken now, so it can't reach the next one.
            marker = _STRUCTURED_FORMAT.get()
            _STRUCTURED_FORMAT.set(None)
            action, scope = _decide()
            if action == "refuse":
                raise _closed("a chat model request")
            if action == "route" and scope is not None and scope.route is not None:
                if not isinstance(self, ScriptedChatModel):
                    if marker is not None and "ls_structured_output_format" not in kwargs:
                        # LangChain removes the structured-output marker before this hook;
                        # it was kept by the wrapper on _format_ls_structured_output.
                        kwargs = {**kwargs, "ls_structured_output_format": marker}
                    return scope.route, kwargs
            return None, kwargs

        def model_call(self: Any, messages: Any, kwargs: dict[str, Any]) -> tuple[bool, Any]:
            """(True, (reply, returned)) when the scripted model or policy answers, else
            (False, None). The caller runs ``returned`` just before handing the reply back."""
            route, kwargs = model_target(self, kwargs)
            if route is None:
                return False, None
            return True, route.parts(self, messages, kwargs)

        async def amodel_call(self: Any, messages: Any, kwargs: dict[str, Any]) -> tuple[bool, Any]:
            route, kwargs = model_target(self, kwargs)
            if route is None:
                return False, None
            return True, await route.aparts(self, messages, kwargs)

        def _generate_with_cache(
            self: Any, messages: list[Any], stop: Any = None, run_manager: Any = None, **kwargs: Any
        ) -> Any:
            handled, parts = model_call(self, messages, kwargs)
            if handled:
                message, returned = parts
                result = _chat_result(message)
                if _streams(self, run_manager, async_api=False, kwargs=kwargs):
                    text, chunk = _token(message)
                    result = _streamed_result(message, chunk)
                    _same_id(result, chunk, run_manager)
                    # The callback can act on the tool call before the hook returns.
                    returned()
                    run_manager.on_llm_new_token(text, chunk=chunk)
                else:
                    returned()
                return result
            return generate(self, messages, stop=stop, run_manager=run_manager, **kwargs)

        async def _agenerate_with_cache(
            self: Any, messages: list[Any], stop: Any = None, run_manager: Any = None, **kwargs: Any
        ) -> Any:
            handled, parts = await amodel_call(self, messages, kwargs)
            if handled:
                message, returned = parts
                result = _chat_result(message)
                if _streams(self, run_manager, async_api=True, kwargs=kwargs):
                    text, chunk = _token(message)
                    result = _streamed_result(message, chunk)
                    _same_id(result, chunk, run_manager)
                    # The callback can act on the tool call before the hook returns.
                    returned()
                    await run_manager.on_llm_new_token(text, chunk=chunk)
                else:
                    returned()
                return result
            return await agenerate(self, messages, stop=stop, run_manager=run_manager, **kwargs)

        def stream(
            self: Any, input: Any, config: Any = None, *, stop: Any = None, **kwargs: Any
        ) -> Any:
            messages = self._convert_input(input).to_messages()
            handled, parts = model_call(self, messages, kwargs)
            if handled:
                message, returned = parts
                chunk = _streamed_reply(self, message, async_api=False, kwargs=kwargs)
                returned()
                yield chunk
                return
            yield from stream_original(self, input, config, stop=stop, **kwargs)

        async def astream(
            self: Any, input: Any, config: Any = None, *, stop: Any = None, **kwargs: Any
        ) -> AsyncIterator[Any]:
            messages = self._convert_input(input).to_messages()
            handled, parts = await amodel_call(self, messages, kwargs)
            if handled:
                message, returned = parts
                chunk = _streamed_reply(self, message, async_api=True, kwargs=kwargs)
                returned()
                yield chunk
                return
            async for item in astream_original(self, input, config, stop=stop, **kwargs):
                yield item

        def run(self: Any, *args: Any, **kwargs: Any) -> Any:
            _instrument(self)  # a tool the scan missed: instrument before it runs
            # Which of the model's tool calls this run answers, for the call record.
            token = _TOOL_CALL_ID.set(kwargs.get("tool_call_id"))
            try:
                return tool_run(self, *args, **kwargs)
            finally:
                _TOOL_CALL_ID.reset(token)

        async def arun(self: Any, *args: Any, **kwargs: Any) -> Any:
            _instrument(self)
            token = _TOOL_CALL_ID.set(kwargs.get("tool_call_id"))
            try:
                return await tool_arun(self, *args, **kwargs)
            finally:
                _TOOL_CALL_ID.reset(token)

        parse_original = getattr(BaseTool, "_parse_input", None)

        def parse_input(self: Any, *args: Any, **kwargs: Any) -> Any:
            assert parse_original is not None
            try:
                return parse_original(self, *args, **kwargs)
            except Exception as exc:
                scope = _SCOPE.get() or _STATE.active
                # Only a refusal by the schema: anything else is a bug in the app's own code.
                if scope is not None and _is_validation_error(exc):
                    scope.rejected[self.name] = " ".join(_refusal(exc).split())
                raise

        def tool_init(self: Any, *args: Any, **kwargs: Any) -> None:
            tool_init_original(self, *args, **kwargs)
            _instrument(self)  # a tool created during the block

        lc_hooks: dict[tuple[type, str], Any] = {
            (BaseChatModel, "_generate_with_cache"): _generate_with_cache,
            (BaseChatModel, "_agenerate_with_cache"): _agenerate_with_cache,
            (BaseChatModel, "stream"): stream,
            (BaseChatModel, "astream"): astream,
            (BaseTool, "run"): run,
            (BaseTool, "arun"): arun,
            (BaseTool, "__init__"): tool_init,
        }
        if callable(parse_original):  # private, so only when there is one
            lc_hooks[(BaseTool, "_parse_input")] = parse_input
        patched.update(lc_hooks)

        function_calling = importlib.import_module("langchain_core.utils.function_calling")
        tool_format = getattr(function_calling, "_format_tool_to_openai_function", None)
        if callable(tool_format):
            # Every LangChain tool is converted through this to the schema a request binds:
            # remembering what it returned ties a request's tool to the tool instance.
            def format_tool(tool: Any) -> Any:
                result = tool_format(tool)
                if isinstance(result, dict):
                    _STATE.traced[id(result)] = result
                    _STATE.traced_tools[id(result)] = tool
                    params = result.get("parameters")
                    if isinstance(params, dict):
                        _STATE.traced[id(params)] = params
                        _STATE.traced_tools[id(params)] = tool
                return result

            _STATE.module_originals.append(
                (function_calling, "_format_tool_to_openai_function", tool_format)
            )
            function_calling._format_tool_to_openai_function = format_tool  # type: ignore[attr-defined]

        if callable(format_original):
            # with_structured_output marks its requests with ls_structured_output_format, which
            # LangChain removes before the hook above sees the request: keep it for that
            # request. Without this function (another langchain-core), nothing is marked, and
            # the sweep never treats a forced function as an output schema.
            def format_ls(fmt: Any) -> Any:
                _STRUCTURED_FORMAT.set(fmt if isinstance(fmt, dict) else None)
                return format_original(fmt)

            _STATE.module_originals.append(
                (chat_models, "_format_ls_structured_output", format_original)
            )
            chat_models._format_ls_structured_output = format_ls  # type: ignore[attr-defined]

    if sdk is not None:
        sync_cls, async_cls = sdk
        sdk_create, sdk_acreate = sync_cls.create, async_cls.create
        # parse() arrived later in openai 1.x; patched where it exists.
        sdk_parse: Any = getattr(sync_cls, "parse", None)
        sdk_aparse: Any = getattr(async_cls, "parse", None)

        def sdk_target(kwargs: dict[str, Any]) -> Any:
            """The route answering this request, or None to send it on unchanged."""
            action, scope = _decide()
            if action == "refuse":
                raise _closed("an OpenAI SDK request")
            if action == "route" and scope is not None and scope.route is not None:
                headers = kwargs.get("extra_headers") or {}
                if str(headers.get("X-Stainless-Raw-Response", "")).lower() == "stream":
                    # Refused before the scripted reply is used: the app may retry another way.
                    what = "client.chat.completions.with_streaming_response"
                    if what not in scope.refused:
                        scope.refused.append(what)
                    raise EndpointNotInterceptedError(
                        f"refused {what}: the intercept doesn't serve streaming raw responses "
                        "yet, so the request was not sent. Use .create(stream=True) or "
                        ".with_raw_response instead."
                    )
                return scope.route
            return None

        def sdk_call(self: Any, kwargs: dict[str, Any], parse: bool) -> tuple[bool, Any]:
            route = sdk_target(kwargs)
            if route is None:
                return False, None
            messages, request = _openai_request(kwargs)
            build = _openai_builder(self, kwargs, parse=parse, is_async=False)
            return True, route.result(self, messages, request, build)

        async def sdk_acall(self: Any, kwargs: dict[str, Any], parse: bool) -> tuple[bool, Any]:
            route = sdk_target(kwargs)
            if route is None:
                return False, None
            messages, request = _openai_request(kwargs)
            build = _openai_builder(self, kwargs, parse=parse, is_async=True)
            return True, await route.aresult(self, messages, request, build)

        def oa_create(self: Any, *args: Any, **kwargs: Any) -> Any:
            handled, result = sdk_call(self, kwargs, False)
            return _raw_if_asked(kwargs, result) if handled else sdk_create(self, *args, **kwargs)

        async def oa_acreate(self: Any, *args: Any, **kwargs: Any) -> Any:
            handled, result = await sdk_acall(self, kwargs, False)
            if handled:
                return _raw_if_asked(kwargs, result)
            return await sdk_acreate(self, *args, **kwargs)

        def oa_parse(self: Any, *args: Any, **kwargs: Any) -> Any:
            handled, result = sdk_call(self, kwargs, True)
            return _raw_if_asked(kwargs, result) if handled else sdk_parse(self, *args, **kwargs)

        async def oa_aparse(self: Any, *args: Any, **kwargs: Any) -> Any:
            handled, result = await sdk_acall(self, kwargs, True)
            if handled:
                return _raw_if_asked(kwargs, result)
            return await sdk_aparse(self, *args, **kwargs)

        patched.update({(sync_cls, "create"): oa_create, (async_cls, "create"): oa_acreate})
        # Each parse() is patched on its own: one present without the other must not be
        # left unintercepted.
        if callable(sdk_parse):
            patched[(sync_cls, "parse")] = oa_parse
        if callable(sdk_aparse):
            patched[(async_cls, "parse")] = oa_aparse

    # Model APIs the intercept doesn't serve are refused, not let through (see
    # EndpointNotInterceptedError).
    for cls, attr, what in _not_intercepted_hooks():
        if (cls, attr) not in patched:
            patched[(cls, attr)] = _refusing(getattr(cls, attr), what)
    for transport, sdk_name in transports:
        if (transport, "request") not in patched:
            patched[(transport, "request")] = _transport(getattr(transport, "request"), sdk_name)
    patched.update(_stream_helper_hooks())

    _install_litellm()
    for (cls, attr), fn in patched.items():
        # (had it in its own __dict__, the raw entry to put back)
        _STATE.originals[(cls, attr)] = (attr in cls.__dict__, cls.__dict__.get(attr))
    for (cls, attr), fn in patched.items():
        setattr(cls, attr, fn)


def _uninstall() -> None:
    if _LITELLM_IMPORT in sys.meta_path:
        sys.meta_path.remove(_LITELLM_IMPORT)
    for module, attr, original in reversed(_STATE.module_originals):
        setattr(module, attr, original)
    _STATE.module_originals = []
    for (cls, attr), (had, raw) in _STATE.originals.items():
        if had:
            setattr(cls, attr, raw)
        else:
            delattr(cls, attr)
    _STATE.originals = {}
    for undo in reversed(_STATE.undo_tools):
        undo()
    _STATE.undo_tools = []
    _STATE.covered = set()
    _STATE.covered_tools = {}
    _STATE.traced = {}
    _STATE.traced_tools = {}
    cleanups, _STATE.cleanups = _STATE.cleanups, []
    for cleanup in cleanups:
        with contextlib.suppress(Exception):  # one failing cleanup mustn't skip the rest
            cleanup()


def _prune() -> None:
    with _LOCK:
        _STATE.lingering = [s for s in _STATE.lingering if not s.settled()]
        if _STATE.active is None and not _STATE.lingering and _STATE.originals:
            _uninstall()


def after_work_ends(cleanup: Callable[[], None]) -> None:
    """Run *cleanup* once no intercept block is active and work started from every block
    has finished (now, if that's already so)."""
    with _LOCK:
        if _STATE.originals:
            _STATE.cleanups.append(cleanup)
            return
    cleanup()


def current_scope() -> Any:
    """The intercept block the calling code belongs to, if any."""
    return _SCOPE.get() or _STATE.active


def schema_matches(obj: Any, fn: dict[str, Any]) -> bool:
    """A request's bound function schema ``fn`` is exactly what ``obj`` (a tool or a
    plain function) converts to: same description and arguments. A schema bound with
    ``strict=True`` is compared with the strict conversion (OpenAI's strict mode adds
    ``additionalProperties: false`` and makes every argument required)."""
    if _langchain() is None:  # cached: no failed import per request
        return False
    from langchain_core.utils.function_calling import convert_to_openai_function

    params = fn.get("parameters", fn.get("input_schema"))
    for strict in (True, None) if fn.get("strict") else (None,):
        try:
            ref = convert_to_openai_function(obj, strict=strict)
        except Exception:  # noqa: BLE001 - what can't be converted can't match
            continue
        if ref.get("description") == fn.get("description") and ref.get("parameters") == params:
            return True
    return False


def _function_specs(tools: Any) -> list[tuple[str, dict[str, Any], dict[str, Any]]]:
    """(name, function schema, the spec it came in) for each tool a request binds."""
    out = []
    for spec in tools if isinstance(tools, (list, tuple)) else []:
        if not isinstance(spec, dict):
            continue
        inner = spec.get("function")
        fn: dict[str, Any] = inner if isinstance(inner, dict) else spec
        name = fn.get("name") or spec.get("name")
        if isinstance(name, str):
            out.append((name, fn, spec))
    return out


def code_tool_names() -> set[str]:
    """Names of the LangChain tool instances the sweep found and stubbed in this block that
    have code behind them, whatever a request binds under that name. A tool built from a
    schema alone (a ``StructuredTool`` with neither ``func`` nor ``coroutine``, as
    LangChain's ``ToolStrategy`` binds a response format) has none: it's an output schema."""
    return {
        name for name, tools in _STATE.covered_tools.items() if any(_has_code(t) for t in tools)
    }


def mcp_bindings(tools: Any) -> dict[str, bool]:
    """Name -> whether the tool a request binds under it calls an MCP server, judged on the
    tool instance the binding came from: another live tool can have the same name."""
    from agentprobe._mcp import adapter_loaded, is_mcp_tool

    out: dict[str, bool] = {}
    for name, fn, spec in _function_specs(tools) if adapter_loaded() else []:
        params = fn.get("parameters", spec.get("input_schema"))
        source = _STATE.traced_tools.get(id(fn)) or _STATE.traced_tools.get(id(params))
        sources = (
            [source]
            if source is not None
            else [t for t in _STATE.covered_tools.get(name, []) if schema_matches(t, fn)]
        )
        if sources:
            out[name] = all(is_mcp_tool(t) for t in sources)
    return out


def _has_code(tool: Any) -> bool:
    if hasattr(tool, "func") and hasattr(tool, "coroutine"):
        return tool.func is not None or tool.coroutine is not None
    return True  # a BaseTool subclass: its code is in _run / _arun


def stubbed_tool_names(tools: Any) -> set[str]:
    """Names of the tools a request binds whose binding is traced to a stubbed tool
    instance: the schema was converted from that instance while installed (identity), or
    it equals what that instance converts to, name, description and arguments. A plain
    function that only shares a stubbed tool's name is not one of them: its real code
    would run if the model called it."""
    out: set[str] = set()
    for name, fn, spec in _function_specs(tools):
        if name not in _STATE.covered_tools:
            continue
        params = fn.get("parameters", spec.get("input_schema"))
        if id(fn) in _STATE.traced or id(params) in _STATE.traced:
            out.add(name)
        elif any(schema_matches(tool, fn) for tool in _STATE.covered_tools[name]):
            out.add(name)
    return out


def registry_tool_names(
    tools: Any, registry: dict[str, Any], extra: frozenset[str] = frozenset()
) -> set[str]:
    """Names of the tools a request binds that are the registered functions themselves:
    the bound schema is exactly what the registered function converts to. Another
    function that only shares a registered name (in another agent, say) isn't one.
    ``extra``: argument names the user declared the app adds to every schema and removes
    before the call (``sweep(extra_tool_args=)``); they are left out of the comparison."""
    return {
        name
        for name, fn, spec in _function_specs(tools)
        if name in registry
        and _plain_signature(registry[name])
        and (
            schema_matches(registry[name], fn)
            or _arguments_fit(registry[name], fn.get("parameters", spec.get("input_schema")), extra)
        )
    }


def extra_schema_fields(obj: Any, params: Any) -> list[str]:
    """The arguments a bound schema has beyond the registered function's own parameters,
    when it has all of those too: what ``extra_tool_args=`` would have to declare for the
    binding to match. Empty when the schema doesn't contain the function's parameters, or
    the function has a catch-all."""
    if not isinstance(params, dict) or not isinstance(params.get("properties"), dict):
        return []
    named = _named_params(obj)
    if named is None:
        return []
    props = set(params["properties"])
    return sorted(props - named) if named <= props else []


def _named_params(obj: Any) -> set[str] | None:
    """The parameter names of ``obj``, or None when it takes ``*args``/``**kwargs``."""
    try:
        sig = inspect.signature(obj)
    except (TypeError, ValueError):
        return None
    kinds = {p.kind for p in sig.parameters.values()}
    if inspect.Parameter.VAR_KEYWORD in kinds or inspect.Parameter.VAR_POSITIONAL in kinds:
        return None
    return {
        n for n, p in sig.parameters.items() if p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)
    }


def _plain_signature(obj: Any) -> bool:
    """Every parameter of ``obj`` can be named in a schema: none is positional-only,
    ``*args`` or ``**kwargs``. Those can't be matched to a schema's argument names, so
    such a registered function vouches for no binding (on either matching path)."""
    try:
        sig = inspect.signature(obj)
    except (TypeError, ValueError):
        return False
    return all(p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY) for p in sig.parameters.values())


def _arguments_fit(obj: Any, params: Any, extra: frozenset[str] = frozenset()) -> bool:
    """The bound schema names exactly the registered function's parameters: an app writing
    its own schema for that function passes, while a different function that shares the
    name with other arguments (fewer, more, or a catch-all ``**kwargs``) doesn't. Declared
    ``extra`` arguments the function doesn't take are left out first; every parameter of
    the function must still be in the schema."""
    if not isinstance(params, dict):
        return False
    props = params.get("properties")
    if not isinstance(props, dict):
        return False
    named = _named_params(obj)
    if named is None:
        return False  # a catch-all fits any arguments, so it vouches for nothing
    return set(props) - (extra - named) == named


def covered_tool_names() -> set[str]:
    """Names of the LangChain tool instances instrumented so far (while installed)."""
    return set(_STATE.covered)


def installed() -> bool:
    """Whether the interceptor's patches are in place (a block is active, or work started
    from one is still going)."""
    return bool(_STATE.originals)


@contextlib.contextmanager
def intercept(
    probe: Probe, model: Any = None, *, tools: str = "probe", stub_result: Any = None
) -> Iterator[None]:
    if tools not in ("probe", "stub", "off"):
        raise ProbeError(f"tools must be 'probe', 'stub' or 'off', got {tools!r}")
    if not probe.active:
        raise ProbeError("intercept() needs an entered probe: use it inside `with probe() as p:`")
    route = _Route(model) if model is not None else None
    with _LOCK:
        _prune()
        if _STATE.active is not None:
            raise ProbeError("intercept() is already active; blocks can't be nested")
        scope = _Scope(probe, route, tools, stub_result)
        _install()
        _STATE.active = scope
    token = _SCOPE.set(scope)
    try:
        if tools != "off" and _langchain() is not None:
            _scan_tools()
        yield
    finally:
        _SCOPE.reset(token)
        with _LOCK:
            scope.active = False
            _STATE.active = None
            scope.stragglers = [done for done in probe._stragglers if not done()]
            if not scope.settled() and scope not in _STATE.lingering:
                _STATE.lingering.append(scope)  # work started from the block is still going
            _prune()
