"""A scripted model: deterministic model responses for testing an agent's control flow.

Create one with :meth:`agentprobe.testing.Probe.model` and hand it to your agent
through a front end:

* :meth:`ScriptedModel.langchain` - a LangChain chat model (needs ``[langchain]``).
* :meth:`ScriptedModel.serve` - a local OpenAI Chat Completions endpoint
  (``POST {base_url}/chat/completions``, non-streaming), standard library only.

Contract (see the docs page "Script the model"):

* Every request is recorded as *attempted*, then either *served*, *injected*
  (a declared provider exception is raised), or *rejected*. The checks and the
  choice of step happen under one lock, so ``max_calls`` bounds attempts,
  retries included.
* Consuming a response or injected fault consumes its step. After the last
  step any further request is rejected with :class:`ScriptExhausted`.
* Scripts are sequential. A request that arrives while another response is
  still being built is rejected with :class:`ScriptOverlap`. Other concurrent
  requests are served in arrival order, so which caller gets which step isn't
  defined; give each concurrent caller its own scripted model.
* Every rejection fails the probe's gate, even if the agent catches the
  exception. Requests after the probe closed are recorded as late and are never
  evidence.

A script tests control flow (*if* the model responds this way, does the agent
cope?), not model intelligence.
"""

from __future__ import annotations

import copy
import dataclasses
import importlib
import json
import threading
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, cast

from agentprobe._redaction import Redactor
from agentprobe._text import exc_text
from agentprobe.errors import AgentProbeError, ProbeError
from agentprobe.script import ModelFault, Seen, Step, ToolCall

if TYPE_CHECKING:
    from agentprobe._scripted_server import ScriptedServer

#: Prefix of generated tool-call ids. Explicit ids may not use it, so a generated
#: id can never collide with one from the script.
_GENERATED_PREFIX = "agentprobe_call_"

__all__ = [
    "ComputedArgumentsFailed",
    "ModelBudgetExceeded",
    "ModelCallRecord",
    "ModelCallRejected",
    "ScriptExhausted",
    "ScriptOverlap",
    "ScriptedModel",
    "UnsupportedModelRequest",
    "ModelCallAfterProbe",
]


# ---------------------------------------------------------------------------
# Exceptions: harness failures, not simulated provider errors
# ---------------------------------------------------------------------------


class ModelCallRejected(AgentProbeError):
    """A request to a scripted model was rejected. Recorded, and fails the gate
    (except late requests), even if the agent catches it."""

    outcome = "rejected"


class ModelBudgetExceeded(ModelCallRejected):
    """The agent asked for more than ``max_calls`` model attempts."""

    outcome = "budget_exceeded"


class ScriptExhausted(ModelCallRejected):
    """The agent asked for another response after the last scripted step."""

    outcome = "exhausted"


class ScriptOverlap(ModelCallRejected):
    """A request arrived while another was still being served. Scripts are
    sequential; concurrent model calls aren't supported."""

    outcome = "overlap"


#: How much of an error message a computed-arguments failure keeps (after redaction).
_DETAIL_PREVIEW = 300


class ComputedArgumentsFailed(ModelCallRejected):
    """A step's computed tool-call arguments couldn't be built (the function raised, or
    didn't return a JSON-serializable dict), so nothing was sent."""

    outcome = "args_failed"


class UnsupportedModelRequest(ModelCallRejected):
    """A front end received a request it doesn't support (e.g. streaming)."""

    outcome = "unsupported"


class ModelCallAfterProbe(ModelCallRejected):
    """A request arrived after the probe closed. Recorded as late, never evidence."""

    outcome = "late"


# ---------------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------------


def message(
    role: str,
    content: str = "",
    *,
    name: str | None = None,
    tool_call_id: str | None = None,
    tool_call_ids: list[str] | None = None,
) -> dict[str, Any]:
    """A message as the model received it, normalised across front ends."""
    return {
        "role": role,
        "content": content,
        "name": name,
        "tool_call_id": tool_call_id,
        "tool_call_ids": list(tool_call_ids or []),
    }


@dataclass
class ModelCallRecord:
    """One request that reached a scripted model. Observed, never inferred.

    ``outcome`` is ``"served"`` for a response, ``"injected"`` for a declared
    provider fault, or the reason a request was rejected:
    ``"budget_exceeded"``, ``"exhausted"``, ``"overlap"``, ``"unsupported"``,
    ``"args_failed"`` (computed tool-call arguments couldn't be built) or
    ``"late"`` (after the probe closed; never evidence).
    """

    model: int  # which scripted model in the probe (1-based)
    index: int  # request order for this model (1-based), rejected requests included
    front_end: str  # "langchain" | "server"
    outcome: str
    messages: list[dict[str, Any]]  # what the model received (see message())
    tools_offered: list[str]
    step: int | None = None  # 1-based position of the step served
    step_description: str | None = None
    returned_content: str | None = None
    returned_tool_calls: list[dict[str, Any]] = field(default_factory=list)
    fault: str | None = None
    provider: str | None = None
    retry_after: float | None = None
    detail: str | None = None  # why it was rejected
    after_probe_end: bool = False
    run_index: int | None = None

    def __repr__(self) -> str:
        # Metadata only: messages and returned content stay out of tracebacks and logs.
        step = f", step {self.step}" if self.step is not None else ""
        return f"ModelCallRecord(model {self.model} #{self.index}, {self.outcome}{step})"

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclass(frozen=True)
class Served:
    """The response a front end must deliver for one served request."""

    content: str
    tool_calls: tuple[tuple[str, ToolCall], ...]  # (id, call)
    exception: BaseException | None = None


def _retry_after_header(seconds: float) -> str:
    """Retry-After as providers send it: whole seconds as an integer (``"7"``, not
    ``"7.0"``, which ``int()`` can't parse); a fractional value as given."""
    return str(int(seconds)) if seconds.is_integer() else repr(seconds)


def _sdk_http_module(sdk_exceptions: Any) -> Any:
    """The HTTP library the SDK's own exceptions are built with: ``httpx2`` in the
    latest openai and anthropic releases, ``httpx`` before. An injected error uses
    the same request and response classes as a real one."""
    module = getattr(sdk_exceptions, "httpx2", None) or getattr(sdk_exceptions, "httpx", None)
    if module is None:
        import httpx

        module = httpx
    return module


def _model_fault_exception(fault: ModelFault) -> BaseException:
    """Build a fresh provider exception without importing SDKs at module load."""
    try:
        sdk: Any = importlib.import_module(fault.provider)
        http = _sdk_http_module(importlib.import_module(f"{fault.provider}._exceptions"))
    except ImportError as exc:
        extra = "openai" if fault.provider == "openai" else "anthropic"
        step = "rate_limited" if fault.kind == "rate_limit" else "timed_out"
        raise ProbeError(
            f"script.{step}(provider={fault.provider!r}) requires the provider SDK; "
            f"install agentprobe-toolkit[{extra}]"
        ) from exc

    endpoint = "chat/completions" if fault.provider == "openai" else "messages"
    request = http.Request("POST", f"https://api.agentprobe.invalid/v1/{endpoint}")
    if fault.kind == "timeout":
        return cast(BaseException, sdk.APITimeoutError(request))

    assert fault.retry_after is not None
    message = "Rate limit injected by AgentProbe"
    # The response carries the JSON a real 429 carries, so apps that read
    # exc.response.json() see the same thing.
    payload: dict[str, Any] = (
        {
            "error": {
                "message": message,
                "type": "requests",
                "param": None,
                "code": "rate_limit_exceeded",
            }
        }
        if fault.provider == "openai"
        else {"type": "error", "error": {"type": "rate_limit_error", "message": message}}
    )
    response = http.Response(
        429,
        headers={"retry-after": _retry_after_header(fault.retry_after)},
        json=payload,
        request=request,
    )
    # The SDK's client turns a real error response into the exception, and versions
    # differ: recent OpenAI clients unwrap "error" (exc.code == "rate_limit_exceeded",
    # which apps check to tell a rate limit from "insufficient_quota", also a 429)
    # while openai 1.0.0 doesn't (exc.code is None there); Anthropic keeps the whole
    # body; each formats str(exc) its own way. So let the installed SDK build it, with
    # the method it uses for real responses. That method reads only the response, not
    # the client's settings, so an uninitialized client is enough.
    client_type = sdk.OpenAI if fault.provider == "openai" else sdk.Anthropic
    try:
        from_response = client_type._make_status_error_from_response
        built = from_response(object.__new__(client_type), response)
    except Exception:  # noqa: BLE001 - a changed private method; build it directly
        built = None
    if isinstance(built, sdk.RateLimitError):
        return cast(BaseException, built)
    body = payload["error"] if fault.provider == "openai" else payload
    return cast(BaseException, sdk.RateLimitError(message, response=response, body=body))


# ---------------------------------------------------------------------------
# The scripted model
# ---------------------------------------------------------------------------


_Computing = tuple[tuple[ToolCall, ...], int, threading.Event | None]


class _RequestOrder:
    """One order shared by the scripted models of a probe: when each request started
    and, on the same counter, when each served response was returned. Private: the
    reports' ``run_index`` is the start order alone."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._started = 0
        self._records: list[tuple[int, ModelCallRecord]] = []
        self._positions: dict[int, int] = {}
        # (model, index) -> (start tick, return tick or None), for this run's records.
        self._timeline: dict[tuple[int, int], tuple[int, int | None]] = {}
        # The last tick of the previous run.
        self._run_start = 0
        self.owner = object()

    def run_start(self) -> int:
        """Requests of the current run started after this tick."""
        with self._lock:
            return self._run_start

    def start(self) -> int:
        with self._lock:
            self._started += 1
            return self._started

    def returned(self, record: ModelCallRecord) -> None:
        """The served response for *record* was built and handed back to the caller (a
        tick after every request that started before it). The earliest tick wins: a
        call already made visible another way keeps that tick."""
        with self._lock:
            self._started += 1
            ticks = self._timeline.get((record.model, record.index))
            if ticks is not None and ticks[1] is None:
                self._timeline[(record.model, record.index)] = (ticks[0], self._started)

    def visible(self, model: int) -> None:
        """Every recorded call of *model* is visible from now (its record was read
        through the public ``calls``), whether or not its front end has returned it."""
        with self._lock:
            self._started += 1
            for key, ticks in self._timeline.items():
                if key[0] == model and ticks[1] is None:
                    self._timeline[key] = (ticks[0], self._started)

    def record(self, started: int, record: ModelCallRecord) -> None:
        with self._lock:
            self._positions[record.model] = record.index
            if record.after_probe_end:
                return
            pos = len(self._records)
            while pos and self._records[pos - 1][0] > started:
                self._records[pos - 1][1].run_index = pos + 1
                pos -= 1
            record.run_index = pos + 1
            self._records.insert(pos, (started, record))
            self._timeline[(record.model, record.index)] = (started, None)

    def finish_run(self) -> tuple[dict[int, int], dict[tuple[int, int], tuple[int, int | None]]]:
        """Each model's request count, and this run's timeline; starts the next run."""
        with self._lock:
            self._records.clear()
            timeline, self._timeline = self._timeline, {}
            self._run_start = self._started
            return self._positions.copy(), timeline


class ScriptedModel:
    """Serves scripted steps in order; records every request. Create it with
    :meth:`agentprobe.testing.Probe.model`, not directly."""

    def __init__(
        self,
        steps: tuple[Step, ...],
        *,
        max_calls: int | None,
        allow_unused: bool,
        model_id: int,
        order: _RequestOrder | None = None,
        redactor: Redactor | None = None,
    ) -> None:
        self._redactor = redactor if redactor is not None else Redactor()
        if not steps:
            raise ProbeError("a scripted model needs at least one step")
        seen_ids: dict[str, int] = {}
        for i, s in enumerate(steps, start=1):
            for c in s.calls if isinstance(s, Step) else ():
                if c.id is None:
                    continue
                if c.id.startswith(_GENERATED_PREFIX):
                    raise ProbeError(
                        f"step {i}: tool-call id {c.id!r} uses the prefix "
                        f"{_GENERATED_PREFIX!r}, which is reserved for generated ids"
                    )
                if c.id in seen_ids and seen_ids[c.id] != i:
                    raise ProbeError(
                        f"steps {seen_ids[c.id]} and {i} both use tool-call id {c.id!r}; "
                        "every tool call the model returns needs a unique id, or an "
                        "answer to one call could be mistaken for an answer to another"
                    )
                seen_ids[c.id] = i
            if not isinstance(s, Step):
                raise ProbeError(
                    f"step {i} is not a script step; build steps with script.tool_call, "
                    "script.tool_calls, script.reply, script.rate_limited, "
                    "script.timed_out or script.repeat"
                )
            if s.times is None and i != len(steps):
                raise ProbeError(
                    f"step {i} ({s.describe(redactor=self._redactor)}) repeats forever, "
                    "so the steps after it "
                    "could never run; make it the last step"
                )
        if max_calls is not None and (
            isinstance(max_calls, bool) or not isinstance(max_calls, int) or max_calls < 1
        ):
            raise ProbeError(f"max_calls must be a positive integer or None, got {max_calls!r}")
        unbounded = steps[-1].times is None
        if unbounded and max_calls is None:
            raise ProbeError(
                "script.repeat(...) without times= needs max_calls, so a runaway loop "
                "fails the test instead of running forever"
            )
        total = None if unbounded else sum(s.times or 0 for s in steps)
        if total is not None and max_calls is not None and total > max_calls:
            raise ProbeError(
                f"the script has {total} model attempts but max_calls={max_calls}, so it could "
                "never be used up; raise max_calls or shorten the script"
            )
        self._steps = steps
        self.has_fault_steps = any(step.fault is not None for step in steps)
        self._max_calls = max_calls
        self._allow_unused = allow_unused
        self._id = model_id
        self._order = order if order is not None else _RequestOrder()
        self._lock = threading.Lock()
        self._delivered = [0] * len(steps)
        self._cursor = 0
        self._attempts = 0
        self._records: list[ModelCallRecord] = []
        self._in_flight = False
        # The step whose arguments are being computed: its calls, when its request
        # started, and the event that says its caller stopped waiting.
        self._computing: _Computing | None = None
        # The same for computations that ended too late to be served.
        self._late_computing: list[_Computing] = []
        self._closed = False
        self._servers: list[ScriptedServer] = []

    # ---- front ends ----------------------------------------------------------------

    def langchain(self) -> Any:
        """A LangChain chat model that follows this script (needs ``[langchain]``).

        Supports ``invoke``/``ainvoke``, ``stream``/``astream`` (one chunk per reply) and
        ``bind_tools``."""
        try:
            from agentprobe._scripted_langchain import ScriptedChatModel
        except ModuleNotFoundError as exc:
            from agentprobe._extras import missing_extra

            raise missing_extra(exc, "ScriptedModel.langchain()", "langchain") from exc

        # cache=False: a global LangChain cache (set_llm_cache) would answer
        # repeated prompts itself, so requests would bypass the script unrecorded.
        return ScriptedChatModel(script=self, cache=False)

    def serve(self) -> ScriptedServer:
        """Start a local OpenAI Chat Completions endpoint on 127.0.0.1 that follows
        this script. Use it as a context manager; it also stops when the probe closes.

        The one supported request is ``POST {server.base_url}/chat/completions``
        without streaming. Anything else gets an HTTP 400 and fails the gate."""
        from agentprobe._scripted_server import ScriptedServer

        with self._lock:
            if self._closed:
                raise ProbeError("cannot start a server for a closed probe")
            server = ScriptedServer(self)
            self._servers.append(server)
        return server

    # ---- the request protocol (used by the front ends) -----------------------------

    def _next_step_computes(self) -> bool:
        """The step the next request would get has computed arguments."""
        with self._lock:
            if self._cursor >= len(self._steps):
                return False
            return any(c.compute is not None for c in self._steps[self._cursor].calls)

    def _append_record(self, started: int, record: ModelCallRecord) -> None:
        self._order.record(started, record)
        self._records.append(record)

    def _begin(
        self,
        messages: list[dict[str, Any]],
        tools_offered: list[str],
        front_end: str,
        *,
        abandoned: threading.Event | None = None,
    ) -> tuple[ModelCallRecord, Served]:
        """Record a request and choose its response atomically. Raises a
        :class:`ModelCallRejected` subclass (after recording it) on rejection.
        A served request must be followed by :meth:`_end`."""
        with self._lock:
            index = len(self._records) + 1
            started = self._order.start()
            rejection: ModelCallRejected | None = None
            if self._closed:
                rejection = ModelCallAfterProbe(
                    "the probe has closed; this request was not served and is not evidence"
                )
            elif self._in_flight:
                rejection = ScriptOverlap(
                    "another request to this scripted model was still being served; "
                    "scripts are sequential and don't support concurrent model calls"
                )
            elif self._cursor >= len(self._steps):
                rejection = ScriptExhausted(
                    f"the script's {self._attempts} step(s) were all used; the agent "
                    f"asked for another (request {index})"
                )
            elif self._max_calls is not None and self._attempts >= self._max_calls:
                rejection = ModelBudgetExceeded(
                    f"max_calls={self._max_calls} reached; the agent asked for another "
                    f"response (request {index})"
                )
            elif self._steps[self._cursor].kind == "fault" and front_end != "langchain":
                rejection = UnsupportedModelRequest(
                    "provider fault steps require model.langchain(); they cannot be "
                    "passed through by the scripted HTTP server"
                )
            if rejection is not None:
                self._append_record(
                    started,
                    ModelCallRecord(
                        model=self._id,
                        index=index,
                        front_end=front_end,
                        outcome=rejection.outcome,
                        messages=messages,
                        tools_offered=tools_offered,
                        detail=str(rejection),
                        after_probe_end=rejection.outcome == "late",
                    ),
                )
                raise rejection
            pos = self._cursor
            step = self._steps[pos]
            try:
                exception = _model_fault_exception(step.fault) if step.fault is not None else None
            except Exception as exc:
                # If the declared fault cannot be constructed (for example, because
                # an optional SDK is missing or changed its exception constructor),
                # record the failed attempt before raising so catching the error
                # cannot make the gate pass (even with allow_unused).
                self._attempts += 1
                self._append_record(
                    started,
                    ModelCallRecord(
                        model=self._id,
                        index=index,
                        front_end=front_end,
                        outcome="unsupported",
                        messages=messages,
                        tools_offered=tools_offered,
                        step=pos + 1,
                        step_description=step.describe(redactor=self._redactor),
                        detail=exc_text(exc),
                    ),
                )
                raise
            if not any(c.compute is not None for c in step.calls):
                return self._serve(
                    pos, step, step.calls, exception, messages, tools_offered, front_end, started
                )
            # Computed arguments run the user's function, which must not run under the
            # lock: it could read this model (a deadlock), or take long enough to hold
            # up the probe's deadline. Reserve the model instead, so an overlapping
            # request is still rejected, and compute outside the lock.
            self._in_flight = True
            self._computing = (step.calls, started, abandoned)
            names = {
                tc["id"]: tc["name"]
                for r in self._records
                if r.outcome == "served"
                for tc in r.returned_tool_calls
            }
        try:
            resolved = self._resolve(step, messages, names)
        except BaseException as exc:
            # Fail closed on anything, BaseException included: nothing is sent, the
            # attempt counts toward max_calls and the step stays unconsumed, so the
            # gate fails even if the agent catches the error. Unless nobody is waiting
            # any more: then, as for a late success, the request isn't evidence.
            failed = (
                exc
                if isinstance(exc, ComputedArgumentsFailed)
                else ComputedArgumentsFailed(
                    f"the arguments couldn't be computed: {type(exc).__name__}"
                )
            )
            with self._lock:
                self._in_flight = False
                self._computing = None
                if self._gave_up(abandoned):
                    self._late_computing.append((step.calls, started, abandoned))
                    late = self._record_late(messages, tools_offered, front_end, started)
                else:
                    late = None
                    self._attempts += 1
                    self._append_record(
                        started,
                        ModelCallRecord(
                            model=self._id,
                            index=len(self._records) + 1,
                            front_end=front_end,
                            outcome=failed.outcome,
                            messages=messages,
                            tools_offered=tools_offered,
                            step=pos + 1,
                            step_description=step.describe(redactor=self._redactor),
                            detail=str(failed),
                        ),
                    )
            if late is not None:
                raise late from self._cause(exc)
            raise
        with self._lock:
            self._in_flight = False
            self._computing = None
            if self._gave_up(abandoned):
                self._late_computing.append((step.calls, started, abandoned))
                raise self._record_late(messages, tools_offered, front_end, started)
            return self._serve(
                pos, step, resolved, exception, messages, tools_offered, front_end, started
            )

    def _gave_up(self, abandoned: threading.Event | None) -> bool:
        """The probe closed, or the caller stopped waiting, during a computation.
        Called under the lock."""
        return self._closed or (abandoned is not None and abandoned.is_set())

    def _record_late(
        self,
        messages: list[dict[str, Any]],
        tools_offered: list[str],
        front_end: str,
        started: int | None = None,
    ) -> ModelCallAfterProbe:
        """Record a request whose computation finished, or failed, after nobody was
        waiting for it: not served, and not evidence either way. Called under the lock."""
        if started is None:
            started = self._order.start()
        late = ModelCallAfterProbe(
            "the probe closed, or the caller stopped waiting, while the step's arguments "
            "were being computed; this request was not served and is not evidence"
        )
        self._append_record(
            started,
            ModelCallRecord(
                model=self._id,
                index=len(self._records) + 1,
                front_end=front_end,
                outcome=late.outcome,
                messages=messages,
                tools_offered=tools_offered,
                detail=str(late),
                after_probe_end=True,
            ),
        )
        return late

    def _serve(
        self,
        pos: int,
        step: Step,
        resolved: tuple[ToolCall, ...],
        exception: BaseException | None,
        messages: list[dict[str, Any]],
        tools_offered: list[str],
        front_end: str,
        started: int,
    ) -> tuple[ModelCallRecord, Served]:
        """Consume the step and record the response. Called under the lock."""
        index = len(self._records) + 1
        self._delivered[pos] += 1
        if step.times is not None and self._delivered[pos] >= step.times:
            self._cursor += 1
        self._attempts += 1
        calls = tuple(
            (c.id or f"{_GENERATED_PREFIX}{self._id}_{index}_{k}", c)
            for k, c in enumerate(resolved, start=1)
        )
        served = Served(
            content=step.text if step.kind in ("reply", "tool_calls") else "",
            tool_calls=calls,
            exception=exception,
        )
        record = ModelCallRecord(
            model=self._id,
            index=index,
            front_end=front_end,
            outcome="injected" if step.fault is not None else "served",
            messages=messages,
            tools_offered=tools_offered,
            step=pos + 1,
            step_description=step.describe(redactor=self._redactor),
            returned_content=served.content,
            returned_tool_calls=[
                {
                    "id": cid,
                    "name": c.name,
                    "args": copy.deepcopy(c.args),
                    "raw_args": c.raw_args,
                }
                for cid, c in calls
            ],
            fault=step.fault.kind if step.fault is not None else None,
            provider=step.fault.provider if step.fault is not None else None,
            retry_after=step.fault.retry_after if step.fault is not None else None,
        )
        self._append_record(started, record)
        self._in_flight = True
        return record, served

    def _resolve(
        self, step: Step, messages: list[dict[str, Any]], names: dict[str, str]
    ) -> tuple[ToolCall, ...]:
        """The step's tool calls with computed arguments filled in. Called *without* the
        lock (see :meth:`_begin`). Raises :class:`ComputedArgumentsFailed` instead of
        sending a guess. The arguments kept are exactly the JSON the model sends."""
        seen = Seen(copy.deepcopy(messages), names)
        out = []
        for c in step.calls:
            if c.compute is None:
                out.append(c)
                continue
            try:
                args = c.compute(seen)
            except Exception as exc:  # noqa: BLE001 - any failure means no guessed call
                raise ComputedArgumentsFailed(
                    f"the arguments for {c.name} couldn't be computed: "
                    f"{self._redactor.preview(exc_text(exc), _DETAIL_PREVIEW)}"
                ) from self._cause(exc)
            if not isinstance(args, dict):
                raise ComputedArgumentsFailed(
                    f"the arguments for {c.name} must be computed as a dict, got "
                    f"{type(args).__name__}"
                )
            try:
                # Strict JSON (no NaN or Infinity), round-tripped so what's recorded is
                # what's sent: non-string keys become strings, tuples become lists.
                sent = json.loads(json.dumps(args, allow_nan=False))
            except Exception as exc:  # noqa: BLE001 - TypeError, ValueError, RecursionError...
                raise ComputedArgumentsFailed(
                    f"the computed arguments for {c.name} aren't JSON-serializable (a model "
                    f"can only send JSON): "
                    f"{self._redactor.preview(exc_text(exc), _DETAIL_PREVIEW)}"
                ) from self._cause(exc)
            out.append(dataclasses.replace(c, args=sent, compute=None))
        return tuple(out)

    def _cause(self, exc: BaseException) -> BaseException | None:
        """The exception to chain a failure to: none while redacting, since a traceback
        prints the chained exception's own (unredacted) message."""
        return None if self._redactor.enabled else exc

    def _end(self) -> None:
        with self._lock:
            self._in_flight = False

    def _handed_back(self, record: ModelCallRecord) -> None:
        """The front end built *record*'s response and is about to hand it to the caller.
        Called no later than the app can see it (before an HTTP write, say): recording it
        early only makes a reused call ID unassessed, recording it late could pass it."""
        self._order.returned(record)

    def _reject_unsupported(
        self,
        messages: list[dict[str, Any]],
        tools_offered: list[str],
        front_end: str,
        detail: str,
    ) -> ModelCallRejected:
        """Record an unsupported request and return the exception describing it."""
        with self._lock:
            late = self._closed
            started = self._order.start()
            exc: ModelCallRejected = (
                ModelCallAfterProbe(f"after the probe closed: {detail}")
                if late
                else UnsupportedModelRequest(detail)
            )
            self._append_record(
                started,
                ModelCallRecord(
                    model=self._id,
                    index=len(self._records) + 1,
                    front_end=front_end,
                    outcome=exc.outcome,
                    messages=messages,
                    tools_offered=tools_offered,
                    detail=str(exc),
                    after_probe_end=late,
                ),
            )
        return exc

    # ---- evidence ----------------------------------------------------------------------

    def _request_count(self) -> int:
        with self._lock:
            return len(self._records)

    def _unfinished_computing_calls(self) -> list[tuple[str, str | None, int]]:
        """Calls of computed steps that weren't served: (tool, call ID, start). One whose
        caller stopped waiting counts only for the run it started in. With a caller that
        still waits, its call would be this run's, whichever run started it."""
        with self._lock:
            since = self._order.run_start()
            steps = [*self._late_computing, *([self._computing] if self._computing else [])]
            self._late_computing.clear()
            return [
                (c.name, c.id, started)
                for calls, started, abandoned in steps
                if started > since or abandoned is None or not abandoned.is_set()
                for c in calls
            ]

    @property
    def calls(self) -> list[ModelCallRecord]:
        """Snapshot of every request, in arrival order. Reading it makes every recorded
        call visible to the reader (its tool-call IDs included), so the delivery checks
        count those calls as returned from now, even before their response is built."""
        with self._lock:
            self._order.visible(self._id)
            return self._snapshot_locked()

    def _snapshot(self, start: int = 0, stop: int | None = None) -> list[ModelCallRecord]:
        """:attr:`calls` for AgentProbe's own reports: reading it shows nothing to the app."""
        with self._lock:
            return self._snapshot_locked(start, stop)

    def _snapshot_locked(self, start: int = 0, stop: int | None = None) -> list[ModelCallRecord]:
        # Deep copies: editing a report must never rewrite the observations.
        return [copy.deepcopy(r) for r in self._records[start:stop]]

    def problems(self) -> list[str]:
        """Gate failures: rejected requests (except late ones) and unused steps."""
        with self._lock:
            out: list[str] = []
            for r in self._records:
                if r.outcome not in ("served", "injected", "late"):
                    out.append(f"scripted model {self._id}, request {r.index}: {r.detail}")
            if not self._allow_unused:
                ended = f"the run ended after {self._attempts} scripted model attempt(s)"
                for i, (step, n) in enumerate(zip(self._steps, self._delivered), start=1):
                    if step.times is None and n == 0:
                        out.append(
                            f"scripted model {self._id}, step {i} "
                            f"({step.describe(redactor=self._redactor)}) "
                            f"unused: {ended}"
                        )
                    elif step.times is not None and n < step.times:
                        used = "unused" if n == 0 else f"delivered {n} of {step.times}"
                        out.append(
                            f"scripted model {self._id}, step {i} "
                            f"({step.describe(redactor=self._redactor)}) "
                            f"{used}: {ended}"
                        )
            return out

    def _close(self) -> None:
        with self._lock:
            self._closed = True
            servers = list(self._servers)
        for s in servers:
            s.close()
