"""Steps for a scripted model: what the model returns on each call.

Build a script from these and pass it to :meth:`agentprobe.testing.Probe.model`::

    from agentprobe.testing import probe, script

    with probe() as p:
        model = p.model(
            script.tool_call("search", {"query": "x"}),
            script.reply("Done."),
            max_calls=5,
        )

Steps are served in order, one per model call. A script tests your agent's
control flow (*if* the model responds this way, does the agent cope?). It says
nothing about whether a real model would respond this way.
"""

from __future__ import annotations

import copy
import json
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

from agentprobe._redaction import Redactor
from agentprobe.errors import ProbeError

__all__ = [
    "Seen",
    "Step",
    "ToolCall",
    "tool_call",
    "tool_calls",
    "reply",
    "rate_limited",
    "timed_out",
    "repeat",
]


@dataclass(frozen=True)
class ModelFault:
    """A provider-shaped failure raised by a scripted model step."""

    kind: Literal["rate_limit", "timeout"]
    provider: Literal["openai", "anthropic"]
    retry_after: float | None = None


class Seen:
    """What the model has received when a step's arguments are computed: the messages of
    the request being answered, as the model got them.

    Passed to the function given as ``args`` in :func:`tool_call`. Every lookup fails
    loudly when the value isn't there, so the request is rejected instead of sent with
    guessed arguments.
    """

    def __init__(self, messages: list[dict[str, Any]], names: Mapping[str, str]) -> None:
        self._messages = messages
        self._names = dict(names)  # tool-call id -> tool name, from this model's responses

    @property
    def messages(self) -> list[dict[str, Any]]:
        """The request's messages (``role``, ``content``, ``name``, ``tool_call_id``)."""
        return copy.deepcopy(self._messages)

    def tool_results(self, name: str) -> list[str]:
        """The content of every result for a call to tool *name*, oldest first."""
        out = []
        for m in self._messages:
            if m.get("role") != "tool":
                continue
            tool = self._names.get(m.get("tool_call_id") or "") or m.get("name")
            if tool == name:
                out.append(m.get("content") or "")
        return out

    def tool_result(self, name: str) -> str:
        """The content of the latest result for a call to tool *name*."""
        found = self.tool_results(name)
        if not found:
            raise LookupError(f"the model hasn't received a result from {name!r} yet")
        return found[-1]

    def tool_json(self, name: str) -> Any:
        """The latest result for a call to tool *name*, parsed as JSON."""
        text = self.tool_result(name)
        try:
            return json.loads(text)
        except ValueError as exc:
            # The whole text: whoever reports it redacts first, then shortens, so a
            # credential is never cut where redaction can't recognize it.
            raise ValueError(f"the latest result from {name!r} isn't JSON: {text!r}") from exc


#: A function that computes a tool call's arguments from what the model has received.
ComputeArgs = Callable[[Seen], dict[str, Any]]


@dataclass(frozen=True)
class ToolCall:
    """One tool call the model returns. Exactly one of ``args`` / ``raw_args`` /
    ``compute`` is set; a computed call gets its ``args`` when it's served."""

    name: str
    args: dict[str, Any] | None
    raw_args: str | None
    id: str | None
    compute: ComputeArgs | None = field(default=None, compare=False)

    def describe(self, *, redactor: Redactor | None = None) -> str:
        if self.compute is not None:
            return f"{self.name}(<computed>)"
        shown = self.raw_args if self.raw_args is not None else json.dumps(self.args, default=str)
        if redactor is not None:
            shown = redactor.text(shown)
        if len(shown) > 60:
            shown = shown[:57] + "..."
        return f"{self.name}({shown})"


@dataclass(frozen=True)
class Step:
    """One scripted model response, served ``times`` times (``None`` = every later call).

    Build steps with :func:`tool_call`, :func:`tool_calls`, :func:`reply`,
    :func:`rate_limited`, :func:`timed_out` and :func:`repeat`; don't construct
    this class directly.
    """

    kind: str  # "tool_calls" | "reply" | "fault"
    calls: tuple[ToolCall, ...] = ()
    text: str = ""
    times: int | None = 1
    fault: ModelFault | None = None
    _validated: bool = field(default=False, repr=False, compare=False)

    def describe(self, *, redactor: Redactor | None = None) -> str:
        if self.kind == "reply":
            text = redactor.text(self.text) if redactor is not None else self.text
            text = text if len(text) <= 40 else text[:37] + "..."
            what = f"reply {text!r}"
        elif self.kind == "fault" and self.fault is not None:
            what = f"{self.fault.kind} from {self.fault.provider}"
            if self.fault.retry_after is not None:
                what += f" (retry_after={self.fault.retry_after:g}s)"
            what = f"inject {what}"
        else:
            what = "tool call " + ", ".join(c.describe(redactor=redactor) for c in self.calls)
            if self.text:
                text = redactor.text(self.text) if redactor is not None else self.text
                text = text if len(text) <= 40 else text[:37] + "..."
                what += f" with text {text!r}"
        if self.times is None:
            return f"repeat {what} on every call"
        if self.times != 1:
            return f"repeat {what} x{self.times}"
        return what


def _check_call(name: Any, args: Any, raw_args: Any, id: Any) -> ToolCall:
    if not isinstance(name, str) or not name:
        raise ProbeError(f"tool_call needs a tool name (a non-empty string), got {name!r}")
    if args is not None and raw_args is not None:
        raise ProbeError("tool_call takes args or raw_args, not both")
    if callable(args):
        if raw_args is not None:
            raise ProbeError("tool_call takes args or raw_args, not both")
        if id is not None and (not isinstance(id, str) or not id):
            raise ProbeError(f"tool_call id must be a non-empty string, got {id!r}")
        return ToolCall(name=name, args=None, raw_args=None, id=id, compute=args)
    if raw_args is not None and not isinstance(raw_args, str):
        raise ProbeError(
            f"raw_args must be a string delivered unchanged (e.g. malformed JSON), got "
            f"{type(raw_args).__name__}"
        )
    if args is not None and not isinstance(args, dict):
        raise ProbeError(f"tool_call args must be a dict, got {type(args).__name__}")
    if args is not None:
        try:
            json.dumps(args)
        except (TypeError, ValueError) as exc:
            raise ProbeError(
                f"tool_call args must be JSON-serializable (a model can only send JSON): {exc}"
            ) from exc
    if id is not None and (not isinstance(id, str) or not id):
        raise ProbeError(f"tool_call id must be a non-empty string, got {id!r}")
    frozen_args = None if raw_args is not None else copy.deepcopy(args if args is not None else {})
    return ToolCall(name=name, args=frozen_args, raw_args=raw_args, id=id)


def _check_text(text: Any) -> str:
    if not isinstance(text, str):
        raise ProbeError(f"tool_call text must be a string, got {type(text).__name__}")
    return text


def tool_call(
    name: str,
    args: dict[str, Any] | ComputeArgs | None = None,
    *,
    raw_args: str | None = None,
    id: str | None = None,
    text: str = "",
) -> Step:
    """The model calls tool *name* with *args* (a JSON-serializable dict).

    *args* can also be a function that computes them when the step is served, from what
    the model has received so far (a :class:`Seen`). Use it for a value your app only
    creates during the run, such as an order or approval ID::

        script.tool_call("place", lambda seen: {"id": seen.tool_json("propose")["id"]})

    It fails closed: if the function raises, or returns something other than a
    dict that is valid JSON (NaN and Infinity aren't), the request is rejected with
    :class:`~agentprobe.testing.ComputedArgumentsFailed` and fails the gate. The
    arguments actually sent are recorded with the request.

    ``raw_args`` instead sends the arguments as a string, delivered to your agent
    unchanged: use it for malformed JSON. ``id`` fixes the tool-call ID; by default
    each delivery gets a fresh, unique one.

    ``text`` is sent in the same response as the call, as a model narrates one
    ("Let me check that order…"). The app gets it as the message's content.
    """
    return Step(
        kind="tool_calls", calls=(_check_call(name, args, raw_args, id),), text=_check_text(text)
    )


def tool_calls(*calls: Step, text: str = "") -> Step:
    """Several tool calls in one model response. Each argument is a :func:`tool_call`;
    ``text`` is the response's text, sent with the calls."""
    if not calls:
        raise ProbeError("tool_calls needs at least one tool_call(...)")
    collected: list[ToolCall] = []
    for c in calls:
        if not isinstance(c, Step) or c.kind != "tool_calls" or len(c.calls) != 1 or c.times != 1:
            raise ProbeError("tool_calls takes tool_call(...) steps only")
        if c.text:
            raise ProbeError(
                "inside tool_calls(...), put the response's text on tool_calls(..., text=)"
            )
        collected.append(c.calls[0])
    ids = [c.id for c in collected if c.id is not None]
    if len(ids) != len(set(ids)):
        raise ProbeError("tool calls in one response need distinct ids")
    return Step(kind="tool_calls", calls=tuple(collected), text=_check_text(text))


def reply(text: str) -> Step:
    """The model answers with *text* and calls no tool. ``reply("")`` is an empty reply."""
    if not isinstance(text, str):
        raise ProbeError(f"reply takes a string, got {type(text).__name__}")
    return Step(kind="reply", text=text)


def _provider(provider: str) -> Literal["openai", "anthropic"]:
    if provider not in ("openai", "anthropic"):
        raise ProbeError(
            f"provider must be 'openai' or 'anthropic', got {provider!r}; "
            "use the corresponding SDK exception for other providers"
        )
    return provider  # type: ignore[return-value]


def rate_limited(
    *, provider: Literal["openai", "anthropic"], retry_after: int | float = 1.0
) -> Step:
    """Inject the selected provider's rate-limit exception on one model call.

    The optional provider SDK is imported only when this step is reached. Its
    exception carries HTTP 429 and a Retry-After header. The failure occurs
    above the provider SDK, so it exercises agent/LangChain retry handling, not
    the SDK's own transport retries.
    """
    if isinstance(retry_after, bool) or not isinstance(retry_after, (int, float)):
        raise ProbeError(f"retry_after must be a finite non-negative number, got {retry_after!r}")
    try:
        retry_after_value = float(retry_after)
    except OverflowError:
        retry_after_value = math.inf
    if not math.isfinite(retry_after_value) or retry_after_value < 0:
        raise ProbeError(f"retry_after must be a finite non-negative number, got {retry_after!r}")
    return Step(
        kind="fault",
        fault=ModelFault("rate_limit", _provider(provider), retry_after_value),
    )


def timed_out(*, provider: Literal["openai", "anthropic"]) -> Step:
    """Inject the selected provider's timeout exception on one model call.

    This raises immediately; it does not simulate a stalled request, cancel a
    hung task, or enforce a wall-clock deadline.
    """
    return Step(kind="fault", fault=ModelFault("timeout", _provider(provider)))


def repeat(step: Step, times: int | None = None) -> Step:
    """Serve *step* ``times`` times, or on every later call when ``times`` is None.

    An unbounded repeat must be the last step and needs ``max_calls`` on the model,
    so a runaway loop fails the test instead of running forever.
    """
    if not isinstance(step, Step):
        raise ProbeError("repeat takes a step: tool_call(...), tool_calls(...) or reply(...)")
    if step.times != 1:
        raise ProbeError("repeat cannot wrap another repeat")
    if times is not None and (isinstance(times, bool) or not isinstance(times, int) or times < 1):
        raise ProbeError(f"repeat times must be a positive integer or None, got {times!r}")
    if times is not None and any(c.id is not None for c in step.calls) and times > 1:
        raise ProbeError(
            "a repeated tool_call can't have a fixed id: each delivery needs a unique id"
        )
    if times is None and any(c.id is not None for c in step.calls):
        raise ProbeError(
            "a repeated tool_call can't have a fixed id: each delivery needs a unique id"
        )
    return Step(kind=step.kind, calls=step.calls, text=step.text, times=times, fault=step.fault)
