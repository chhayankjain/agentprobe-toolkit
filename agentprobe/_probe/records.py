"""What a probe records: tool calls, scenario evidence, assertions and the gate."""

from __future__ import annotations

import copy
import dataclasses
import inspect
from dataclasses import dataclass, field
from typing import Any

_UNSERIALIZED_CALL_FIELDS = frozenset(
    {
        "raw_args",
        "raw_kwargs",
        "exact_args",
        "exact_kwargs",
        "signature",
        "_tool_call_id",
        "_fault_kind",
    }
)


@dataclass
class CallRecord:
    """One tool call seen through a wrapper. Observed, never inferred.

    Created when the call **starts** (``status="pending"``), completed when it
    returns or raises. ``started_seq`` / ``completed_seq`` order start and
    completion events across all tools in the probe.
    """

    index: int  # invocation order across all tools in this probe (1-based)
    tool: str
    tool_call_index: int  # nth call to this tool while the probe was active; 0 if after end
    args: list[Any]  # JSON-safe snapshot taken when the call started; never changes
    kwargs: dict[str, Any]  # JSON-safe snapshot taken when the call started
    status: str = "pending"  # "pending" | "completed"
    outcome: str | None = None  # "returned" | "raised" once completed
    value: str | None = None
    exception_type: str | None = None
    exception_message: str | None = None
    injected: bool = False
    fault: str | None = None  # scenario description when injected
    rule_id: int | None = None
    duration_ms: float | None = None
    span_id: str | None = None
    #: The OpenTelemetry trace the call's span belongs to (32 hex digits); all
    #: zeros when no tracer provider is configured, like ``span_id``.
    trace_id: str | None = None
    started_seq: int = 0
    completed_seq: int | None = None
    after_probe_end: bool = False  # started after the probe closed (never evidence)
    completed_after_close: bool = False  # started while active, finished after close
    #: Why this call can't count as evidence (for example, the tool returned a
    #: generator). Any such call fails the gate.
    unsupported: str | None = None
    #: What the tool returned (a redacted preview, like ``value``), when a data fault
    #: such as ``drops()`` changed it. ``value`` is then what the agent got.
    original_value: str | None = None
    #: The live objects your agent passed, kept for debugging only. They are the
    #: caller's objects and may change after the call; evidence and reports use
    #: the snapshots in ``args``/``kwargs``. Never serialized.
    raw_args: tuple[Any, ...] = field(default=(), repr=False, compare=False)
    raw_kwargs: dict[str, Any] = field(default_factory=dict, repr=False, compare=False)
    #: Exact, immutable copies of the arguments taken when the call started, used
    #: by ``assert_called_with``. Unlike ``args``/``kwargs`` (a report snapshot that
    #: shortens bytes and long reprs), they keep types and full contents. Values
    #: that can't be copied exactly are opaque and never compare equal. Never
    #: serialized.
    exact_args: tuple[Any, ...] = field(default=(), repr=False, compare=False)
    exact_kwargs: dict[str, Any] = field(default_factory=dict, repr=False, compare=False)
    #: The tool's signature, when known, so positional and keyword forms of the
    #: same argument match. Never serialized.
    signature: inspect.Signature | None = field(default=None, repr=False, compare=False)
    #: The tool-call ID LangChain passed to the tool run (``BaseTool.run(tool_call_id=)``),
    #: when the call answered one: which of the model's tool calls this execution was.
    #: Internal, never serialized.
    _tool_call_id: str | None = field(default=None, repr=False, compare=False)
    #: What the scenario did to this call, when injected: ``"raise"``, ``"return"``,
    #: ``"delay"`` or ``"change"``. A delayed call runs the real tool, so its outcome is
    #: the tool's own.
    #: Internal, never serialized.
    _fault_kind: str | None = field(default=None, repr=False, compare=False)

    def __repr__(self) -> str:
        # Metadata only: arguments, results and messages stay out of tracebacks and
        # logs. Read the fields (or to_dict()) for them.
        timing = f", {self.duration_ms:.1f} ms" if self.duration_ms is not None else ""
        return (
            f"CallRecord(#{self.index} {self.tool!r}, {self.outcome or self.status}"
            f"{', injected' if self.injected else ''}{timing})"
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            f.name: getattr(self, f.name)
            for f in dataclasses.fields(self)
            if f.name not in _UNSERIALIZED_CALL_FIELDS
        }


def _snapshot(c: CallRecord) -> CallRecord:
    """A copy whose argument snapshots are independent, so editing a result can't
    rewrite the probe's evidence. The live objects (raw_args/raw_kwargs) are the
    caller's and are deliberately not copied."""
    return dataclasses.replace(c, args=copy.deepcopy(c.args), kwargs=copy.deepcopy(c.kwargs))


@dataclass
class ScenarioEvidence:
    """Whether one scenario rule actually fired."""

    rule_id: int
    tool: str
    description: str
    required: bool
    planned: int | None
    injected: int
    tool_calls: int
    boundary_reached: bool
    status: str  # "exercised" | "partially_exercised" | "not_exercised"
    #: Why a data fault such as ``drops()`` left the output of a call as it was.
    not_injected: list[str] = field(default_factory=list)


@dataclass
class AssertionRecord:
    name: str
    status: str  # "pass" | "fail" | "unassessed" | "error"
    message: str
    required: bool = True


@dataclass
class GateReport:
    passed: bool
    failures: list[str]
    scenarios_exercised: int
    scenarios_required: int
    assertions_passed: int
    assertions_required: int

    def __str__(self) -> str:
        head = "PASSED" if self.passed else "FAILED"
        lines = [
            f"AgentProbe gate {head}: scenarios "
            f"{self.scenarios_exercised}/{self.scenarios_required} required exercised, "
            f"assertions {self.assertions_passed}/{self.assertions_required} required passed"
        ]
        lines += [f"  - {f}" for f in self.failures]
        return "\n".join(lines)
