"""One declared scenario: which calls it applies to, what it does, and the evidence
that it ran."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from agentprobe._probe.records import ScenarioEvidence


def _first_calls(n: int) -> str:
    return f"the first {n} call{'s' if n > 1 else ''}"


@dataclass
class _Action:
    kind: str  # "raise" | "delay" | "return" | "change"
    exc: BaseException | None = None
    seconds: float = 0.0
    value: Any = None
    change: Callable[[Any], Any] | None = None  # the tool's output -> a changed copy
    # Set when a rule applies the action: which scenario (its rule_id, as in the
    # report) and which of its injections this is. Payload-free, for tracing.
    rule_id: int | None = None
    injection: int = 0


@dataclass
class _Rule:
    rule_id: int
    tool: str
    description: str
    required: bool
    planned: int | None  # faults the rule intends to apply; None = open-ended
    decide: Callable[[int], _Action | None]  # nth call offered to this rule -> action
    consumes_every_call: bool  # True if no later rule for this tool can ever be reached
    injected: int = 0
    offered: int = 0  # calls that reached this rule (not consumed by earlier rules)
    # Why a data fault left calls as they were: each reason once (a dict keeps the order).
    unchanged: dict[str, None] = field(default_factory=dict)


def _evidence(rule: _Rule, calls_to_tool: int) -> ScenarioEvidence:
    if rule.planned is None:
        status = "exercised" if rule.injected >= 1 else "not_exercised"
    elif rule.injected >= rule.planned:
        status = "exercised"
    elif rule.injected > 0:
        status = "partially_exercised"
    else:
        status = "not_exercised"
    return ScenarioEvidence(
        rule_id=rule.rule_id,
        tool=rule.tool,
        description=rule.description,
        required=rule.required,
        planned=rule.planned,
        injected=rule.injected,
        tool_calls=calls_to_tool,
        boundary_reached=calls_to_tool > 0,
        status=status,
        not_injected=list(rule.unchanged),
    )
