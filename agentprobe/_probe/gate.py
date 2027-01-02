"""The gate: whether every required scenario ran and every required check passed."""

from __future__ import annotations

from collections.abc import Sequence

from agentprobe._probe.records import AssertionRecord, CallRecord, GateReport, ScenarioEvidence


def _gate(
    scenarios: list[ScenarioEvidence],
    assertions: list[AssertionRecord],
    known_tools: list[str],
    calls: list[CallRecord],
    model_problems: Sequence[str] = (),
) -> GateReport:
    failures: list[str] = list(model_problems)
    for c in calls:
        if c.unsupported and not c.after_probe_end:
            failures.append(f"call {c.index} to {c.tool!r} {c.unsupported}")
    req_s = [s for s in scenarios if s.required]
    for s in req_s:
        if s.status != "exercised":
            failures.append(_scenario_problem(s, known_tools, calls))
    req_a = [a for a in assertions if a.required]
    for a in req_a:
        if a.status != "pass":
            failures.append(f"assertion {a.name!r} is {a.status}: {a.message}")
    return GateReport(
        passed=not failures,
        failures=failures,
        scenarios_exercised=sum(1 for s in req_s if s.status == "exercised"),
        scenarios_required=len(req_s),
        assertions_passed=sum(1 for a in req_a if a.status == "pass"),
        assertions_required=len(req_a),
    )


def _scenario_problem(s: ScenarioEvidence, known_tools: list[str], calls: list[CallRecord]) -> str:
    if s.tool not in known_tools:
        return (
            f"scenario {s.description!r} not exercised: no wrapped tool is named {s.tool!r} "
            f"(wrapped: {', '.join(known_tools) or 'none'})"
        )
    if not s.boundary_reached:
        called = sorted({c.tool for c in calls if not c.after_probe_end})
        return (
            f"scenario {s.description!r} not exercised: the agent never called {s.tool!r} "
            f"(tools called: {', '.join(called) or 'none'}). It may have bypassed the tool "
            "or used a cached answer."
        )
    planned = "?" if s.planned is None else s.planned
    return (
        f"scenario {s.description!r} {s.status.replace('_', ' ')}: "
        f"{s.injected} of {planned} faults fired across {s.tool_calls} call(s)"
        + (f" ({'; '.join(s.not_injected)})" if s.not_injected else "")
    )
