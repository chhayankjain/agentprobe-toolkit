"""Exceptions AgentProbe raises about the test or the harness, not the agent.

Every one of them subclasses :class:`AgentProbeError`, so ``except AgentProbeError``
catches them all. The faults AgentProbe *injects* (:class:`~agentprobe.faults.ToolCallError`
and its subclasses) deliberately don't: they stand in for real tool failures, so
they must look like those to the agent.

Benchmark trials that end in a :class:`HarnessLimitation` are recorded with
``status="harness_error"`` and excluded from every reliability metric, because
they say nothing about how the agent handles faults.
"""

from __future__ import annotations


class AgentProbeError(Exception):
    """Base class for every exception AgentProbe raises to report a problem with
    the test or the harness: API misuse (:class:`ProbeError`), a failed gate
    (``ProbeGateError``), a rejected scripted-model request (``ModelCallRejected``)
    and harness limitations.

    Injected faults (``ToolCallError`` and its subclasses) are not
    ``AgentProbeError``: they simulate the tool failing.
    """


class ProbeError(AgentProbeError):
    """Misuse of the probe API (bad tool, bad scenario, wrong lifecycle).

    Importable from :mod:`agentprobe.testing`; defined here so every module of the
    testing API can raise it without importing the probe.
    """


class HarnessLimitation(AgentProbeError):
    """The harness cannot faithfully run this trial (an adapter limitation)."""


class ParallelToolCallsUnsupported(HarnessLimitation):
    """The model requested several tool calls in one turn, but the adapter can
    execute only one per turn (pyautogen 0.1.14's legacy ``function_call``).

    Running only the first call would silently change tool exposure and
    correctness, so the trial is rejected instead.
    """

    def __init__(self, n_calls: int, names: list[str]) -> None:
        self.n_calls = n_calls
        self.names = names
        super().__init__(
            f"Model requested {n_calls} parallel tool calls ({', '.join(names)}); "
            "the AutoGen adapter executes one tool call per turn"
        )


__all__ = ["AgentProbeError", "HarnessLimitation", "ParallelToolCallsUnsupported", "ProbeError"]
