"""Every exception AgentProbe raises about the test or the harness is an
``AgentProbeError``; the faults it injects are not."""

from __future__ import annotations

import importlib
import inspect
import pkgutil

import pytest

import agentprobe
from agentprobe.errors import AgentProbeError, HarnessLimitation, ProbeError
from agentprobe.faults import ToolCallError, ToolCallTimeout
from agentprobe.probe import ProbeGateError
from agentprobe.scripted_model import ModelCallRejected, ScriptExhausted

# Exceptions that simulate failures for the agent to handle. They stand in for
# real errors, so they must not share a base class with AgentProbe's own errors.
# NetworkBlocked: what the app sees when `agentprobe sweep` blocks a connection, an OSError
# like a refused connection, so the app's own handling runs.
INJECTED_BASES = ("ToolCallError", "OrchestrationError", "ContextError", "NetworkBlocked")


def _agentprobe_exceptions() -> list[type[BaseException]]:
    found: dict[str, type[BaseException]] = {}
    for info in pkgutil.walk_packages(agentprobe.__path__, "agentprobe."):
        try:
            module = importlib.import_module(info.name)
        except ImportError:  # an optional extra isn't installed
            continue
        for _, obj in inspect.getmembers(module, inspect.isclass):
            if (
                issubclass(obj, BaseException)
                and obj.__module__ == module.__name__
                and not obj.__name__.startswith("_")
            ):
                found[f"{obj.__module__}.{obj.__qualname__}"] = obj
    return list(found.values())


def _is_injected(cls: type[BaseException]) -> bool:
    return any(base.__name__ in INJECTED_BASES for base in cls.__mro__)


def test_every_agentprobe_exception_is_classified() -> None:
    classes = _agentprobe_exceptions()
    assert len(classes) >= 10, "the module walk found too few exceptions"
    unclassified = [
        f"{c.__module__}.{c.__qualname__}"
        for c in classes
        if not issubclass(c, AgentProbeError) and not _is_injected(c)
    ]
    assert not unclassified, (
        "subclass AgentProbeError, or add the injected-fault base to INJECTED_BASES: "
        f"{unclassified}"
    )


def test_injected_faults_are_not_agentprobe_errors() -> None:
    injected = [c for c in _agentprobe_exceptions() if _is_injected(c)]
    assert ToolCallTimeout in injected
    assert not [c for c in injected if issubclass(c, AgentProbeError)]


@pytest.mark.parametrize(
    "cls", [ProbeError, ProbeGateError, ModelCallRejected, ScriptExhausted, HarnessLimitation]
)
def test_caught_by_the_base_class(cls: type[Exception]) -> None:
    assert issubclass(cls, AgentProbeError)


def test_gate_error_is_still_an_assertion_error() -> None:
    """Test runners report it as a failure, not an error."""
    with pytest.raises(AssertionError):
        raise ProbeGateError("gate failed")


def test_gate_failure_caught_by_the_base_class() -> None:
    from agentprobe.testing import probe

    def agent(question: str) -> str:
        return "no tools used"

    with pytest.raises(AgentProbeError) as info:
        with probe() as p:
            p.wrap({"lookup": lambda q: q})
            p.on("lookup").fail_first(1)
            p.run(agent, "hello")
    assert isinstance(info.value, ProbeGateError)


def test_exported_everywhere() -> None:
    import agentprobe.testing

    assert agentprobe.AgentProbeError is AgentProbeError
    assert agentprobe.testing.AgentProbeError is AgentProbeError
    assert not issubclass(ToolCallError, AgentProbeError)
