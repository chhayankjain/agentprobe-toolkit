"""Clearer error when a swept agent needs Python's main thread (#356, step 1)."""

from __future__ import annotations

import asyncio
import signal
import sys

import pytest

from agentprobe.errors import ProbeError
from agentprobe.sweep import sweep


def test_signal_in_worker_thread_reports_main_thread_requirement() -> None:
    def agent(question: str) -> str:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        return question

    with pytest.raises(ProbeError) as exc_info:
        sweep(agent, "Where is order 42?")

    message = str(exc_info.value)
    assert "signal only works in main thread" in message
    assert "worker thread" in message
    assert "main thread" in message
    assert "Check that TARGET" not in message


def test_async_signal_in_worker_thread_reports_main_thread_requirement() -> None:
    async def agent(question: str) -> str:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        return question

    with pytest.raises(ProbeError) as exc_info:
        sweep(agent, "Where is order 42?")

    message = str(exc_info.value)
    assert "worker thread" in message
    assert "main thread" in message


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="asyncio add_signal_handler is not implemented on Windows",
)
def test_async_add_signal_handler_reports_main_thread_requirement() -> None:
    async def agent(question: str) -> str:
        asyncio.get_running_loop().add_signal_handler(signal.SIGTERM, lambda: None)
        return question

    with pytest.raises(ProbeError) as exc_info:
        sweep(agent, "Where is order 42?")

    message = str(exc_info.value)
    assert "only works in main thread" in message
    assert "worker thread" in message
    assert "main thread" in message
    assert "Check that TARGET" not in message


def test_runtime_error_main_thread_message_is_explained() -> None:
    def agent(question: str) -> str:
        raise RuntimeError("set_wakeup_fd only works in main thread of the main interpreter")

    with pytest.raises(ProbeError) as exc_info:
        sweep(agent, "Where is order 42?")

    message = str(exc_info.value)
    assert "set_wakeup_fd only works in main thread" in message
    assert "worker thread" in message
    assert "main thread" in message
    assert "Check that TARGET" not in message


def test_unprintable_value_error_still_raises_probe_error() -> None:
    class UnprintableValueError(ValueError):
        def __str__(self) -> str:
            raise RuntimeError("cannot format exception")

    def agent(question: str) -> str:
        raise UnprintableValueError("bad input")

    with pytest.raises(ProbeError, match="Check that TARGET") as exc_info:
        sweep(agent, "Where is order 42?")

    assert "worker thread" not in str(exc_info.value)


def test_other_value_error_keeps_existing_message() -> None:
    def agent(question: str) -> str:
        raise ValueError("bad input")

    with pytest.raises(ProbeError, match="Check that TARGET") as exc_info:
        sweep(agent, "Where is order 42?")

    assert "worker thread" not in str(exc_info.value)
