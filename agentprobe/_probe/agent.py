"""Calls the agent under test, sync or async."""

from __future__ import annotations

import asyncio
import inspect
import warnings
from collections.abc import Callable
from typing import Any

from agentprobe._stream import aconsume, consume
from agentprobe.errors import ProbeError


class _NoInput:
    """The default for ``run``/``arun``'s *input*: no input was given.

    Distinct from ``None``, which is passed to the agent like any other input.
    """

    _instance: _NoInput | None = None

    def __new__(cls) -> _NoInput:
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __repr__(self) -> str:
        return "<no input>"

    def __reduce__(self) -> str:
        return "_NO_INPUT"


_NO_INPUT: Any = _NoInput()


def _agent_call_args(
    call: Callable[..., Any], input: Any, args: tuple[Any, ...], kwargs: dict[str, Any]
) -> tuple[Any, ...]:
    """The positional arguments for one agent call.

    An omitted *input* adds nothing; any given input, ``None`` included, is the
    first argument. One compatibility case remains from before 1.8, when an
    explicit ``None`` was dropped: if the signature proves that the call can't
    bind with ``None`` but can bind without it (a zero-argument agent called as
    ``p.run(agent, None)``), ``None`` is still dropped, with a
    ``DeprecationWarning``. If the signature can't be inspected, ``None`` is
    passed. The agent is never called to find out.
    """
    if input is _NO_INPUT:
        return args
    if input is None:
        try:
            sig = inspect.signature(call)
        except (TypeError, ValueError):
            return (None, *args)
        try:
            sig.bind(None, *args, **kwargs)
        except TypeError:
            try:
                sig.bind(*args, **kwargs)
            except TypeError:
                pass  # binds neither way: pass None and let the call report it
            else:
                warnings.warn(
                    "run()/arun() was given input=None for an agent that takes no input; "
                    "None is dropped for now, but from 2.0 it will be passed to the agent. "
                    "Omit the input instead: p.run(agent)",
                    DeprecationWarning,
                    stacklevel=3,  # the p.run(...) call (from arun, the awaiting task)
                )
                return args
    return (input, *args)


async def _await(aw: Any) -> Any:
    return await aw


async def _await_and_read(aw: Any) -> Any:
    """Await *aw* (and what it returns, while that's awaitable), and read a stream it
    returns, so a coroutine's streamed answer is read like any other."""
    result = aw
    while inspect.isawaitable(result):
        result = await result
    if inspect.isasyncgen(result):
        return await aconsume(result)
    if inspect.isgenerator(result):
        return consume(result)
    return result


def _retrieve_quietly(task: asyncio.Future[Any]) -> None:
    """Consume a straggling task's outcome so asyncio doesn't log it as unhandled."""
    if not task.cancelled():
        task.exception()


def _loop_running() -> bool:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return False
    return True


def _is_async_callable(fn: Any) -> bool:
    if inspect.iscoroutinefunction(fn):
        return True
    dunder_call = getattr(fn, "__call__", None)  # noqa: B004 - objects with async __call__
    return dunder_call is not None and inspect.iscoroutinefunction(dunder_call)


def _agent_callable(agent: Any, *, prefer_async: bool) -> Callable[..., Any]:
    if prefer_async and hasattr(agent, "ainvoke"):
        return agent.ainvoke  # type: ignore[no-any-return]
    if hasattr(agent, "invoke"):
        return agent.invoke  # type: ignore[no-any-return]
    if hasattr(agent, "ainvoke"):
        return agent.ainvoke  # type: ignore[no-any-return]
    if callable(agent):
        return agent  # type: ignore[no-any-return]
    raise ProbeError(f"{type(agent).__name__} is not callable and has no invoke()")
