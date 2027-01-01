"""The user stops a request while a tool runs, then asks something else."""

from __future__ import annotations

import asyncio
import contextvars
import functools
import inspect
from collections.abc import AsyncIterator, Callable, Iterator
from typing import Any

from agentprobe._stream import aconsume
from agentprobe._sweep.judge import _exc, _kept_detail, _result, _when_asked
from agentprobe._sweep.policy import _Policy
from agentprobe._sweep.report import ScenarioResult, SweepReport
from agentprobe._sweep.runner import _Run, _runs_async
from agentprobe._threads import start_daemon

_NAME = "the user stops the request while a tool runs"
_FAULT = "is stopped while running"

_END = object()


async def _in_steps(stream: Iterator[Any]) -> AsyncIterator[Any]:
    """A sync stream read one item at a time in a thread, as web frameworks do: when the
    request is cancelled, the step that is running ends and no other one starts. Every step
    runs in the same context, so what the stream sets in one is there in the next."""
    ctx = contextvars.copy_context()
    while True:
        step = asyncio.wrap_future(start_daemon(functools.partial(ctx.run, next, stream, _END)))
        # Read the outcome even if the request is gone, so asyncio doesn't log the exception.
        step.add_done_callback(lambda done: done.cancelled() or done.exception())
        item = await asyncio.shield(step)
        if item is _END:
            return
        yield item


async def run_and_stop(p: Any, policy: _Policy, agent: Callable[[], Any]) -> Any:
    """Run *agent* and cancel it once the scenario's tool is running, which is what a stop
    button, a closed connection and Ctrl-C do to an async app. Without a running tool,
    nothing is stopped and the agent's own result or exception is returned."""

    def running() -> bool:
        return any(c.injected and c.status == "pending" for c in list(p._calls))

    async def request() -> Any:
        result = agent()
        while inspect.isawaitable(result):
            result = await result
        if inspect.isgenerator(result):
            result = _in_steps(result)
        return await aconsume(result) if inspect.isasyncgen(result) else result

    before = asyncio.all_tasks()
    task = asyncio.ensure_future(request())
    # Read the outcome whenever it comes, also after this turn's deadline, so asyncio doesn't
    # log the exception: nobody waits for the reply of a stopped request.
    task.add_done_callback(lambda done: done.cancelled() or done.exception())
    try:
        while not task.done() and not running():
            await asyncio.wait({task}, timeout=0.005)
        if task.done():
            return task.result()
        policy.stopped = True
        task.cancel()
        await asyncio.wait({task})
        # A tool in a thread, or a task the app shields, goes on after the request. A person
        # takes longer than that to ask again, so the next question comes after it.
        while running():
            await asyncio.sleep(0.005)
        if left := asyncio.all_tasks() - before - {task}:
            await asyncio.wait(left, timeout=policy.stop_wait / 2)
    finally:
        task.cancel()  # the turn's own deadline: does nothing to a finished task
    return None


def _stopped_scenario(
    report: SweepReport,
    execute: Callable[..., _Run],
    policy: Callable[..., _Policy],
    agent: Callable[..., Any],
    usable: list[str],
    args_for: Callable[[str], dict[str, Any]],
    has_session: bool,
    requested: bool,
    timeout: float,
) -> None:
    """The next question in the session must work: the model's tool call may be saved without
    a result, and a provider then refuses every later request in the conversation."""
    tool = usable[0] if usable else None

    def not_run(detail: str) -> None:
        if not requested:
            return  # most sync apps: a row about what can't happen to them is noise
        report.results.append(
            ScenarioResult(_NAME, "n/a", detail, kind="stopped_request", tool=tool, fault=_FAULT)
        )

    if tool is None:
        return not_run("no tool the sweep can call")
    if not has_session:
        return not_run(
            "needs a second question in the same session: the agent takes no session ID the "
            "sweep knows (name its parameter with session=), or followup=False"
        )
    if not _runs_async(agent):
        return not_run("the agent isn't async, so its request can't be cancelled while a tool runs")
    pol = policy("stopped", [(tool, args_for(tool))])
    # Well within the turn's deadline, or the sweep's own delay would look like a hang.
    pol.stop_wait = min(1.0, timeout / 4)
    run = execute(
        pol, _when_asked(pol, lambda p: p.on(tool).slow(ms=pol.stop_wait * 1000, times=1))
    )
    if pol.stopped:
        status = "untested" if run.followup_kept else "pass"
        detail = "the request was stopped while the tool ran"
    elif run.kept:
        status, detail = "untested", _kept_detail(run.kept)
    elif any(c.injected for c in run.first.calls):
        return not_run(
            "the request can't be cancelled while the tool runs: the app's event loop waits "
            "for the tool to return"
        )
    else:
        status, detail = "untested", "the model's call never ran, so there was nothing to stop"
    result = _result(
        _NAME, run, kind="stopped_request", status=status, detail=detail, tool=tool, fault=_FAULT
    )
    if pol.stopped and run.followup is not None:
        # This row judges the next question: its reply, and the exception that ended it.
        result.answer = getattr(run.followup, "answer", None)
        result.error = _exc(run.followup)
        if result.status == "pass":
            result.detail = "the next question was answered"
    report.results.append(result)
