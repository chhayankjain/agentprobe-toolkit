"""The interceptor's safety promises: stubbed tools never run, and work that outlives
its block never reaches a real model or tool."""

from __future__ import annotations

import asyncio
import concurrent.futures
import threading
import time

import pytest

pytest.importorskip("langgraph")

from langchain_core.language_models.chat_models import BaseChatModel  # noqa: E402
from langchain_core.messages import AIMessage  # noqa: E402
from langchain_core.outputs import ChatGeneration, ChatResult  # noqa: E402
from langchain_core.tools import StructuredTool, tool  # noqa: E402

from agentprobe import _intercept  # noqa: E402
from agentprobe.testing import probe, script  # noqa: E402

REAL: list[str] = []


class LocalProvider(BaseChatModel):
    """A stand-in provider: records whenever its real implementation runs."""

    @property
    def _llm_type(self) -> str:
        return "local-provider"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        REAL.append(f"provider in {threading.current_thread().name}")
        return ChatResult(generations=[ChatGeneration(message=AIMessage("real answer"))])


@tool
def pay(order_id: str) -> str:
    """Pay an order."""
    REAL.append(f"pay {order_id}")
    return "paid"


@pytest.fixture(autouse=True)
def _clean():
    REAL.clear()
    yield
    _wait_until_settled()
    _intercept._prune()
    assert not _intercept.installed(), "a test left work running past its intercept block"


def _wait_until_settled(limit: float = 3.0) -> None:
    deadline = time.monotonic() + limit
    while time.monotonic() < deadline:
        if all(s.settled() for s in _intercept._STATE.lingering):
            return
        time.sleep(0.01)


def _outcome(call) -> str:
    try:
        call()
    except _intercept.InterceptClosedError:
        return "refused"
    return "reached the provider"


async def _aoutcome(awaitable) -> str:
    try:
        await awaitable
    except _intercept.InterceptClosedError:
        return "refused"
    return "reached the provider"


def test_stub_mode_covers_a_direct_call_to_the_tools_function():
    with probe(enforce=False) as p:
        with p.intercept(p.model(script.reply("ok")), tools="stub", stub_result="stubbed"):
            result = p.run(lambda: pay.func(order_id="42"))
    assert REAL == []
    assert result.answer == "stubbed"
    assert [c.tool for c in result.calls] == ["pay"]


def test_stub_mode_covers_a_tool_created_inside_the_block():
    def make_and_call():
        def charge(amount: int) -> str:
            REAL.append(f"charge {amount}")
            return "charged"

        t = StructuredTool.from_function(charge, name="charge", description="Charge.")
        return t.func(amount=5)

    with probe(enforce=False) as p:
        with p.intercept(None, tools="stub", stub_result="stubbed"):
            result = p.run(make_and_call)
    assert REAL == [] and result.answer == "stubbed"


def test_tools_are_back_to_normal_after_the_block():
    with probe(enforce=False) as p:
        with p.intercept(None, tools="stub"):
            pass
    assert pay.func(order_id="7") == "paid"
    assert REAL == ["pay 7"]
    assert not _intercept.installed()


def test_a_run_that_outlives_its_block_cannot_reach_the_provider():
    def slow_agent(question):
        time.sleep(0.3)  # still asleep when the block ends
        return LocalProvider().invoke(question).content

    with probe(enforce=False) as p:
        with p.intercept(p.model(script.reply("scripted"))):
            result = p.run(slow_agent, "hi", timeout=0.05)
    assert result.still_running
    assert _intercept.installed()  # kept, so the straggler's call can be refused
    # Everyone else gets the original behaviour meanwhile.
    assert LocalProvider().invoke("from the test").content == "real answer"
    time.sleep(0.6)  # the straggler wakes up, calls the model, and is refused
    _intercept._prune()
    assert REAL == [f"provider in {threading.current_thread().name}"]  # only the test's own call
    assert not _intercept.installed()  # restored once the straggler finished


def test_a_thread_started_during_the_block_is_refused_after_it():
    started = threading.Event()

    def agent(question):
        def later():
            started.wait(1)
            time.sleep(0.2)
            try:
                LocalProvider().invoke("from the agent's own thread")
            except _intercept.InterceptClosedError:
                REAL.append("refused")

        threading.Thread(target=later, daemon=True).start()
        time.sleep(1)  # keep the run alive past the deadline
        return "done"

    with probe(enforce=False) as p:
        with p.intercept(p.model(script.reply("scripted"))):
            p.run(agent, "hi", timeout=0.05)
    started.set()
    time.sleep(1.3)
    assert REAL == ["refused"]


class _Hostile:
    """Like SQLAlchemy's class registry: attribute lookups raise something odd."""

    def __getattr__(self, name):
        raise NameError(f"no mapped class named {name!r}")


_KEEP = _Hostile()


def test_the_tool_scan_ignores_objects_that_raise_on_attribute_lookup():
    with probe(enforce=False) as p:
        with p.intercept(None, tools="stub", stub_result="stubbed"):
            result = p.run(lambda: pay.func(order_id="1"))
    assert result.answer == "stubbed" and REAL == []


# ---- work the agent leaves running after it returns -------------------------------------


def test_a_child_thread_that_outlives_its_finished_parent_is_refused():
    """The agent returns normally; the thread it started calls the model after the block."""
    release, outcome, children = threading.Event(), [], []

    def agent(question):
        def child():
            release.wait(5)
            outcome.append(_outcome(lambda: LocalProvider().invoke("from the child")))

        children.append(threading.Thread(target=child, daemon=True))
        children[0].start()
        return "done"  # the parent finishes before its child calls the model

    with probe(enforce=False) as p:
        with p.intercept(p.model(script.reply("scripted"))):
            result = p.run(agent, "hi")
    assert result.answer == "done" and not result.still_running
    assert _intercept.installed()  # kept for the child
    release.set()
    children[0].join(5)
    assert outcome == ["refused"]
    assert REAL == []
    assert not _intercept.installed()  # restored as soon as the child finished
    assert LocalProvider().invoke("ordinary").content == "real answer"


def test_a_thread_started_by_leftover_work_after_the_block_is_refused():
    release, outcome, threads = threading.Event(), [], []

    def agent(question):
        def child():
            release.wait(5)

            def grandchild():
                time.sleep(0.05)  # calls the model after its parent has finished
                outcome.append(_outcome(lambda: LocalProvider().invoke("late")))

            threads.append(threading.Thread(target=grandchild, daemon=True))
            threads[-1].start()

        threads.append(threading.Thread(target=child, daemon=True))
        threads[0].start()
        return "done"

    with probe(enforce=False) as p:
        with p.intercept(p.model(script.reply("scripted"))):
            p.run(agent, "hi")
    release.set()
    threads[0].join(5)
    threads[1].join(5)
    assert outcome == ["refused"] and REAL == []
    assert not _intercept.installed()


def test_a_pool_job_that_outlives_the_block_is_refused_and_the_pool_stays_usable():
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    pool.submit(lambda: None).result()  # the pool's worker exists before the block
    release, jobs = threading.Event(), []

    def agent(question):
        def job():
            release.wait(5)
            return _outcome(lambda: LocalProvider().invoke("from the job"))

        jobs.append(pool.submit(job))
        return "done"

    with probe(enforce=False) as p:
        with p.intercept(p.model(script.reply("scripted"))):
            p.run(agent, "hi")
    assert _intercept.installed()
    release.set()
    assert jobs[0].result(5) == "refused" and REAL == []
    # The same worker thread, given unrelated work afterwards, runs the real code.
    later = pool.submit(lambda: LocalProvider().invoke("later").content)
    assert later.result(5) == "real answer"
    pool.shutdown()


def test_a_task_that_outlives_its_finished_parent_is_refused():
    async def main() -> list[str]:
        release, outcome, tasks = asyncio.Event(), [], []

        async def agent(question):
            async def later():
                await release.wait()

                async def last():  # started by leftover work, after the block
                    await asyncio.sleep(0.01)
                    outcome.append(await _aoutcome(LocalProvider().ainvoke("last")))

                tasks.append(asyncio.create_task(last()))
                outcome.append(await _aoutcome(LocalProvider().ainvoke("from the task")))

            tasks.append(asyncio.create_task(later()))
            return "done"  # the parent finishes before its task calls the model

        with probe(enforce=False) as p:
            with p.intercept(p.model(script.reply("scripted"))):
                result = await p.arun(agent, "hi")
        assert result.answer == "done"
        assert _intercept.installed()  # kept for the task
        release.set()
        await tasks[0]
        await tasks[1]
        assert not _intercept.installed()  # restored when the last task finished
        return outcome

    assert asyncio.run(main()) == ["refused", "refused"]
    assert REAL == []


def test_a_tool_made_by_leftover_work_is_refused_too():
    release, outcome, children = threading.Event(), [], []

    def agent(question):
        def child():
            release.wait(5)

            def charge(amount: int) -> str:
                REAL.append(f"charge {amount}")
                return "charged"

            made = StructuredTool.from_function(charge, name="charge", description="Charge.")
            outcome.append(_outcome(lambda: made.func(amount=5)))

        children.append(threading.Thread(target=child, daemon=True))
        children[0].start()
        return "done"

    with probe(enforce=False) as p:
        with p.intercept(None, tools="stub"):
            p.run(agent, "hi")
    release.set()
    children[0].join(5)
    assert outcome == ["refused"] and REAL == []


# ---- cleanup that happens in the middle of a call -----------------------------------------


def _leave_finished_leftover_work() -> None:
    """A run outlives its block, then finishes without calling anything."""

    def slow(question):
        time.sleep(0.1)
        return "late"

    with probe(enforce=False) as p:
        with p.intercept(p.model(script.reply("scripted"))):
            result = p.run(slow, "hi", timeout=0.01)
    assert result.still_running
    _wait_until_settled()


async def _text(stream) -> str:
    return "".join([chunk.content async for chunk in stream])


@pytest.mark.parametrize(
    ("path", "call", "expected"),
    [
        ("invoke", lambda: LocalProvider().invoke("x").content, "real answer"),
        ("ainvoke", lambda: asyncio.run(LocalProvider().ainvoke("x")).content, "real answer"),
        ("stream", lambda: "".join(c.content for c in LocalProvider().stream("x")), "real answer"),
        ("astream", lambda: asyncio.run(_text(LocalProvider().astream("x"))), "real answer"),
        ("tool", lambda: pay.invoke({"order_id": "7"}), "paid"),
        ("async tool", lambda: asyncio.run(pay.ainvoke({"order_id": "7"})), "paid"),
    ],
)
def test_the_call_that_cleans_up_still_reaches_the_original(monkeypatch, path, call, expected):
    """With nothing cleaning up when the work finishes, the next ordinary call does it:
    the patches come off in the middle of that call, which must still complete."""
    monkeypatch.setattr(_intercept, "_settle", lambda _=None: None, raising=False)
    _leave_finished_leftover_work()
    assert _intercept.installed()  # nobody has cleaned up yet
    assert call() == expected
    assert not _intercept.installed()
