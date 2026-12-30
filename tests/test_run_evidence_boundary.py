"""Results own disjoint ranges of the probe's evidence."""

from threading import Event, Thread
from unittest.mock import patch

import pytest

from agentprobe.testing import probe


@pytest.mark.parametrize("use_async", [False, True])
async def test_call_arriving_during_result_assembly_belongs_to_next_result(use_async):
    with probe() as p:
        ready, done = Event(), Event()
        tool = p.wrap({"lookup": lambda: "ok"})["lookup"]
        original = p._model_problems

        def record():
            if ready.wait(5):
                tool()
                done.set()

        def pause():
            ready.set()
            assert done.wait(5)
            return original()

        worker = Thread(target=record)
        worker.start()
        try:
            with patch.object(p, "_model_problems", pause):
                first = await p.arun(lambda: "one") if use_async else p.run(lambda: "one")
        finally:
            ready.set()
            worker.join(5)
        second = await p.arun(lambda: "two") if use_async else p.run(lambda: "two")
        assert len(p.calls) == 1
        assert not first.calls
        assert [c.tool for c in second.calls] == ["lookup"]


def test_snapshot_only_copies_new_calls(monkeypatch):
    import agentprobe.probe as implementation

    copies = []
    snapshot = implementation._snapshot

    def counted(call):
        copies.append(call.tool)
        return snapshot(call)

    monkeypatch.setattr(implementation, "_snapshot", counted)
    with probe() as p:
        tool = p.wrap({"lookup": lambda x: x})["lookup"]
        for i in range(20):
            assert len(p.run(tool, str(i)).calls) == 1
        assert copies == ["lookup"] * 20
        assert len(p.calls) == 20
