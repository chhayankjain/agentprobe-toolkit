"""LangChain passes a tool its callbacks and config next to the model's arguments. They
aren't the call's arguments, so the record leaves them out. (No postponed annotations here:
LangChain reads the parameters' types.)"""

import pytest

pytest.importorskip("langchain_core")

from langchain_core.callbacks import Callbacks  # noqa: E402
from langchain_core.runnables import RunnableConfig  # noqa: E402
from langchain_core.tools import tool  # noqa: E402

from agentprobe.testing import probe  # noqa: E402

GOT: dict = {}


@tool
def lookup(x: int, config: RunnableConfig, callbacks: Callbacks) -> str:
    """Look up."""
    GOT.update(config=config, callbacks=callbacks)
    return "ok"


def test_langchain_plumbing_is_not_logged():
    with probe(enforce=False) as p:
        assert p.wrap(lookup).invoke({"x": 1}, config={"tags": ["a"]}) == "ok"
    assert GOT["config"] and GOT["callbacks"] is not None  # they did reach the tool
    assert p.calls[0].kwargs == {"x": 1} == p.calls[0].raw_kwargs
