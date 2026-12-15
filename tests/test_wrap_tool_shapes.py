"""Wrapping LangChain tools of unusual shapes: content-and-artifact tools, and tools whose
function is a pydantic class."""

from __future__ import annotations

import pytest

pytest.importorskip("langchain_core")

from langchain_core.tools import StructuredTool, tool  # noqa: E402
from pydantic import BaseModel  # noqa: E402

from agentprobe.testing import probe  # noqa: E402


def _artifact_tool():
    def lookup(query: str):
        return f"content for {query}", {"raw": query}

    return StructuredTool.from_function(
        lookup, name="lookup", description="Look up.", response_format="content_and_artifact"
    )


def test_returns_on_a_content_and_artifact_tool_is_delivered_as_a_pair():
    messages: list = []
    with probe() as p:
        wrapped = p.wrap(_artifact_tool())
        p.on("lookup").returns("canned")
        result = p.run(
            lambda: messages.append(
                wrapped.invoke(
                    {"type": "tool_call", "name": "lookup", "args": {"query": "x"}, "id": "c1"}
                )
            )
        )
    result.assert_no_crash()
    assert messages[0].content == "canned"
    assert messages[0].artifact is None


def test_a_real_content_and_artifact_result_is_unchanged():
    messages: list = []
    with probe() as p:
        wrapped = p.wrap(_artifact_tool())
        result = p.run(
            lambda: messages.append(
                wrapped.invoke(
                    {"type": "tool_call", "name": "lookup", "args": {"query": "x"}, "id": "c1"}
                )
            )
        )
    result.assert_no_crash()
    assert messages[0].content == "content for x"
    assert messages[0].artifact == {"raw": "x"}


def test_a_tool_whose_function_is_a_pydantic_class_can_be_wrapped():
    # @tool on a pydantic model (a "Question"/"Done" tool): copying the class's __dict__
    # onto the wrapper used to break LangChain's inspect.signature() call.
    @tool
    class Question(BaseModel):
        """Ask the user a question."""

        content: str

    with probe() as p:
        wrapped = p.wrap(Question)
        result = p.run(lambda: wrapped.invoke({"content": "Which day works?"}))
    result.assert_no_crash()
    assert [c.tool for c in result.calls] == ["Question"]
