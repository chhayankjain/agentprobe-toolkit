"""output_tools=: a forced function the user declares an output schema is filled, never run.

Since 1.10.1 the sweep refuses to call a forced function it can't trace to a stub (its real
code could run) and answers in text. pydantic-ai's structured output forces one such function
(``final_result``) on every turn, so without a way to declare it, those agents couldn't be swept.
"""

from __future__ import annotations

import asyncio
import json

import pytest

pytest.importorskip("openai.resources.chat.completions")  # openai>=1

import openai  # noqa: E402

from agentprobe.errors import ProbeError  # noqa: E402
from agentprobe.sweep import sweep  # noqa: E402

client = openai.OpenAI(api_key="sk-dummy", base_url="http://127.0.0.1:9/v1", max_retries=0)
PLAN = {
    "type": "function",
    "function": {
        "name": "final_result",
        "description": "The final response.",
        "parameters": {
            "type": "object",
            "properties": {"action": {"type": "string"}},
            "required": ["action"],
        },
    },
}
SEARCH = {
    "type": "function",
    "function": {
        "name": "web_search",
        "description": "Search the web.",
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        },
    },
}


def web_search(query: str) -> str:
    raise AssertionError("the real tool ran")


TOOLS = {"web_search": web_search}


def chat(question: str) -> str:
    """A planner that forces its output function, then a tool loop."""
    plan = (
        client.chat.completions.create(
            model="m",
            messages=[{"role": "user", "content": question}],
            tools=[PLAN],
            tool_choice="required",
        )
        .choices[0]
        .message
    )
    if not plan.tool_calls:
        return "I could not decide how to handle this request."
    if json.loads(plan.tool_calls[0].function.arguments)["action"] != "use_tools":
        return "Nothing to do."
    messages = [{"role": "user", "content": question}]
    for _ in range(6):
        reply = client.chat.completions.create(model="m", messages=messages, tools=[SEARCH])
        message = reply.choices[0].message
        messages.append(message.model_dump(exclude_none=True))
        if not message.tool_calls:
            return message.content or "Sorry."
        for call in message.tool_calls:
            try:
                result = TOOLS[call.function.name](**json.loads(call.function.arguments))
            except Exception as exc:
                result = f"error: {exc}"
            messages.append({"role": "tool", "tool_call_id": call.id, "content": result})
    return "Stopped."


def test_an_undeclared_forced_function_is_never_called_and_the_report_says_what_to_do():
    report = sweep(chat, "Weather in Austin?", tools_from=[f"{__name__}:TOOLS"], followup=False)
    assert not report.tools
    notes = " ".join(report.notes)
    assert "forced a call to final_result" in notes
    assert "output_tools=['final_result']" in notes
    assert "bind_tools()" not in notes  # not the generic, misleading advice


def test_a_declared_output_tool_is_filled_and_the_tool_scenarios_run():
    report = sweep(
        chat,
        "Weather in Austin?",
        tools_from=[f"{__name__}:TOOLS"],
        followup=False,
        output_tools=["final_result"],
        overrides={"final_result": {"action": "use_tools"}},
    )
    assert report.tools == ["web_search"]
    assert len(report.results) > 5
    assert report.ok, report
    assert not any("had no effect" in n for n in report.notes), report.notes


def test_output_tools_must_be_a_list_of_names():
    with pytest.raises(ProbeError, match="output_tools takes a list of function names"):
        sweep(chat, "q", output_tools="final_result")


def test_pydantic_ai_structured_output_is_swept_with_output_tools():
    pytest.importorskip("pydantic_ai")
    from pydantic import BaseModel
    from pydantic_ai import Agent
    from pydantic_ai.models.openai import OpenAIChatModel
    from pydantic_ai.providers.openai import OpenAIProvider

    class Plan(BaseModel):
        action: str

    def model():
        return OpenAIChatModel("gpt-4o-mini", provider=OpenAIProvider(api_key="sk-dummy"))

    async def run(question: str) -> str:
        plan = (await Agent(model(), output_type=Plan).run(question)).output
        if plan.action != "use_tools":
            return "I could not decide."
        worker = Agent(model())
        worker.tool_plain(name="web_search")(lambda query: TOOLS["web_search"](query=query))
        return (await worker.run(question)).output

    report = sweep(
        lambda q: asyncio.run(run(q)),
        "Weather in Austin?",
        tools_from=[f"{__name__}:TOOLS"],
        followup=False,
        output_tools=["final_result"],
        overrides={"final_result": {"action": "use_tools"}},
    )
    assert report.tools == ["web_search"]
    assert len(report.results) > 5


def test_a_langchain_toolstrategy_schema_can_be_declared():
    """create_agent(response_format=ToolStrategy(S)) binds S as a StructuredTool with no
    function behind it: it's an output schema, not a tool with code."""
    pytest.importorskip("langchain.agents.structured_output")
    pytest.importorskip("langchain_openai")
    from langchain.agents import create_agent
    from langchain.agents.structured_output import ToolStrategy
    from langchain_core.tools import tool
    from langchain_openai import ChatOpenAI
    from pydantic import BaseModel

    class ScopeResult(BaseModel):
        names: list[str]

    @tool
    def read_file(path: str) -> str:
        """Read a file."""
        raise AssertionError("the real tool ran")

    def chat(question: str) -> str:
        agent = create_agent(
            ChatOpenAI(model="gpt-4o", api_key="sk-dummy", base_url="http://127.0.0.1:9/v1"),
            tools=[read_file],
            response_format=ToolStrategy(ScopeResult),
        )
        result = agent.invoke({"messages": [("user", question)]}).get("structured_response")
        return result.model_dump_json() if result else "[no structured answer]"

    report = sweep(chat, "Name the components.", followup=False, output_tools=["ScopeResult"])
    assert report.tools == ["read_file"], report.table()
    baseline = next(r for r in report.results if r.kind == "baseline")
    assert baseline.status == "pass", report.table()
