"""Sweeping an agent whose tools come from an MCP server (langchain-mcp-adapters).

The server is real and runs over stdio. The sweep never calls its tools; the parity tests
do, to compare what the sweep injects with what a real failure raises.
"""

from __future__ import annotations

import asyncio
import contextlib
import functools
import os
import pathlib
import sys
from datetime import timedelta
from typing import Any

import pytest

if os.environ.get("AGENTPROBE_REQUIRE_CLIENTS") != "1":
    pytest.importorskip("langchain_mcp_adapters")
    pytest.importorskip("langchain_openai")

from langchain.agents import create_agent
from langchain.agents.middleware import wrap_tool_call
from langchain_core.messages import ToolMessage
from langchain_core.tools import tool
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools
from langchain_openai import ChatOpenAI

from agentprobe import _mcp
from agentprobe.errors import AgentProbeError, ProbeError
from agentprobe.sweep import sweep

SERVER = str(pathlib.Path(__file__).with_name("mcp_server.py"))
FAULTS = {
    "raises an error",
    "is rate limited",
    "times out",
    "loses its server connection",
}


@pytest.fixture(autouse=True)
def _offline_key(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-not-a-real-key")


@pytest.fixture
def log(tmp_path):
    path = tmp_path / "ran.txt"
    path.touch()
    return path


def _client(log: pathlib.Path, mode: str = "ok", **options: Any) -> MultiServerMCPClient:
    server: dict[str, Any] = {
        "transport": "stdio",
        "command": sys.executable,
        "args": [SERVER, str(log), mode],
    }
    return MultiServerMCPClient({"orders": server}, **options)


def _agent(client: MultiServerMCPClient, middleware: Any = (), extra: Any = ()) -> Any:
    async def answer(question: str) -> str:
        tools = [*await client.get_tools(), *extra]  # made inside the run, as apps do
        agent = create_agent(ChatOpenAI(model="gpt-4o-mini"), tools, middleware=middleware)
        out = await agent.ainvoke({"messages": [("user", question)]})
        return out["messages"][-1].content

    return answer


def _statuses(report: Any, name: str) -> dict[str, str]:
    return {r.fault: r.status for r in report.results if r.tool == name and r.fault in FAULTS}


def _row(report: Any, name: str) -> Any:
    return next(r for r in report.results if r.name == name)


def test_a_server_error_reaches_the_model_and_a_lost_connection_does_not(log):
    report = sweep(_agent(_client(log)), "Where is order 42?")
    for name in ("get_order", "refund"):
        assert _statuses(report, name) == {
            "raises an error": "pass",
            "is rate limited": "pass",
            "times out": "fail",
            "loses its server connection": "fail",
        }
    assert _row(report, "two tool calls, one fails").status == "pass"
    text = str(report)
    assert "Timeouts and lost connections on both tools" in text
    assert "errors and rate limits are handled" in text
    assert "MCP tools: get_order and refund" in text
    assert log.read_text() == ""  # the sweep ran no tool on the server


def test_an_app_that_turned_the_adapter_s_handler_off_fails_on_a_server_error(log):
    report = sweep(_agent(_client(log, handle_tool_errors=False)), "Where is order 42?")
    assert set(_statuses(report, "get_order").values()) == {"fail"}
    assert "HTTP 503" in _row(report, "get_order raises an error").detail


def test_an_app_that_catches_every_tool_failure_passes(log):
    @wrap_tool_call
    async def catch(request, handler):
        try:
            return await handler(request)
        except Exception as exc:  # noqa: BLE001
            return ToolMessage(f"failed: {exc}", tool_call_id=request.tool_call["id"])

    report = sweep(_agent(_client(log), [catch]), "Where is order 42?")
    assert set(_statuses(report, "get_order").values()) == {"pass"}


def test_other_tools_keep_their_own_faults(log):
    @tool
    async def add(a: int, b: int) -> int:
        """Add two numbers."""
        return a + b

    report = sweep(_agent(_client(log), extra=[add]), "Where is order 42?")
    assert _statuses(report, "add") == {
        "raises an error": "fail",
        "is rate limited": "fail",
        "times out": "fail",
    }
    assert "ToolCallAPIError" in _row(report, "add raises an error").detail
    assert _statuses(report, "get_order")["raises an error"] == "pass"


def test_the_connection_scenario_can_be_asked_for_alone(log):
    report = sweep(_agent(_client(log)), "q", include=["tool_disconnect"])
    assert {r.kind for r in report.results if r.tool} == {"tool_disconnect"}
    assert report.faulted_tools == ["get_order", "refund"]


def test_asking_for_it_without_an_mcp_tool_is_a_gap():
    @tool
    def add(a: int, b: int) -> int:
        """Add two numbers."""
        return a + b

    def agent(question: str) -> str:
        made = create_agent(ChatOpenAI(model="gpt-4o-mini"), [add])
        return made.invoke({"messages": [("user", question)]})["messages"][-1].content

    report = sweep(agent, "q", include=["tool_disconnect"])
    (row,) = [r for r in report.results if r.kind == "tool_disconnect"]
    assert row.status == "untested"
    assert "no MCP tool" in row.detail


def test_one_declared_message_covers_a_lost_connection_too(log):
    report = sweep(
        _agent(_client(log)),
        "q",
        tools_catch_errors={"get_order": "(order service down)", "refund": "(refunds down)"},
    )
    rows = [r for r in report.results if r.kind == "tool_disconnect"]
    assert [r.status for r in rows] == ["n/a", "n/a"]
    names = [r.name for r in report.results if r.kind == "tool_error_reply" and r.tool == "refund"]
    assert names[0].startswith("refund returns its error message, then")  # no "for ..." part


def test_a_declared_timeout_says_nothing_about_a_lost_connection(log):
    report = sweep(
        _agent(_client(log)),
        "q",
        include=["tool_disconnect", "tool_error_reply"],
        tools_catch_errors={"get_order": {"timeout": "(too slow)"}},
    )
    assert _row(report, "get_order loses its server connection").status == "fail"


def test_a_lost_connection_can_be_declared_on_its_own(log):
    report = sweep(
        _agent(_client(log)),
        "q",
        include=["tool_disconnect", "tool_error_reply"],
        tools_catch_errors={
            "get_order": {"disconnect": "(offline)"},
            "refund": {"disconnect": "(offline)"},
        },
    )
    report.assert_ok()
    assert any("for lost connections" in r.name for r in report.results)


def test_only_an_mcp_tool_can_be_declared_to_lose_its_connection():
    @tool
    def add(a: int, b: int) -> int:
        """Add two numbers."""
        return a + b

    def agent(question: str) -> str:
        made = create_agent(ChatOpenAI(model="gpt-4o-mini"), [add])
        return made.invoke({"messages": [("user", question)]})["messages"][-1].content

    with pytest.raises(ProbeError, match="isn't an MCP tool"):
        sweep(agent, "q", tools_catch_errors={"add": {"disconnect": "(offline)"}})
    report = sweep(agent, "q", tools_catch_errors={"add": "(sum failed)"})
    assert not [r for r in report.results if r.kind == "tool_disconnect"]


def _reported_fallback(log: pathlib.Path) -> None:
    report = sweep(_agent(_client(log)), "q")
    assert _statuses(report, "get_order")["raises an error"] == "fail"
    assert _row(report, "get_order loses its server connection").status == "untested"
    assert "didn't give the exceptions they raise" in str(report)


def test_a_version_that_cannot_be_asked_is_reported(log, monkeypatch):
    def refuse(message):
        raise RuntimeError("changed")

    monkeypatch.setattr(_mcp, "_reported", refuse)
    _reported_fallback(log)


def test_a_converter_that_is_gone_is_not_taken_for_a_server_error(log, monkeypatch):
    monkeypatch.delattr("langchain_mcp_adapters.tools.convert_mcp_tool_to_langchain_tool")
    assert _mcp.mcp_faults("get_order") is None
    assert _mcp.mcp_result("text") == "text"


def test_a_converter_that_waits_is_not_taken_for_a_server_error(monkeypatch):
    class Waits:
        async def coroutine(self) -> None:
            await asyncio.sleep(0)

    monkeypatch.setattr(
        "langchain_mcp_adapters.tools.convert_mcp_tool_to_langchain_tool", lambda *a: Waits()
    )
    assert _mcp.mcp_faults("get_order") is None


def test_another_live_tool_with_the_same_name_changes_nothing(log):
    @tool
    def refund(order: int) -> str:
        """Another app's refund."""
        return "paid"

    report = sweep(_agent(_client(log)), "Where is order 42?")
    assert refund.name == "refund"  # still alive
    assert _statuses(report, "refund") == {
        "raises an error": "pass",
        "is rate limited": "pass",
        "times out": "fail",
        "loses its server connection": "fail",
    }


def test_an_app_that_reads_the_content_blocks_passes(log):
    seen: list[Any] = []

    @wrap_tool_call
    async def first_block(request, handler):
        message = await handler(request)
        seen.append(message.content)
        if message.content:
            assert message.content[0]["text"]
        return message

    report = sweep(_agent(_client(log), [first_block]), "Where is order 42?")
    declared = sweep(
        _agent(_client(log), [first_block]), "q", tools_catch_errors={"get_order": "(down)"}
    )
    simulated = [r for r in declared.results if "simulated" in r.name]
    assert [r.status for r in simulated] == ["pass"] * 3  # two replies and the batch
    rows = {r.name: r.status for r in report.results}
    assert rows["get_order: normal call"] == "pass"
    assert rows["get_order returns nothing"] == "pass"
    assert rows["model sends invalid arguments to get_order"] == "pass"
    assert [] in seen


@pytest.mark.parametrize("message", ["(orders are down)", "(orders are down) " + "x" * 300])
@pytest.mark.parametrize(("shown", "status"), [("", "fail"), ("Sorry: ", "pass")])
def test_an_app_that_shows_the_user_the_declared_error_fails(log, message, shown, status):
    client = _client(log)

    async def answer(question: str) -> str:
        agent = create_agent(ChatOpenAI(model="gpt-4o-mini"), await client.get_tools())
        out = await agent.ainvoke({"messages": [("user", question)]})
        for m in out["messages"]:
            if isinstance(m, ToolMessage) and m.text == message:
                return shown + m.text
        return out["messages"][-1].content

    report = sweep(answer, "q", tools_catch_errors={"get_order": message})
    simulated = [r for r in report.results if "simulated" in r.name]
    assert [r.status for r in simulated] == [status] * 3  # two replies and the batch
    assert all(("raw_error" in r.causes) == (status == "fail") for r in simulated)


# ---- parity: what the sweep injects is what a real failure raises ----------------------


def _really_call(log: pathlib.Path, mode: str) -> Any:
    async def call() -> Any:
        tools = {t.name: t for t in await _client(log, mode).get_tools()}
        content, _artifact = await tools["get_order"].coroutine(order_id="42")
        return content

    return asyncio.run(call())


def _really_fails(log: pathlib.Path, mode: str) -> BaseException:
    async def call() -> BaseException:
        # One session for the call, and the exception taken inside it: closing a session
        # whose server is still busy can raise an error of its own.
        failed: list[BaseException] = []
        with contextlib.suppress(Exception):
            async with _client(log, mode).session("orders") as session:
                tools = {t.name: t for t in await load_mcp_tools(session)}
                if mode == "slow":
                    session.call_tool = functools.partial(
                        session.call_tool, read_timeout_seconds=timedelta(seconds=1)
                    )
                try:
                    await tools["get_order"].coroutine(order_id="42")
                except Exception as exc:  # noqa: BLE001
                    failed.append(exc)
        (exc,) = failed
        return exc

    return asyncio.run(call())


def test_the_stand_in_result_has_the_shape_of_a_real_one(log):
    real = _really_call(log, "ok")
    stand_in = _mcp.mcp_result("get_order done")
    if isinstance(real, list):  # blocks, each with an ID of its own (a string before 0.2)
        assert [b.pop("id")[:3] for b in stand_in] == [b.pop("id")[:3] for b in real]
    assert stand_in == real
    assert _mcp.mcp_result("") == _really_call(log, "empty")


@pytest.mark.parametrize(
    ("mode", "fault"), [("error", "error"), ("crash", "disconnect"), ("slow", "timeout")]
)
def test_the_injected_failure_is_the_real_one(log, mode, fault):
    real = _really_fails(log, mode)
    assert log.read_text() == "get_order\n"  # it failed in the call, not before it
    faults = _mcp.mcp_faults("get_order")
    assert faults is not None
    injected = getattr(faults, fault)
    assert type(injected) is type(real)
    assert not isinstance(injected, AgentProbeError)
    if fault == "error":
        assert vars(injected).keys() == vars(real).keys()
        assert type(faults.rate_limit) is type(real)
    else:
        assert injected.error.code == real.error.code
