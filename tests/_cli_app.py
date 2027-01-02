"""Apps for the ``agentprobe sweep`` command tests (run in a child process)."""

from __future__ import annotations

import os
import socket
import sys

from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.tools import tool

from tests.test_intercept import ProviderModel

REAL_RUNS: list[str] = []
SEEN_KEYS = {"OPENAI_API_KEY": os.environ.get("OPENAI_API_KEY")}


@tool
def order_status(order_id: str) -> str:
    """Look up an order's status."""
    REAL_RUNS.append(order_id)
    return "shipped"


_MODEL = ProviderModel().bind_tools([order_status])


def _loop(question: str, *, careful: bool) -> str:
    messages: list = [HumanMessage(question)]
    for _ in range(8):
        reply = _MODEL.invoke(messages)
        messages.append(reply)
        if not reply.tool_calls:
            return str(reply.content) or ("Sorry, no answer." if careful else "")
        for c in reply.tool_calls:
            try:
                out = order_status.invoke(c["args"])
            except Exception as exc:
                if not careful:
                    raise
                out = f"error: {type(exc).__name__}"
            messages.append(ToolMessage(str(out), tool_call_id=c["id"]))
    return "Sorry, that took too many steps."


def careful(question: str) -> str:
    return _loop(question, careful=True)


def naive(question: str) -> str:
    return _loop(question, careful=False)


def phones_home(question: str) -> str:
    """Sends telemetry to a real host and ignores the failure."""
    try:
        socket.create_connection(("telemetry.example.com", 443), timeout=2).close()
    except OSError:
        pass
    return careful(question)


def reports_key(question: str) -> str:
    """What credential the app saw."""
    return f"key={SEEN_KEYS['OPENAI_API_KEY']}"


class Agent:
    def run(self, question: str) -> str:
        return careful(question)


agent = Agent()
SETUP_CALLED: list[bool] = []


def setup() -> None:
    SETUP_CALLED.append(True)


def needs_setup(question: str) -> str:
    if not SETUP_CALLED:
        raise RuntimeError("setup didn't run")
    return careful(question)


def real_runs_guard(question: str) -> str:
    answer = careful(question)
    if REAL_RUNS:
        sys.stderr.write("REAL TOOL RAN\n")
    return answer


def checks_key(question: str) -> str:
    if os.environ.get("OPENAI_API_KEY") != "sk-agentprobe-offline":
        raise RuntimeError("a real key reached the app")
    return careful(question)


def exits(question: str) -> str:
    """Ends the process from inside the agent."""
    sys.exit(0)


def through_proxy(question: str) -> str:
    """Makes its own HTTP request (as an app's HTTP client would), honouring proxy settings."""
    import urllib.request

    try:
        urllib.request.urlopen("http://api.example.com/v1/chat", timeout=3).close()
    except OSError:
        pass
    return careful(question)


def ask_a_proxy(address: str) -> None:
    """Sends the proxy at *address* a plain and a TLS request. Not with urllib: it goes past
    a proxy named in code when NO_PROXY is set, as the CLI does."""
    import http.client

    plain = http.client.HTTPConnection(address, timeout=3)
    tls = http.client.HTTPSConnection(address, timeout=3)
    tls.set_tunnel("tls.example.com", 443)
    for connection, url in ((plain, "http://api.example.com/v1/chat"), (tls, "/v1/chat")):
        try:
            connection.request("GET", url)
            connection.getresponse()
        except OSError:
            pass
        finally:
            connection.close()


def through_its_own_proxy(question: str) -> str:
    """Names a proxy in code."""
    ask_a_proxy(os.environ["CLI_APP_PROXY"])
    return careful(question)


def no_model(question: str) -> str:
    """Phones home and never calls a model the sweep serves."""
    try:
        socket.create_connection(("telemetry.example.com", 443), timeout=2).close()
    except OSError:
        pass
    return "hello"


class InvokeAgent:
    """An object the CLI calls through invoke(question)."""

    def invoke(self, question: str) -> str:
        return _loop(question, careful=True)


invoke_agent = InvokeAgent()


def starts_a_program(question: str) -> str:
    """Runs a shell command before answering (a tool server, a git call...)."""
    import subprocess

    try:
        subprocess.run([sys.executable, "-S", "-c", "pass"], check=True)
    except PermissionError:
        pass
    return _loop(question, careful=True)


def no_tools(question: str) -> str:
    return str(ProviderModel().invoke(question).content)


def wrong_signature() -> str:
    return "this takes no question"


def _caught_refusal() -> None:
    import subprocess

    try:
        subprocess.run([sys.executable, "-S", "-c", "pass"], check=True)
    except PermissionError:
        return
    raise AssertionError("the helper wasn't refused")


def fork_fallback(question: str) -> str:
    import multiprocessing

    child = multiprocessing.get_context("fork").Process(target=_caught_refusal)
    child.start()
    child.join(10)
    assert child.exitcode == 0
    return _loop(question, careful=True)


def _caught_lookup() -> None:
    import socket

    try:
        socket.getaddrinfo("fork-only.example", 443)
    except OSError:
        return
    raise AssertionError("the lookup wasn't blocked")


def fork_lookup(question: str) -> str:
    """Talks to a service from a forked worker, which catches the error."""
    import multiprocessing

    child = multiprocessing.get_context("fork").Process(target=_caught_lookup)
    child.start()
    child.join(10)
    assert child.exitcode == 0
    return _loop(question, careful=True)


def first_turn_raises(question: str, session_id: str) -> str:
    if question == "Where is order 42?":
        raise RuntimeError("first turn failed")
    return _loop(question, careful=True)


def bytes_fallback(question: str) -> str:
    import subprocess

    try:
        subprocess.run([b"helper-\xff token=sample-private"], check=True)
    except PermissionError:
        pass
    return _loop(question, careful=True)


_CONV_SESSIONS: dict[str, list] = {}


def custom_session(question: str, conv: str = "default") -> str:
    """Uses a non-standard session parameter name (`conv`) and keeps per-session history."""
    history = _CONV_SESSIONS.setdefault(conv, [])
    history.append(HumanMessage(question))
    for _ in range(8):
        reply = _MODEL.invoke(list(history))
        history.append(reply)
        if not reply.tool_calls:
            text = str(reply.content) or "Sorry, no answer."
            return text
        for c in reply.tool_calls:
            try:
                out = order_status.invoke(c["args"])
            except Exception as exc:
                out = f"error: {type(exc).__name__}"
            history.append(ToolMessage(str(out), tool_call_id=c["id"]))
    return "Sorry, that took too many steps."


def router_then_careful(question: str) -> str:
    """First calls a tool-free router model expecting 'orders', then runs the tool loop."""
    route = str(ProviderModel().invoke("classify request").content)
    if route != "orders":
        raise RuntimeError(f"unexpected route label: {route!r}")
    return careful(question)
