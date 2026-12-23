"""OpenAI SDK requests the intercept serves as a real client would see them: raw responses
with real headers, and parallel_tool_calls passed on to the sweep."""

from __future__ import annotations

import pytest

pytest.importorskip("langchain_core")
pytest.importorskip("openai.resources.responses", reason="needs openai>=1")

import http.server  # noqa: E402
import json  # noqa: E402
import threading  # noqa: E402

import openai  # noqa: E402

from agentprobe.sweep import sweep  # noqa: E402
from agentprobe.testing import probe, script  # noqa: E402


class _Provider:
    """A local stand-in for the provider that counts every request it receives."""

    def __init__(self) -> None:
        self.paths: list[str] = []
        outer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802 - http.server's name
                length = int(self.headers.get("content-length") or 0)
                self.rfile.read(length)
                outer.paths.append(self.path)
                body = json.dumps({"error": {"message": "stand-in", "type": "x"}}).encode()
                self.send_response(400)
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args: object) -> None:
                pass

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/v1"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self) -> None:
        self.server.shutdown()


@pytest.fixture
def provider():
    p = _Provider()
    yield p
    p.close()


def _client(provider: _Provider, cls=None):
    return (cls or openai.OpenAI)(api_key="sk-dummy", base_url=provider.url, max_retries=0)


def test_with_raw_response_is_served_with_a_parse_method(provider):
    client = _client(provider)

    def chat(question: str) -> str:
        raw = client.chat.completions.with_raw_response.create(
            model="gpt-4o", messages=[{"role": "user", "content": question}]
        )
        return raw.parse().choices[0].message.content or ""

    report = sweep(chat, "Where is order 42?", followup=False)
    assert report.results[0].status in ("pass", "warn"), report.table()
    assert "fails even without faults" not in report.results[0].detail
    assert provider.paths == []


def test_raw_response_headers_carry_rate_limits(provider):
    client = _client(provider)
    with probe(enforce=False) as p:
        model = p.model(script.reply("ok"), allow_unused=True)
        with p.intercept(model):
            raw = client.chat.completions.with_raw_response.create(
                model="gpt-4o", messages=[{"role": "user", "content": "hi"}]
            )
            remaining = int(raw.headers.get("x-ratelimit-remaining-requests"))
            assert remaining > 0 and raw.headers["Content-Type"] == "application/json"
            assert raw.parse().choices[0].message.content == "ok"
    assert provider.paths == []


def test_a_direct_sdk_app_asking_for_one_call_at_a_time_gets_no_batch(provider):
    """parallel_tool_calls=False reaches the sweep from a direct OpenAI SDK call, so the
    two-call scenario doesn't apply instead of failing an app that runs calls serially."""
    client = _client(provider)
    tools = [
        {
            "type": "function",
            "function": {
                "name": "lookup",
                "description": "Look up an order.",
                "parameters": {
                    "type": "object",
                    "properties": {"order_id": {"type": "string"}},
                    "required": ["order_id"],
                },
            },
        }
    ]
    received: list[int] = []

    def lookup(order_id: str) -> str:
        return "shipped"

    def chat(question: str) -> str:
        reply = client.chat.completions.create(
            model="gpt-4o",
            messages=[{"role": "user", "content": question}],
            tools=tools,
            parallel_tool_calls=False,
        )
        received.append(len(reply.choices[0].message.tool_calls or []))
        return reply.choices[0].message.content or "ok"

    report = sweep(
        chat,
        "q",
        tools_from=[f"{__name__}:REGISTRY"],
        include=["batch"],
        followup=False,
    )
    (batch,) = [r for r in report.results if r.kind == "batch"]
    assert batch.status == "untested" and "parallel_tool_calls=False" in batch.detail, batch
    assert max(received, default=0) <= 1, f"a serial request got {received} calls"


def _registry_lookup(order_id: str) -> str:
    return "shipped"


_registry_lookup.__name__ = "lookup"


REGISTRY = {"lookup": _registry_lookup}
