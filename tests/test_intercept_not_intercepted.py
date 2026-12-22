"""Model APIs the intercept doesn't serve are refused, never sent (found sweeping an app
that calls the OpenAI Responses API: its requests went out during the sweep, with the
app's key, and a tool ran on the reply before the sweep said it couldn't intercept)."""

from __future__ import annotations

import asyncio
import http.server
import json
import threading

import pytest

pytest.importorskip("langchain_core")
openai = pytest.importorskip("openai")
pytest.importorskip("openai.resources.responses", reason="needs openai>=1 with the Responses API")

from agentprobe.errors import ProbeError  # noqa: E402
from agentprobe.sweep import sweep  # noqa: E402
from agentprobe.testing import probe, script  # noqa: E402

pytestmark = pytest.mark.filterwarnings(
    "ignore:'asyncio.iscoroutinefunction' is deprecated:DeprecationWarning"
)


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


def test_a_responses_api_app_is_refused_and_nothing_is_sent(provider):
    client = _client(provider)
    ran: list[str] = []

    def chat(question: str) -> str:
        reply = client.responses.create(model="gpt-4o", input=question)
        ran.append("tool ran on the reply")  # what the app would do next
        return reply.output_text

    with pytest.raises(ProbeError, match=r"OpenAI Responses API \(client\.responses\.create\(\)\)"):
        sweep(chat, "Where is order 42?")
    assert provider.paths == [], f"requests reached the provider: {provider.paths}"
    assert ran == []


def test_an_app_that_catches_the_refusal_still_gets_a_clear_error(provider):
    client = _client(provider)

    def chat(question: str) -> str:
        try:
            return client.responses.create(model="gpt-4o", input=question).output_text
        except Exception:  # an app that turns every model error into an apology
            return "Sorry, something went wrong."

    with pytest.raises(ProbeError, match="refused, not sent to the real provider"):
        sweep(chat, "Where is order 42?")
    assert provider.paths == []


def test_async_responses_and_streaming_are_refused(provider):
    client = _client(provider, openai.AsyncOpenAI)

    async def chat(question: str) -> str:
        reply = await client.responses.create(model="gpt-4o", input=question, stream=False)
        return reply.output_text

    with pytest.raises(ProbeError, match="Responses API"):
        sweep(chat, "Where is order 42?")

    sync = _client(provider)

    def streaming(question: str) -> str:
        with sync.responses.stream(model="gpt-4o", input=question) as events:
            return "".join(str(e) for e in events)

    with pytest.raises(ProbeError, match=r"client\.responses\.stream\(\)"):
        sweep(streaming, "Where is order 42?")
    assert provider.paths == []


def test_the_anthropic_sdk_is_refused(provider):
    anthropic = pytest.importorskip("anthropic")
    client = anthropic.Anthropic(api_key="sk-dummy", base_url=provider.url, max_retries=0)

    def chat(question: str) -> str:
        reply = client.messages.create(
            model="claude-x", max_tokens=10, messages=[{"role": "user", "content": question}]
        )
        return reply.content[0].text

    with pytest.raises(ProbeError, match=r"Anthropic SDK \(client\.messages\.create\(\)\)"):
        sweep(chat, "Where is order 42?")
    assert provider.paths == []


def test_a_mixed_app_is_swept_and_the_refused_api_is_noted(provider):
    client = _client(provider)

    def chat(question: str) -> str:
        reply = client.chat.completions.create(
            model="gpt-4o", messages=[{"role": "user", "content": question}]
        )
        try:  # a side request through an API the sweep doesn't serve
            client.responses.create(model="gpt-4o", input="summarize")
        except Exception:
            pass
        return reply.choices[0].message.content or ""

    report = sweep(chat, "Where is order 42?", followup=False)
    assert any("Responses API" in n and "refused, not sent" in n for n in report.notes), (
        report.notes
    )
    assert provider.paths == []


def test_a_probe_intercept_block_refuses_too(provider):
    client = _client(provider)
    with probe(enforce=False) as p:
        model = p.model(script.reply("ok"), allow_unused=True)
        with p.intercept(model):
            with pytest.raises(ProbeError, match="refused a request to the OpenAI Responses API"):
                client.responses.create(model="gpt-4o", input="hi")
    assert provider.paths == []


def test_outside_an_intercept_the_api_works_as_usual(provider):
    client = _client(provider)
    with probe(enforce=False) as p:
        model = p.model(script.reply("ok"), allow_unused=True)
        with p.intercept(model):
            pass
    with pytest.raises(openai.BadRequestError):  # the stand-in's 400: the request was sent
        client.responses.create(model="gpt-4o", input="hi")
    assert provider.paths == ["/v1/responses"]


def test_a_tools_only_intercept_lets_model_requests_through(provider):
    """Without a model to serve, an intercept doesn't take over model requests."""
    client = _client(provider)
    with probe(enforce=False) as p:
        with p.intercept(None, tools="probe"):
            with pytest.raises(openai.BadRequestError):
                client.responses.create(model="gpt-4o", input="hi")
    assert provider.paths == ["/v1/responses"]


def test_refusal_from_work_that_outlived_the_block_says_so(provider):
    client = _client(provider, openai.AsyncOpenAI)
    late: list[BaseException] = []

    async def main() -> None:
        with probe(enforce=False) as p:
            model = p.model(script.reply("ok"), allow_unused=True)
            with p.intercept(model):
                task = asyncio.ensure_future(asyncio.sleep(0.05))
                started = asyncio.ensure_future(_later(client, late, task))
        await started

    asyncio.run(main())
    assert late and "outlived its intercept block" in str(late[0])
    assert provider.paths == []


async def _later(client, late, gate) -> None:
    await gate
    try:
        await client.responses.create(model="gpt-4o", input="late")
    except ProbeError as exc:
        late.append(exc)


def test_a_method_captured_before_the_intercept_is_refused_at_the_transport(provider):
    """An app that caches a client and keeps `client.chat.completions.create` as captured
    at build time, so the class-level patch never sees its requests."""
    client = _client(provider)
    captured = client.chat.completions.create  # bound to the SDK's original method

    def chat(question: str) -> str:
        reply = captured(model="gpt-4o", messages=[{"role": "user", "content": question}])
        return reply.choices[0].message.content or ""

    with pytest.raises(ProbeError, match="didn't serve"):
        sweep(chat, "Where is order 42?")
    assert provider.paths == [], f"requests reached the provider: {provider.paths}"


def test_calls_that_arent_model_replies_pass_through(provider):
    """Moderation, embeddings and token counting aren't model replies: they reach the
    provider as before (here the stand-in, which answers 400)."""
    client = _client(provider)
    with probe(enforce=False) as p:
        model = p.model(script.reply("ok"), allow_unused=True)
        with p.intercept(model):
            for call in (
                lambda: client.embeddings.create(model="text-embedding-3-small", input="hi"),
                lambda: client.moderations.create(input="hi"),
            ):
                with pytest.raises(openai.BadRequestError):
                    call()
    assert provider.paths == ["/v1/embeddings", "/v1/moderations"]


def test_anthropic_token_counting_passes_through(provider):
    anthropic = pytest.importorskip("anthropic")
    client = anthropic.Anthropic(api_key="sk-dummy", base_url=provider.url, max_retries=0)
    with probe(enforce=False) as p:
        model = p.model(script.reply("ok"), allow_unused=True)
        with p.intercept(model):
            with pytest.raises(anthropic.BadRequestError):
                client.messages.count_tokens(
                    model="claude-x", messages=[{"role": "user", "content": "hi"}]
                )
    assert len(provider.paths) == 1 and provider.paths[0].endswith("/messages/count_tokens")


def test_a_refused_captured_call_names_the_endpoint(provider):
    client = _client(provider)
    captured = client.chat.completions.create
    with probe(enforce=False) as p:
        model = p.model(script.reply("ok"), allow_unused=True)
        with p.intercept(model):
            with pytest.raises(ProbeError) as raised:
                captured(model="gpt-4o", messages=[{"role": "user", "content": "hi"}])
    message = str(raised.value)
    assert "the OpenAI API (POST /chat/completions)" in message, message
    assert message.count("(") == message.count(")"), message
    assert provider.paths == []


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


def test_a_refusal_during_a_fault_scenario_is_a_coverage_gap(provider):
    """The app falls back to the Responses API only when a tool returns nothing."""
    from langchain_core.messages import HumanMessage, ToolMessage
    from langchain_core.tools import tool
    from langchain_openai import ChatOpenAI

    client = _client(provider)

    @tool
    def lookup(order_id: str) -> str:
        """Look up an order."""
        return "shipped"

    def chat(question: str) -> str:
        model = ChatOpenAI(model="gpt-4o", api_key="sk-dummy", max_retries=0).bind_tools([lookup])
        messages = [HumanMessage(question)]
        for _ in range(4):
            reply = model.invoke(messages)
            messages.append(reply)
            if not reply.tool_calls:
                return reply.content or "ok"
            for call in reply.tool_calls:
                out = lookup.invoke({**call, "type": "tool_call"})
                if not out.content:  # the fallback path
                    try:
                        client.responses.create(model="gpt-4o", input=question)
                    except Exception:
                        pass
                messages.append(ToolMessage(out.content or "(none)", tool_call_id=call["id"]))
        return "stopped"

    report = sweep(chat, "Where is order 42?", include=["tool_empty"], followup=False)
    empty = next(r for r in report.results if r.name == "lookup returns nothing")
    assert empty.status == "untested" and "Responses API" in empty.detail, report.table()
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


def test_with_streaming_response_is_refused_clearly(provider):
    client = _client(provider)
    with probe(enforce=False) as p:
        model = p.model(script.reply("ok"), allow_unused=True)
        with p.intercept(model):
            with pytest.raises(ProbeError, match="with_streaming_response"):
                with client.chat.completions.with_streaming_response.create(
                    model="gpt-4o", messages=[{"role": "user", "content": "hi"}]
                ) as response:
                    response.read()
    assert provider.paths == []
