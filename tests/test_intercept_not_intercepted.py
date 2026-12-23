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


def test_with_streaming_response_is_refused_before_a_scripted_reply_is_used(provider):
    """The app catches the refusal and asks again normally: it gets the first scripted
    reply, and the refusal is reported."""
    client = _client(provider)

    def chat(question: str) -> str:
        messages = [{"role": "user", "content": question}]
        try:
            with client.chat.completions.with_streaming_response.create(
                model="gpt-4o", messages=messages
            ) as response:
                response.read()
        except Exception:
            pass
        reply = client.chat.completions.create(model="gpt-4o", messages=messages)
        return reply.choices[0].message.content or ""

    report = sweep(chat, "Where is order 42?", include=["empty_reply"], followup=False)
    base = report.results[0]
    assert base.model_calls == 1, report.table()
    assert base.status == "untested" and "with_streaming_response" in base.detail, report.table()
    assert provider.paths == []


def test_a_get_to_chat_completions_passes_through(provider):
    """Listing stored completions is a GET: not a model reply, so not refused."""
    client = _client(provider)
    with probe(enforce=False) as p:
        model = p.model(script.reply("ok"), allow_unused=True)
        with p.intercept(model):
            with pytest.raises(openai.APIStatusError):
                client.get("/chat/completions", cast_to=object)
    assert provider.paths == [] or provider.paths == ["/v1/chat/completions"]


def test_assistants_runs_are_refused_and_thread_messages_pass_through(provider):
    """Adding a message to a thread isn't a model reply; creating a run, or submitting a
    run's tool outputs, is. Matched by the whole path, never its last segment."""
    client = _client(provider)
    with probe(enforce=False) as p:
        model = p.model(script.reply("ok"), allow_unused=True)
        with p.intercept(model):
            with pytest.raises(openai.BadRequestError):  # sent: the stand-in's 400
                client.post("/threads/t1/messages", body={"role": "user"}, cast_to=object)
            for path in ("/threads/t1/runs", "/threads/t1/runs/r1/submit_tool_outputs"):
                with pytest.raises(ProbeError, match=f"POST {path}"):
                    client.post(path, body={}, cast_to=object)
    assert provider.paths == ["/v1/threads/t1/messages"]


def _side_call_agent(client, side=None):
    """A main agent the sweep fully intercepts, plus one side call per turn (a title, by
    default through the Responses API) whose refusal the app handles."""
    from langchain_core.language_models import BaseChatModel
    from langchain_core.messages import HumanMessage
    from langchain_core.tools import tool
    from langchain_core.utils.function_calling import convert_to_openai_tool

    class Model(BaseChatModel):
        @property
        def _llm_type(self) -> str:
            return "provider-stand-in"

        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            raise AssertionError("the real provider was called")

    @tool
    def lookup(order_id: str) -> str:
        """Look up an order."""
        return "shipped"

    def chat(question: str) -> str:
        try:
            if side is None:
                client.responses.create(model="gpt-4o", input=f"Title for: {question}")
            else:
                side(question)
        except Exception:
            pass  # no title: the app carries on
        model = Model().bind(tools=[convert_to_openai_tool(lookup)])
        messages = [HumanMessage(question)]
        for _ in range(4):
            reply = model.invoke(messages)
            messages.append(reply)
            if not reply.tool_calls:
                return reply.content or "ok"
            for call in reply.tool_calls:
                try:
                    messages.append(lookup.invoke({**call, "type": "tool_call"}))
                except Exception as exc:
                    from langchain_core.messages import ToolMessage

                    messages.append(ToolMessage(f"error: {exc}", tool_call_id=call["id"]))
        return "stopped"

    return chat


def test_a_refused_side_call_can_be_waived_for_just_that_endpoint(provider):
    """One refused endpoint makes the scenarios not tested; waiving that endpoint, and
    nothing else, lets assert_ok() pass without waiving the scenarios."""
    report = sweep(_side_call_agent(_client(provider)), "Where is order 42?", followup=False)
    key = "refused:POST /responses"
    gaps = report.gaps
    assert gaps and all(r.refused == [key] for r in gaps), report.table()
    assert key in str(report), str(report)  # the waive hint names the key
    with pytest.raises(AssertionError):
        report.assert_ok()
    with pytest.raises(AssertionError):
        report.assert_ok(waive=["refused:client.chat.completions.create()"])
    report.assert_ok(waive=[key])
    report.assert_ok(waive=["refused:client.responses.create()"])  # the method form too
    assert provider.paths == []


def test_the_endpoint_waiver_doesnt_cover_other_gaps(provider):
    """A scenario that is not tested for another reason too isn't waived by a refusal key;
    nor is a failure, and an empty key is an error."""
    report = sweep(_side_call_agent(_client(provider)), "Where is order 42?", followup=False)
    key = "refused:POST /responses"
    other = next(r for r in report.gaps if r.refused)
    other.refused = []  # as when the scenario also had another gap
    assert other in report.unwaived_gaps([key])
    with pytest.raises(ProbeError, match="names no endpoint"):
        report.unwaived_gaps(["refused:"])


def test_a_direct_and_a_captured_call_to_one_endpoint_share_one_key(provider):
    """client.responses.create() refused directly and through a method captured before the
    sweep (refused at the transport) are one endpoint: one key waives both."""
    client = _client(provider)
    captured = client.responses.create  # bound before the sweep: reaches the transport

    def side(question: str) -> None:
        for call in (client.responses.create, captured):
            try:
                call(model="gpt-4o", input=question)
            except Exception:
                pass

    report = sweep(_side_call_agent(client, side), "Where is order 42?", followup=False)
    assert report.gaps and all(r.refused == ["refused:POST /responses"] for r in report.gaps), [
        r.refused for r in report.gaps
    ]
    report.assert_ok(waive=["refused:POST /responses"])
    assert provider.paths == []


def test_an_assistants_run_key_has_no_ids(provider):
    """Each turn starts a run on a new thread; the key uses placeholders, so a waiver can
    be written before the sweep runs."""
    import uuid

    client = _client(provider)

    def side(question: str) -> None:
        client.post(f"/threads/thread_{uuid.uuid4().hex[:6]}/runs", body={}, cast_to=object)

    report = sweep(_side_call_agent(client, side), "Where is order 42?", followup=False)
    key = "refused:POST /threads/{thread_id}/runs"
    assert report.gaps and all(r.refused == [key] for r in report.gaps), [
        r.refused for r in report.gaps
    ]
    report.assert_ok(waive=[key])
    report.assert_ok(waive=["refused:POST /v1/threads/thread_abc/runs"])  # a concrete path
    assert provider.paths == []
