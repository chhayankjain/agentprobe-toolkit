"""Scripted models (issue #131): steps, budget, consumption, gate, assertions, front ends.

Every gate rule and assertion has a deliberately broken control that must fail
for the intended reason, next to the case that passes.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import http.client
import json
import socket
import struct
import threading
import time
import urllib.error
import urllib.request
from typing import Any

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from agentprobe import _scripted_langchain
from agentprobe.testing import (
    ModelBudgetExceeded,
    ModelCallAfterProbe,
    ProbeError,
    ProbeGateError,
    ScriptExhausted,
    ScriptOverlap,
    UnsupportedModelRequest,
    probe,
    script,
)

# ---------------------------------------------------------------------------
# A tiny tool-calling agent over a LangChain chat model
# ---------------------------------------------------------------------------


def lookup(order_id: str) -> str:
    return f"order {order_id}: shipped"


def agent_loop(llm: Any, question: str, *, max_turns: int = 10, answer_tools: bool = True) -> str:
    """Calls the model; runs tool calls; feeds results back. Tool errors (bad args,
    unknown tool) go back to the model as tool messages when ``answer_tools``."""
    bound = llm.bind_tools([lookup])
    messages: list[Any] = [HumanMessage(question)]
    for _ in range(max_turns):
        ai = bound.invoke(messages)
        messages.append(ai)
        calls = list(ai.tool_calls) + list(ai.invalid_tool_calls)
        if not calls:
            return str(ai.content)
        if not answer_tools:
            raise RuntimeError("this agent can't run tools")
        for c in calls:
            try:
                if c["name"] != "lookup" or not isinstance(c["args"], dict):
                    raise ValueError(f"bad tool call: {c['name']}({c['args']!r})")
                out = lookup(**c["args"])
            except Exception as e:  # noqa: BLE001
                out = f"error: {e}"
            messages.append(ToolMessage(out, tool_call_id=c["id"]))
    return "gave up"


def gate_failures(p: Any) -> list[str]:
    return p.gate().failures


# ---------------------------------------------------------------------------
# Declaring scripts
# ---------------------------------------------------------------------------


class TestDeclaration:
    def test_needs_a_step(self):
        with probe(enforce=False) as p, pytest.raises(ProbeError, match="at least one step"):
            p.model()

    def test_rejects_non_steps(self):
        with probe(enforce=False) as p, pytest.raises(ProbeError, match="not a script step"):
            p.model("reply")  # type: ignore[arg-type]

    def test_unbounded_repeat_must_be_last(self):
        with probe(enforce=False) as p, pytest.raises(ProbeError, match="make it the last"):
            p.model(script.repeat(script.reply("x")), script.reply("y"), max_calls=5)

    def test_unbounded_repeat_needs_max_calls(self):
        with probe(enforce=False) as p, pytest.raises(ProbeError, match="needs max_calls"):
            p.model(script.repeat(script.reply("x")))

    def test_script_longer_than_budget_is_rejected(self):
        with probe(enforce=False) as p, pytest.raises(ProbeError, match="never be used up"):
            p.model(script.reply("a"), script.repeat(script.reply("b"), times=3), max_calls=3)

    @pytest.mark.parametrize(
        "make, match",
        [
            (lambda: script.tool_call(""), "tool name"),
            (lambda: script.tool_call("t", {"a": 1}, raw_args="{}"), "not both"),
            (lambda: script.tool_call("t", raw_args=b"{}"), "raw_args must be a string"),  # type: ignore[arg-type]
            (lambda: script.tool_call("t", ["a"]), "must be a dict"),  # type: ignore[arg-type]
            (lambda: script.tool_call("t", {"a": object()}), "JSON-serializable"),
            (lambda: script.tool_calls(), "at least one"),
            (lambda: script.tool_calls(script.reply("x")), "tool_call"),
            (
                lambda: script.tool_calls(
                    script.tool_call("a", id="same"), script.tool_call("b", id="same")
                ),
                "distinct ids",
            ),
            (lambda: script.repeat(script.tool_call("t", id="fixed"), times=2), "fixed id"),
            (lambda: script.repeat(script.repeat(script.reply("x"), times=2)), "another repeat"),
            (lambda: script.repeat(script.reply("x"), times=0), "positive integer"),
            (lambda: script.reply(None), "takes a string"),  # type: ignore[arg-type]
        ],
    )
    def test_bad_steps(self, make, match):
        with pytest.raises(ProbeError, match=match):
            make()

    def test_bad_max_calls(self):
        with probe(enforce=False) as p, pytest.raises(ProbeError, match="max_calls"):
            p.model(script.reply("x"), max_calls=0)

    def test_args_are_copied_at_declaration(self):
        args = {"order_id": "1"}
        step = script.tool_call("lookup", args)
        args["order_id"] = "changed"
        assert step.calls[0].args == {"order_id": "1"}

    @pytest.mark.parametrize(
        "make, match",
        [
            (lambda: script.rate_limited(provider="openai", retry_after=-1), "retry_after"),
            (
                lambda: script.rate_limited(provider="openai", retry_after=float("nan")),
                "retry_after",
            ),
            (lambda: script.rate_limited(provider="other"), "provider must be"),  # type: ignore[arg-type]
            (lambda: script.timed_out(provider="other"), "provider must be"),  # type: ignore[arg-type]
        ],
    )
    def test_invalid_model_fault_steps(self, make, match):
        with pytest.raises(ProbeError, match=match):
            make()

    def test_no_model_after_close(self):
        p = probe()
        with p:
            pass
        with pytest.raises(ProbeError, match="closed probe"):
            p.model(script.reply("x"))


# ---------------------------------------------------------------------------
# Consumption and the gate
# ---------------------------------------------------------------------------


class TestConsumption:
    def test_full_script_passes(self):
        with probe() as p:
            m = p.model(
                script.tool_call("lookup", {"order_id": "42"}),
                script.reply("Shipped."),
                max_calls=5,
            )
            r = p.run(lambda q: agent_loop(m.langchain(), q), "Where is 42?")
            r.assert_answer_contains("shipped")
        assert [c.outcome for c in m.calls] == ["served", "served"]

    def test_unused_step_fails_the_gate(self):
        with pytest.raises(ProbeGateError, match=r"step 2 \(reply 'never'\) unused"):
            with probe() as p:
                m = p.model(script.reply("only"), script.reply("never"))
                p.run(lambda q: agent_loop(m.langchain(), q), "hi")

    def test_unused_message_says_when_the_run_ended(self):
        with probe(enforce=False) as p:
            m = p.model(script.reply("only"), script.reply("never"))
            p.run(lambda q: agent_loop(m.langchain(), q), "hi")
        assert "the run ended after 1 scripted model attempt(s)" in gate_failures(p)[0]

    def test_allow_unused(self):
        with probe() as p:
            m = p.model(script.reply("only"), script.reply("never"), allow_unused=True)
            p.run(lambda q: agent_loop(m.langchain(), q), "hi").assert_no_crash()

    def test_partially_delivered_repeat_is_reported(self):
        with probe(enforce=False) as p:
            m = p.model(script.repeat(script.reply("x"), times=3))
            llm = m.langchain()
            llm.invoke("a")
            llm.invoke("b")
        assert "delivered 2 of 3" in gate_failures(p)[0]

    def test_finite_repeat_then_next_step(self):
        with probe() as p:
            m = p.model(
                script.repeat(script.tool_call("lookup", {"order_id": "1"}), times=2),
                script.reply("done"),
            )
            r = p.run(lambda q: agent_loop(m.langchain(), q), "x")
            r.assert_answer_contains("done")
        ids = [c.returned_tool_calls[0]["id"] for c in m.calls[:2]]
        assert len(set(ids)) == 2  # each delivery gets a fresh id

    def test_extra_request_is_exhausted_and_fails_the_gate(self):
        with probe(enforce=False) as p:
            m = p.model(script.reply("one"))
            llm = m.langchain()
            llm.invoke("a")
            with pytest.raises(ScriptExhausted):
                llm.invoke("b")
        assert [c.outcome for c in m.calls] == ["served", "exhausted"]
        assert any("were all used" in f for f in gate_failures(p))

    def test_normal_end_after_last_step_is_fine(self):
        with probe() as p:
            m = p.model(script.reply("one"))
            m.langchain().invoke("a")


class TestModelFaults:
    def test_rate_limit_is_recorded_and_langgraph_retry_reaches_next_step(self):
        openai = pytest.importorskip("openai", minversion="1.0.0")
        from langgraph.graph import END, START, MessagesState, StateGraph

        with probe() as p:
            m = p.model(
                script.rate_limited(provider="openai", retry_after=25),
                script.reply("Recovered after the rate limit."),
            )
            original = m.langchain()
            bound = original.bind_tools([lookup])
            assert bound.bound is original
            retrying = bound.with_retry(
                retry_if_exception_type=(openai.RateLimitError,),
                wait_exponential_jitter=False,
                stop_after_attempt=2,
            )

            graph = StateGraph(MessagesState)
            graph.add_node(
                "assistant",
                lambda state: {"messages": [retrying.invoke(state["messages"])]},
            )
            graph.add_edge(START, "assistant")
            graph.add_edge("assistant", END)
            result = graph.compile().invoke({"messages": [HumanMessage("Check status.")]})

            assert result["messages"][-1].content == "Recovered after the rate limit."

        first, second = m.calls
        assert [call.outcome for call in m.calls] == ["injected", "served"]
        assert first.fault == "rate_limit" and first.provider == "openai"
        assert first.retry_after == 25
        assert second.tools_offered == ["lookup"]
        assert "Rate limit injected by AgentProbe" not in str(first.to_dict())
        assert p.gate().passed

    async def test_anthropic_timeout_raises_provider_error_and_async_retry_succeeds(self):
        anthropic = pytest.importorskip("anthropic")

        async with probe() as p:
            m = p.model(
                script.timed_out(provider="anthropic"),
                script.reply("Recovered after the timeout."),
            )
            retrying = m.langchain().with_retry(
                retry_if_exception_type=(anthropic.APITimeoutError,),
                wait_exponential_jitter=False,
                stop_after_attempt=2,
            )
            result = await retrying.ainvoke("Check status.")
            assert result.content == "Recovered after the timeout."

        assert [call.outcome for call in m.calls] == ["injected", "served"]
        assert m.calls[0].fault == "timeout" and m.calls[0].provider == "anthropic"
        assert m.calls[0].retry_after is None
        assert p.gate().passed

    def test_caught_injected_fault_counts_as_exercised(self):
        openai = pytest.importorskip("openai", minversion="1.0.0")

        with probe() as p:
            m = p.model(script.rate_limited(provider="openai", retry_after=7))
            with pytest.raises(openai.RateLimitError):
                m.langchain().invoke("This call is expected to fail.")

        assert m.calls[0].outcome == "injected"
        assert p.gate().passed

    @pytest.mark.parametrize("provider", ["openai", "anthropic"])
    @pytest.mark.parametrize(
        ("retry_after", "header"),
        [(7, "7"), (7.0, "7"), (None, "1"), (0, "0"), (0.5, "0.5"), (2.25, "2.25")],
    )
    def test_retry_after_header_is_sent_as_providers_send_it(self, provider, retry_after, header):
        sdk = pytest.importorskip(provider, minversion="1.0.0" if provider == "openai" else None)
        step = (
            script.rate_limited(provider=provider)
            if retry_after is None
            else script.rate_limited(provider=provider, retry_after=retry_after)
        )
        with probe() as p:
            m = p.model(step)
            with pytest.raises(sdk.RateLimitError) as caught:
                m.langchain().invoke("x")
        sent = caught.value.response.headers["retry-after"]
        assert sent == header
        if "." not in header:
            # App code often parses it with int(); "7.0" would raise ValueError.
            assert int(sent) == m.calls[0].retry_after

    @staticmethod
    def _sdk_generated_errors(provider):
        """A 429 and a timeout raised by the installed SDK's own client over a mock
        transport: what the app sees from the real provider, minus the network."""
        import importlib

        sdk = pytest.importorskip(provider, minversion="1.0.0" if provider == "openai" else None)
        exc_mod = importlib.import_module(f"{provider}._exceptions")
        http = getattr(exc_mod, "httpx2", None) or exc_mod.httpx
        message = "Rate limit injected by AgentProbe"
        payload = (
            {
                "error": {
                    "message": message,
                    "type": "requests",
                    "param": None,
                    "code": "rate_limit_exceeded",
                }
            }
            if provider == "openai"
            else {"type": "error", "error": {"type": "rate_limit_error", "message": message}}
        )

        def handler(request):
            if request.headers.get("x-mode") == "timeout":
                raise http.ReadTimeout("timed out", request=request)
            return http.Response(429, json=payload, headers={"retry-after": "7"})

        client_type = sdk.OpenAI if provider == "openai" else sdk.Anthropic
        client = client_type(
            api_key="test",
            max_retries=0,
            http_client=http.Client(transport=http.MockTransport(handler)),
        )
        errors = []
        for mode in ("429", "timeout"):
            with pytest.raises(sdk.APIError) as caught:
                if provider == "openai":
                    client.chat.completions.create(
                        model="m",
                        messages=[{"role": "user", "content": "x"}],
                        extra_headers={"x-mode": mode},
                    )
                else:
                    client.messages.create(
                        model="m",
                        max_tokens=5,
                        messages=[{"role": "user", "content": "x"}],
                        extra_headers={"x-mode": mode},
                    )
            errors.append(caught.value)
        return sdk, errors

    @pytest.mark.parametrize("provider", ["openai", "anthropic"])
    def test_injected_errors_match_sdk_generated_ones(self, provider):
        sdk, (real_429, real_timeout) = self._sdk_generated_errors(provider)
        with probe() as p:
            m = p.model(
                script.rate_limited(provider=provider, retry_after=7),
                script.timed_out(provider=provider),
            )
            llm = m.langchain()
            with pytest.raises(sdk.RateLimitError) as caught_429:
                llm.invoke("x")
            with pytest.raises(sdk.APITimeoutError) as caught_timeout:
                llm.invoke("x")
        fake_429, fake_timeout = caught_429.value, caught_timeout.value

        assert type(fake_429) is type(real_429)
        assert type(fake_timeout) is type(real_timeout)
        # Same HTTP classes as the SDK's (httpx2 in the latest SDKs, httpx before).
        assert type(fake_429.response) is type(real_429.response)
        assert type(fake_429.request) is type(real_429.request)
        assert type(fake_timeout.request) is type(real_timeout.request)
        # Apps that read the response body see a real 429's JSON.
        assert fake_429.response.json() == real_429.response.json()
        for header in ("retry-after", "content-type"):
            assert fake_429.response.headers.get(header) == real_429.response.headers.get(header)
        # The parsed fields match this SDK version's own parsing (apps check `code` to
        # tell a rate limit from "insufficient_quota", also a 429).
        for attr in ("status_code", "code", "type", "param", "body", "message"):
            assert getattr(fake_429, attr, None) == getattr(real_429, attr, None), attr
        assert str(fake_429) == str(real_429)
        endpoint = "/v1/chat/completions" if provider == "openai" else "/v1/messages"
        assert fake_429.request.url.path == endpoint

    @pytest.mark.parametrize("provider", ["openai", "anthropic"])
    def test_rate_limit_is_built_directly_if_the_sdk_hook_changes(self, provider, monkeypatch):
        sdk, (real_429, _) = self._sdk_generated_errors(provider)
        client_type = sdk.OpenAI if provider == "openai" else sdk.Anthropic

        def changed_hook(*args, **kwargs):
            raise TypeError("signature changed")

        monkeypatch.setattr(client_type, "_make_status_error_from_response", changed_hook)
        with probe() as p:
            m = p.model(script.rate_limited(provider=provider, retry_after=7))
            with pytest.raises(sdk.RateLimitError) as caught:
                m.langchain().invoke("x")
        exc = caught.value
        assert exc.status_code == 429
        assert exc.response.json() == real_429.response.json()
        assert exc.response.headers["retry-after"] == "7"

    @pytest.mark.parametrize(
        "error",
        [ProbeError("install agentprobe-toolkit[openai]"), TypeError("SDK constructor changed")],
        ids=["missing-sdk", "sdk-constructor-change"],
    )
    def test_fault_construction_error_fails_gate_even_if_caught(self, monkeypatch, error):
        import agentprobe.scripted_model as scripted_model

        def construction_error(_fault):
            raise error

        monkeypatch.setattr(scripted_model, "_model_fault_exception", construction_error)
        with probe(enforce=False) as p:
            m = p.model(script.rate_limited(provider="openai"), allow_unused=True)
            with pytest.raises(type(error)):
                m.langchain().invoke("This fault cannot be constructed.")

        assert len(m.calls) == 1
        assert m.calls[0].outcome == "unsupported"
        assert str(error) in m.calls[0].detail
        assert not p.gate().passed

    def test_fault_construction_error_records_attempt_when_str_raises(self, monkeypatch):
        import agentprobe.scripted_model as scripted_model

        class Unprintable(Exception):
            def __str__(self):
                raise RuntimeError("this error cannot render itself")

        def construction_error(_fault):
            raise Unprintable("built badly")

        monkeypatch.setattr(scripted_model, "_model_fault_exception", construction_error)
        with probe(enforce=False) as p:
            m = p.model(script.rate_limited(provider="openai"), allow_unused=True)
            with pytest.raises(Unprintable):
                m.langchain().invoke("This fault cannot be constructed.")

        assert len(m.calls) == 1
        assert m.calls[0].outcome == "unsupported"
        assert m.calls[0].detail == "<str() of Unprintable raised RuntimeError>"
        assert not p.gate().passed

    def test_consumed_fault_does_not_fall_through_after_script_exhaustion(self):
        openai = pytest.importorskip("openai", minversion="1.0.0")

        with probe(enforce=False) as p:
            m = p.model(script.rate_limited(provider="openai", retry_after=7))
            llm = m.langchain()
            with pytest.raises(openai.RateLimitError):
                llm.invoke("First request.")
            with pytest.raises(ScriptExhausted):
                llm.invoke("Unexpected retry.")

        assert [call.outcome for call in m.calls] == ["injected", "exhausted"]
        assert any("were all used" in failure for failure in gate_failures(p))

    def test_injected_fault_counts_toward_the_attempt_budget(self):
        openai = pytest.importorskip("openai", minversion="1.0.0")

        with probe(enforce=False) as p:
            m = p.model(
                script.repeat(
                    script.rate_limited(provider="openai", retry_after=7),
                    times=None,
                ),
                max_calls=1,
            )
            llm = m.langchain()
            with pytest.raises(openai.RateLimitError):
                llm.invoke("First request.")
            with pytest.raises(ModelBudgetExceeded):
                llm.invoke("Retry request.")

        assert [call.outcome for call in m.calls] == ["injected", "budget_exceeded"]
        assert any("max_calls=1 reached" in failure for failure in gate_failures(p))

    def test_http_server_rejects_provider_fault_steps(self):
        with probe(enforce=False) as p:
            m = p.model(script.rate_limited(provider="openai", retry_after=7))
            with m.serve() as server:
                status, body = post(server.base_url, USER)

        assert status == 400
        assert "require model.langchain()" in body["error"]["message"]
        assert any(call.outcome == "unsupported" for call in m.calls)
        assert any("unused" in failure for failure in gate_failures(p))

    def test_structured_output_is_rejected_for_fault_scripts(self):
        with probe(enforce=False) as p:
            m = p.model(script.rate_limited(provider="openai"))
            with pytest.raises(UnsupportedModelRequest, match="with_structured_output"):
                m.langchain().with_structured_output(dict)

        assert m.calls[0].outcome == "unsupported"
        assert any("with_structured_output" in failure for failure in gate_failures(p))

    def test_ordinary_script_preserves_batch_behavior(self):
        with probe() as p:
            m = p.model(script.repeat(script.reply("ok"), times=2))
            # One at a time: batch() otherwise sends both requests at once from a thread
            # pool, and one arriving while the other's reply is still being built is
            # rejected with ScriptOverlap (scripts are sequential; that rule has its own
            # test below). Left to the threads, the outcome depended on timing.
            results = m.langchain().batch(["one", "two"], config={"max_concurrency": 1})
        assert [r.content for r in results] == ["ok", "ok"]
        assert [r.outcome for r in m.calls] == ["served", "served"]

    def test_ordinary_script_preserves_structured_output_default(self):
        with probe(enforce=False) as p:
            m = p.model(script.reply("unused"), allow_unused=True)
            with pytest.raises(ValueError, match="no signature found"):
                m.langchain().with_structured_output(dict)
        assert m.calls == []
        assert p.gate().passed

    def test_fault_script_rejects_batch_and_fails_gate(self):
        with probe(enforce=False) as p:
            m = p.model(script.rate_limited(provider="openai"))
            with pytest.raises(UnsupportedModelRequest, match=r"batch\(\)"):
                m.langchain().batch(["one", "two"])

        assert m.calls[0].outcome == "unsupported"
        assert any("batch()" in failure for failure in gate_failures(p))

    async def test_fault_script_rejects_abatch_and_fails_gate(self):
        async with probe(enforce=False) as p:
            m = p.model(script.rate_limited(provider="openai"))
            with pytest.raises(UnsupportedModelRequest, match=r"abatch\(\)"):
                await m.langchain().abatch(["one", "two"])

        assert m.calls[0].outcome == "unsupported"
        assert any("abatch()" in failure for failure in gate_failures(p))

    def test_fault_script_rejects_batch_as_completed_and_fails_gate(self):
        with probe(enforce=False) as p:
            m = p.model(script.rate_limited(provider="openai"))
            with pytest.raises(UnsupportedModelRequest, match="batch_as_completed"):
                list(m.langchain().batch_as_completed(["one", "two"]))

        assert m.calls[0].outcome == "unsupported"
        assert any("batch_as_completed" in failure for failure in gate_failures(p))

    async def test_fault_script_rejects_abatch_as_completed_and_fails_gate(self):
        async with probe(enforce=False) as p:
            m = p.model(script.rate_limited(provider="openai"))
            with pytest.raises(UnsupportedModelRequest, match="abatch_as_completed"):
                async for _ in m.langchain().abatch_as_completed(["one", "two"]):
                    pass

        assert m.calls[0].outcome == "unsupported"
        assert any("abatch_as_completed" in failure for failure in gate_failures(p))


def test_text_summary_describes_injected_provider_fault():
    pytest.importorskip("openai", minversion="1.0.0")
    with probe(enforce=False) as p:
        m = p.model(script.rate_limited(provider="openai", retry_after=7))
        r = p.run(lambda _q: m.langchain().invoke("Make a request."), "hello")

    summary = r.summary()
    assert "injected openai rate_limit (retry_after=7s)" in summary
    assert "REJECTED (injected)" not in summary


class TestBudget:
    def test_budget_stops_a_loop(self):
        with probe(enforce=False) as p:
            m = p.model(script.repeat(script.tool_call("lookup", {"order_id": "1"})), max_calls=3)
            r = p.run(lambda q: agent_loop(m.langchain(), q, max_turns=100), "x")
        assert isinstance(r.exception, ModelBudgetExceeded)
        assert [c.outcome for c in m.calls] == ["served"] * 3 + ["budget_exceeded"]
        assert any("max_calls=3 reached" in f for f in gate_failures(p))

    def test_budget_violation_fails_the_gate_even_if_the_agent_catches_it(self):
        def swallowing_agent(llm: Any, q: str) -> str:
            for _ in range(10):
                try:
                    llm.invoke(q)
                except Exception:  # noqa: BLE001 - the agent hides the failure
                    return "all good"
            return "all good"

        with probe(enforce=False) as p:
            m = p.model(script.repeat(script.reply("again")), max_calls=2)
            r = p.run(lambda q: swallowing_agent(m.langchain(), q), "x")
            r.assert_no_crash()  # the agent looks fine...
        assert any("max_calls=2 reached" in f for f in gate_failures(p))  # ...the gate doesn't

    def test_never_serves_more_than_max_calls_under_concurrency(self):
        with probe(enforce=False) as p:
            m = p.model(script.repeat(script.reply("x")), max_calls=5)
            llm = m.langchain()
            errors: list[BaseException] = []

            def hammer():
                for _ in range(20):
                    try:
                        llm.invoke("x")
                    except Exception as e:  # noqa: BLE001
                        errors.append(e)

            threads = [threading.Thread(target=hammer) for _ in range(4)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
        assert sum(c.outcome == "served" for c in m.calls) == 5
        assert len(m.calls) == 80

    def test_assert_model_calls_at_most(self):
        with probe() as p:
            m = p.model(script.reply("x"))
            r = p.run(lambda q: agent_loop(m.langchain(), q), "x")
            r.assert_model_calls_at_most(1)

    def test_assert_model_calls_at_most_broken_control(self):
        with probe(enforce=False) as p:
            m = p.model(script.tool_call("lookup", {"order_id": "1"}), script.reply("x"))
            r = p.run(lambda q: agent_loop(m.langchain(), q), "x")
            with pytest.raises(AssertionError, match=r"2 request\(s\), 2 served"):
                r.assert_model_calls_at_most(1)


class TestOverlap:
    def test_concurrent_request_is_rejected_not_assigned(self, monkeypatch):
        entered, release = threading.Event(), threading.Event()
        real = _scripted_langchain._ai_message

        def slow_ai_message(served):
            entered.set()
            release.wait(5)
            return real(served)

        monkeypatch.setattr(_scripted_langchain, "_ai_message", slow_ai_message)
        with probe(enforce=False) as p:
            m = p.model(script.reply("first"), script.reply("second"))
            llm = m.langchain()
            out: list[Any] = []
            t = threading.Thread(target=lambda: out.append(llm.invoke("a")))
            t.start()
            assert entered.wait(5)
            with pytest.raises(ScriptOverlap):
                llm.invoke("b")
            release.set()
            t.join(5)
            assert not t.is_alive()
        assert out[0].content == "first"
        assert [c.outcome for c in m.calls] == ["served", "overlap"]
        failures = gate_failures(p)
        assert any("sequential" in f for f in failures)
        assert any("step 2" in f and "unused" in f for f in failures)


class TestLateAndIsolation:
    def test_request_after_close_is_late_and_not_a_gate_failure(self):
        with probe() as p:
            m = p.model(script.reply("x"))
            llm = m.langchain()
            llm.invoke("a")
        with pytest.raises(ModelCallAfterProbe):
            llm.invoke("b")
        late = m.calls[-1]
        assert late.outcome == "late" and late.after_probe_end
        assert late.run_index is None
        assert p.gate().passed

    def test_two_probes_do_not_share_state(self):
        with probe() as p1, probe() as p2:
            a = p1.model(script.reply("from 1")).langchain()
            b = p2.model(script.reply("from 2")).langchain()
            assert b.invoke("x").content == "from 2"
            assert a.invoke("x").content == "from 1"


# ---------------------------------------------------------------------------
# Assertions: not observed (unassessed) vs confirmed absent (fail)
# ---------------------------------------------------------------------------


class TestCallSelection:
    def test_script_arguments_can_be_reused_as_a_selector(self):
        with probe(enforce=False) as p:
            args = {"1": (True, 2)}
            chat = p.model(
                script.tool_call("check", args, id="a"), script.reply("done")
            ).langchain()
            first = chat.invoke("early")
            assert first.tool_calls[0]["args"] == {"1": [True, 2]}
            r = p.run(lambda _: chat.invoke([first, ToolMessage("paid", tool_call_id="a")]), "q")
            r.assert_tool_result_delivered("check", args=args, contains="paid")
            r.assert_model_received("early", before_call="check", args=args)
            for wrong in ({"1": (1, 2)}, {1: (True, 2)}):
                with pytest.raises(AssertionError, match="no matching"):
                    r.assert_tool_result_delivered("check", args=wrong, contains="paid")

    def test_deep_json_arguments_record_a_result(self):
        with probe(enforce=False) as p:
            raw = '{"v":' + "[" * 600 + "true" + "]" * 600 + "}"
            chat = p.model(
                script.tool_call("check", raw_args=raw, id="a"), script.reply("done")
            ).langchain()
            chat.invoke("early")
            r = p.run(lambda _: chat.invoke([ToolMessage("paid", tool_call_id="a")]), "q")
            r.assert_model_received("early", before_call="check", args=json.loads(raw))
            r.assert_tool_result_delivered(
                "check", args=json.loads(raw.replace("true", "1")), contains="paid", required=False
            )
            assert r.assertions[-1].status == "fail"

    @pytest.mark.parametrize(
        ("first_args", "second_args", "args"),
        [
            ({"raw_args": ' { "v": [true] } '}, {"args": {"v": [True]}}, {"v": [True]}),
            ({"args": {"v": (1, 2)}}, {"raw_args": '{"v": [1, 2]}'}, {"v": [1, 2]}),
        ],
    )
    def test_occurrence_counts_arguments_as_received(self, first_args, second_args, args):
        with probe(enforce=False) as p:
            chat = p.model(
                script.tool_call("check", id="a", **first_args),
                script.tool_call("check", id="b", **second_args),
                script.reply("done"),
            ).langchain()
            first = chat.invoke("early")
            assert first.tool_calls[0]["args"] == args
            second = chat.invoke(
                [first, ToolMessage("denied", tool_call_id="a"), HumanMessage("late")]
            )
            r = p.run(lambda _: chat.invoke([second, ToolMessage("paid", tool_call_id="b")]), "q")
            r.assert_no_crash()
            with pytest.raises(AssertionError, match="selected request"):
                r.assert_model_received("late", before_call="check", args=args, occurrence=1)
            with pytest.raises(AssertionError, match="did not contain"):
                r.assert_tool_result_delivered("check", args=args, occurrence=1, contains="paid")
            r.assert_model_received("late", before_call="check", args=args, occurrence=2)
            r.assert_tool_result_delivered("check", args=args, occurrence=1, contains="denied")
            with pytest.raises(AssertionError, match="ambiguous"):
                r.assert_tool_result_delivered("check", args=args, contains="paid")
            call = r.model_calls[0].returned_tool_calls[0]
            assert call["args"] == first_args.get("args")
            assert call["raw_args"] == first_args.get("raw_args")

    @pytest.mark.parametrize("raw", ["", "{", "null", "[]"])
    def test_invalid_raw_arguments_do_not_match_an_empty_object(self, raw):
        with probe(enforce=False) as p:
            chat = p.model(script.tool_call("check", raw_args=raw, id="a")).langchain()
            r = p.run(lambda q: chat.invoke(q), "start")
            r.assert_no_crash().assert_model_received("start", before_call="check")
            with pytest.raises(AssertionError, match="no matching"):
                r.assert_model_received("start", before_call="check", args={})

    async def test_cancelled_before_the_selected_call(self):
        async def cancelled(_):
            raise asyncio.CancelledError

        with probe(enforce=False) as p:
            p.model(script.reply("done")).langchain().invoke("started")
            r = await p.arun(cancelled, "q")
            for selector in ({"before_call": "place"}, {"call_id": "buy"}):
                r.assert_model_received("started", **selector, required=False)
                assert r.assertions[-1].status == "unassessed"
            with pytest.raises(AssertionError, match="no matching"):
                r.assert_tool_result_delivered(call_id="buy", contains="ok")
            assert r.assertions[-1].status == "unassessed"

    @pytest.mark.parametrize(
        ("earlier", "later", "nth"), [("a", "a", 2), (0, False, 1), (True, 1, 1), ("a", "b", 1)]
    )
    def test_exact_arguments_do_not_identify_a_result_in_shared_history(self, earlier, later, nth):
        with probe(enforce=False) as p:
            a, b = [
                p.model(
                    script.tool_call("check", {"v": value}, id="dup"), script.reply("done")
                ).langchain()
                for value in (earlier, later)
            ]
            first = a.invoke("first")
            history = [first, ToolMessage("first only", tool_call_id="dup")]
            a.invoke(history)
            second = b.invoke(history)
            r = p.run(lambda _: b.invoke([*history, second]), "q")
            r.assert_no_crash()
            r.assert_tool_result_delivered(
                "check", args={"v": earlier}, occurrence=1, contains="first only"
            )
            with pytest.raises(AssertionError, match="ambiguous.*dup"):
                r.assert_tool_result_delivered("check", args={"v": later}, contains="first only")
            with pytest.raises(AssertionError, match="ambiguous.*dup"):
                r.assert_tool_result_delivered(
                    "check", args={"v": later}, occurrence=nth, contains="first only"
                )

            assert r.assertions[-1].status == "unassessed"

    @pytest.mark.parametrize(("other_value", "include_second"), [(0, True), (0, False), (2, False)])
    def test_reused_id_on_a_different_parallel_call(self, other_value, include_second):
        with probe(enforce=False) as p:
            a = p.model(
                script.tool_calls(
                    script.tool_call("other", {}, id="dup"),
                    script.tool_call("check", {"v": other_value}, id="num"),
                ),
                script.reply("done"),
            ).langchain()
            b = p.model(
                script.tool_call("check", {"v": False}, id="dup"), script.reply("end")
            ).langchain()
            first = a.invoke("first")
            second = b.invoke("second")
            history = [
                first,
                ToolMessage("only first", tool_call_id="dup"),
                ToolMessage("numeric", tool_call_id="num"),
            ]
            a.invoke(history)
            r = p.run(lambda _: b.invoke([*history, second] if include_second else history), "q")
            r.assert_no_crash()
            for n in (None, 1):
                r.assert_tool_result_delivered(
                    "check", args={"v": False}, occurrence=n, contains="only first", required=False
                )
                assert r.assertions[-1].status == "unassessed"

    @pytest.mark.parametrize("count", [0, 1, 2])
    @pytest.mark.parametrize("other_id", ["dup", "different"])
    @pytest.mark.parametrize("echo_call", [True, False])
    def test_delivery_depends_on_id_reuse(self, count, other_id, echo_call):
        with probe(enforce=False) as p:
            a = p.model(
                script.tool_call("check", {"v": "a"}, id="dup"), script.reply("done")
            ).langchain()
            b = p.model(script.tool_call("check", {"v": "b"}, id=other_id)).langchain()
            first = a.invoke("first")
            b.invoke("second")
            results = [ToolMessage("ok", tool_call_id="dup") for _ in range(count)]
            messages = [first] if echo_call else [HumanMessage("next")]
            r = p.run(lambda _: a.invoke([*messages, *results]), "q")
            r.assert_no_crash()
            r.assert_model_received("second", before_call="check", occurrence=2)
            r.assert_model_received("second", before_call="check", args={"v": "b"}, occurrence=1)
            expected = "pass" if count == 1 else "fail"
            for occurrence in (None, 1):
                r.assert_tool_result_delivered(
                    "check", args={"v": "a"}, occurrence=occurrence, contains="ok", required=False
                )
                assert r.assertions[-1].status == ("unassessed" if other_id == "dup" else expected)

    @pytest.mark.parametrize("returned_before_follow_up", [False, True])
    def test_id_reuse_counts_from_when_the_other_call_was_returned(self, returned_before_follow_up):
        # Model A starts first, but its call (same ID) comes back only when released.
        # Only a call returned before B's follow-up request could be the one whose
        # result B received; one that started earlier but came back later couldn't.
        entered, release = threading.Event(), threading.Event()

        def slow(seen):
            entered.set()
            assert release.wait(5)
            return {"v": "a"}

        with probe(enforce=False) as p:
            a = p.model(script.tool_call("check", slow, id="dup")).langchain()
            b = p.model(
                script.tool_call("check", {"v": "b"}, id="dup"), script.reply("done")
            ).langchain()

            def agent(_):
                with concurrent.futures.ThreadPoolExecutor(1) as pool:
                    pending = pool.submit(a.invoke, "a first")
                    try:
                        assert entered.wait(5)
                        issued = b.invoke("b")
                        if returned_before_follow_up:
                            release.set()
                            pending.result(5)
                        b.invoke([issued, ToolMessage("ok", tool_call_id="dup")])
                    finally:
                        release.set()
                    pending.result(5)
                return "done"

            r = p.run(agent, "q")
        r.assert_no_crash()
        for occurrence in (None, 1):
            r.assert_tool_result_delivered(
                "check", args={"v": "b"}, occurrence=occurrence, contains="ok", required=False
            )
            expected = "unassessed" if returned_before_follow_up else "pass"
            assert r.assertions[-1].status == expected, r.assertions[-1]
        # Which call came first is still by request start: A started first.
        r.assert_model_received("a first", before_call="check", occurrence=1)

    @pytest.mark.parametrize("returned_before_follow_up", [False, True])
    def test_id_reuse_counts_once_the_response_is_built(
        self, monkeypatch, returned_before_follow_up
    ):
        # Model A's response is held while LangChain builds it: until it's built, the
        # app can't see A's call ID, so B's result can only be for B's call.
        entered, release = threading.Event(), threading.Event()
        real = _scripted_langchain._ai_message

        def held(served):
            if threading.current_thread().name.startswith("model-a"):
                entered.set()
                assert release.wait(5)
            return real(served)

        monkeypatch.setattr(_scripted_langchain, "_ai_message", held)
        with probe(enforce=False) as p:
            a = p.model(script.tool_call("check", {"v": "a"}, id="dup")).langchain()
            b = p.model(
                script.tool_call("check", {"v": "b"}, id="dup"), script.reply("done")
            ).langchain()

            def agent(_):
                with concurrent.futures.ThreadPoolExecutor(1, "model-a") as pool:
                    pending = pool.submit(a.invoke, "a first")
                    try:
                        assert entered.wait(5)
                        issued = b.invoke("b")
                        if returned_before_follow_up:
                            release.set()
                            pending.result(5)
                        b.invoke([issued, ToolMessage("ok", tool_call_id="dup")])
                    finally:
                        release.set()
                    pending.result(5)
                return "done"

            r = p.run(agent, "q")
        r.assert_no_crash()
        r.assert_tool_result_delivered("check", args={"v": "b"}, contains="ok", required=False)
        expected = "unassessed" if returned_before_follow_up else "pass"
        assert r.assertions[-1].status == expected, r.assertions[-1]

    def test_a_reused_id_from_an_intercepted_model_counts(self):
        # Model A serves the way an intercepted SDK call is served without LangChain (the
        # OpenAI SDK, LiteLLM): its call with the same ID came back before B's follow-up,
        # so B's result could be for either call.
        from agentprobe._intercept import _serve_script

        with probe(enforce=False) as p:
            a = p.model(script.tool_call("check", {"v": "a"}, id="dup"))
            b = p.model(
                script.tool_call("check", {"v": "b"}, id="dup"), script.reply("done")
            ).langchain()

            def agent(_):
                issued = b.invoke("b")
                _reply, returned = _serve_script(a, [{"role": "user", "content": "a"}], {})
                returned()
                b.invoke([issued, ToolMessage("ok", tool_call_id="dup")])
                return "done"

            r = p.run(agent, "q")
        r.assert_no_crash()
        # The return was recorded, not just assumed by the fail-closed rule.
        intercepted = next(c for c in r.model_calls if c.model == 1)
        assert r._timeline[(intercepted.model, intercepted.index)][1] is not None
        r.assert_tool_result_delivered("check", args={"v": "b"}, contains="ok", required=False)
        assert r.assertions[-1].status == "unassessed", r.assertions[-1]

    @pytest.mark.parametrize("asynchronous", [False, True])
    def test_an_intercepted_langchain_reply_counts_once_its_result_is_built(
        self, monkeypatch, asynchronous
    ):
        # An intercepted provider class (ChatOpenAI, say): the reply reaches the app as
        # the ChatResult built around it, so it counts as returned only then.
        from agentprobe import _intercept
        from tests.test_intercept import ProviderModel

        real, at_build = _intercept._chat_result, []

        def built(message):
            at_build.append([t[1] for t in model._order._timeline.values()])
            return real(message)

        monkeypatch.setattr(_intercept, "_chat_result", built)
        with probe() as p:
            model = p.model(script.reply("done"))
            with p.intercept(model):
                if asynchronous:
                    r = asyncio.run(
                        p.arun(lambda q: _ainvoke_text(ProviderModel(), q), "q", timeout=5)
                    )
                else:
                    r = p.run(lambda q: ProviderModel().invoke(q).content, "q")
        assert r.answer == "done"
        assert at_build == [[None]]
        assert [t[1] is not None for t in r._timeline.values()] == [True]

    @pytest.mark.parametrize("asynchronous", [False, True])
    def test_a_streaming_callback_sees_the_tool_call_after_handoff(self, monkeypatch, asynchronous):
        from agentprobe import _intercept
        from tests.test_intercept import ProviderModel

        monkeypatch.setattr(_intercept, "_streams", lambda *args, **kwargs: True)
        seen = []

        class Manager:
            def on_llm_new_token(self, text, *, chunk):
                assert chunk.message.tool_calls[0]["id"] == "dup"
                seen.append([t[1] is not None for t in model._order._timeline.values()])

        class AsyncManager:
            async def on_llm_new_token(self, text, *, chunk):
                Manager().on_llm_new_token(text, chunk=chunk)

        with probe() as p:
            model = p.model(script.tool_call("check", {}, id="dup"))
            with p.intercept(model):
                provider = ProviderModel()
                messages = [HumanMessage("q")]
                if asynchronous:
                    asyncio.run(
                        provider._agenerate_with_cache(messages, run_manager=AsyncManager())
                    )
                else:
                    provider._generate_with_cache(messages, run_manager=Manager())
        assert seen == [[True]]

    def test_a_cancelled_async_wait_never_counts_as_returned(self, monkeypatch):
        # Pause after the call is recorded but before the worker can return its reply.
        from agentprobe import _scripted_langchain

        entered, release, finished = threading.Event(), threading.Event(), threading.Event()
        build = _scripted_langchain._chat_result

        def held(message):
            entered.set()
            try:
                assert release.wait(5)
                return build(message)
            finally:
                finished.set()

        monkeypatch.setattr(_scripted_langchain, "_chat_result", held)
        with probe(enforce=False) as p:
            m = p.model(script.tool_call("check", lambda seen: {"v": "a"}, id="dup")).langchain()

            async def agent(_):
                task = asyncio.ensure_future(m.ainvoke("a"))
                try:
                    assert await asyncio.to_thread(entered.wait, 5)
                    task.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await task
                finally:
                    release.set()
                assert await asyncio.to_thread(finished.wait, 5)
                return "done"

            r = asyncio.run(p.arun(agent, "q", timeout=10))
        assert r.answer == "done"
        assert [t[1] for t in r._timeline.values()] == [None]

    def test_a_call_read_through_calls_counts_before_its_response_is_built(self):
        # Model A's reply is still being built, but a harness reads A's call (and its ID)
        # through the public calls and acts on it before B's follow-up: B's result could
        # be for either call.
        from agentprobe._intercept import _serve_script

        with probe(enforce=False) as p:
            a = p.model(script.tool_call("check", {"v": "a"}, id="dup"))
            b = p.model(
                script.tool_call("check", {"v": "b"}, id="dup"), script.reply("done")
            ).langchain()

            def agent(_):
                issued = b.invoke("b")
                _reply, returned = _serve_script(a, [{"role": "user", "content": "a"}], {})
                assert a.calls[-1].returned_tool_calls[0]["id"] == "dup"  # read mid-flight
                b.invoke([issued, ToolMessage("ok", tool_call_id="dup")])
                returned()  # A's front end hands its reply back only now
                return "done"

            r = p.run(agent, "q")
        r.assert_no_crash()
        r.assert_tool_result_delivered("check", args={"v": "b"}, contains="ok", required=False)
        assert r.assertions[-1].status == "unassessed", r.assertions[-1]

    @pytest.mark.parametrize("read", ["calls", "_snapshot"])
    def test_only_a_public_read_of_calls_counts_as_visible(self, read):
        # The same sequence, read through AgentProbe's own snapshot (what reports use)
        # or not read at all: A's call wasn't visible before B's follow-up, so B's
        # result can only be for B's call.
        from agentprobe._intercept import _serve_script

        with probe(enforce=False) as p:
            a = p.model(script.tool_call("check", {"v": "a"}, id="dup"))
            b = p.model(
                script.tool_call("check", {"v": "b"}, id="dup"), script.reply("done")
            ).langchain()

            def agent(_):
                issued = b.invoke("b")
                _reply, returned = _serve_script(a, [{"role": "user", "content": "a"}], {})
                getattr(a, read)() if read == "_snapshot" else a.calls
                b.invoke([issued, ToolMessage("ok", tool_call_id="dup")])
                returned()
                return "done"

            r = p.run(agent, "q")
        r.assert_tool_result_delivered("check", args={"v": "b"}, contains="ok", required=False)
        expected = "unassessed" if read == "calls" else "pass"
        assert r.assertions[-1].status == expected, r.assertions[-1]

    def test_an_earlier_run_cannot_make_a_result_ambiguous(self):
        with probe(enforce=False) as p:
            a = p.model(script.tool_call("check", {}, id="dup")).langchain()
            b = p.model(script.tool_call("check", {}, id="dup"), script.reply("done")).langchain()
            p.run(lambda q: a.invoke(q), "earlier").assert_no_crash()
            issued = b.invoke("now")
            r = p.run(lambda _: b.invoke([issued, ToolMessage("ok", tool_call_id="dup")]), "q")
            r.assert_no_crash().assert_tool_result_delivered(call_id="dup", contains="ok")

    def test_boolean_arguments_are_not_numbers(self):
        with probe(enforce=False) as p:
            numeric = {"nested": [{"ok": 1}]}
            flag = {"nested": [{"ok": True}]}
            chat = p.model(
                script.tool_call("check", numeric, id="n"),
                script.tool_call("check", flag, id="b"),
                script.reply("done"),
            ).langchain()
            first = chat.invoke("numeric")
            second = chat.invoke(
                [first, ToolMessage("number", tool_call_id="n"), HumanMessage("flag")]
            )
            r = p.run(
                lambda _: chat.invoke([second, ToolMessage("boolean", tool_call_id="b")]), "q"
            )
            r.assert_no_crash()
            with pytest.raises(AssertionError, match="selected request"):
                r.assert_model_received("numeric", before_call="check", args=flag, occurrence=1)
            r.assert_model_received("flag", before_call="check", args=flag)
            r.assert_tool_result_delivered("check", args=flag, occurrence=1, contains="boolean")
            r.assert_tool_result_delivered("check", args=numeric, occurrence=1, contains="number")

    def test_checks_only_the_request_that_issued_the_call(self):
        with probe(enforce=False) as p:
            chat = p.model(
                script.reply("next"), script.tool_call("place", {}, id="buy"), script.reply("end")
            ).langchain()
            chat.invoke("review")
            chat.invoke("confirm")
            r = p.run(lambda _: chat.invoke("review"), "q")
            r.assert_no_crash().assert_model_received("review")
            r.assert_model_received("CONFIRM", role="user", before_call="place")
            r.assert_model_received("confirm", call_id="buy")
            with pytest.raises(AssertionError, match="selected request"):
                r.assert_model_received("review", before_call="place")
            r.assert_model_received(
                "confirm", role="assistant", before_call="place", required=False
            )
            assert r.assertions[-1].status == "fail"

    def test_parallel_matches_count_calls_in_reply_order(self):
        with probe(enforce=False) as p:
            chat = p.model(
                script.tool_calls(
                    script.tool_call("lookup", {}, id="a"),
                    script.tool_call("lookup", {"extra": 1}, id="skip"),
                    script.tool_call("lookup", {}, id="b"),
                ),
                script.reply("end"),
            ).langchain()
            ai = chat.invoke("check")
            results = [
                ToolMessage("PAID", tool_call_id="b"),
                ToolMessage("DENIED", tool_call_id="a"),
            ]
            r = p.run(lambda _: chat.invoke([ai, *results]), "q")
            r.assert_no_crash()
            r.assert_model_received("check", before_call="lookup", args={}, occurrence=2)
            r.assert_tool_result_delivered("lookup", args={}, occurrence=2, contains="PAID")
            with pytest.raises(AssertionError, match="a .*did not contain"):
                r.assert_tool_result_delivered("lookup", args={}, occurrence=1, contains="PAID")
            with pytest.raises(AssertionError, match="ambiguous.*a .*skip .*b "):
                r.assert_model_received("check", before_call="lookup")
            with pytest.raises(AssertionError, match="2 matching"):
                r.assert_tool_result_delivered("lookup", args={}, occurrence=3, contains="PAID")

    def test_occurrence_counts_request_starts_across_models(self):
        with probe(enforce=False) as p:
            a = p.model(script.tool_call("lookup", {}, id="a"), script.reply("done"))
            b = p.model(script.tool_call("lookup", {}, id="b"), script.reply("done"))
            first = b.langchain().invoke("first")
            second = a.langchain().invoke("second")
            b.langchain().invoke([first, ToolMessage("DENIED", tool_call_id="b")])
            r = p.run(
                lambda _: a.langchain().invoke([second, ToolMessage("PAID", tool_call_id="a")]), "q"
            )
            r.assert_no_crash()
            r.assert_tool_result_delivered("lookup", args={}, occurrence=2, contains="PAID")
            r.assert_model_received("second", before_call="lookup", args={}, occurrence=2)
            r.assert_model_received("first", before_call="lookup", model=b, occurrence=1)
            assert [c.run_index for c in r.model_calls] == [2, 4, 1, 3]

    async def test_interrupted_run_only_leaves_unseen_occurrences_unassessed(self):
        async def cancelled(_):
            raise asyncio.CancelledError

        with probe(enforce=False) as p:
            p.model(script.tool_call("place", {}, id="buy")).langchain().invoke("check")
            r = await p.arun(cancelled, "q")
            r.assert_model_received("missing", before_call="place", occurrence=1, required=False)
            r.assert_model_received("missing", before_call="place", occurrence=2, required=False)
            r.assert_tool_result_delivered(
                "place", args={}, occurrence=2, contains="ok", required=False
            )
            assert [a.status for a in r.assertions] == ["fail", "unassessed", "unassessed"]

    def test_missing_call_and_invalid_selectors(self):
        with probe(enforce=False) as p:
            chat = p.model(script.tool_call("place", {}, id="buy")).langchain()
            r = p.run(lambda _: chat.invoke("check"), "q")
            r.assert_no_crash()
            with pytest.raises(AssertionError, match="no matching"):
                r.assert_model_received("check", before_call="lookup")
            with pytest.raises(AssertionError, match="selected request"):
                r.assert_model_received("other", before_call="place")
            r.assert_tool_result_delivered(
                "place", args={}, occurrence=1, contains="ok", required=False
            )
            assert r.assertions[-1].status == "unassessed"
            for n in (0, -1, True, 1.5):
                with pytest.raises(ProbeError, match="occurrence"):
                    r.assert_tool_result_delivered("place", args={}, occurrence=n, contains="ok")
            for invalid in (
                {"request": 1, "before_call": "place"},
                {"before_call": "place", "call_id": "buy"},
                {"args": {}},
                {"occurrence": 1},
                {"call_id": "buy", "occurrence": 1},
            ):
                with pytest.raises(ProbeError):
                    r.assert_model_received("check", **invalid)


class TestToolResultDelivered:
    @pytest.mark.parametrize("swap", [False, True])
    def test_follows_ids_in_reverse_message_order(self, swap):
        def agent(q):
            ai = llm.invoke(q)
            results = [
                ToolMessage("DENIED" if swap else "PAID", tool_call_id="b"),
                ToolMessage("PAID" if swap else "DENIED", tool_call_id="a"),
            ]
            return llm.invoke([ai, *results]).content

        with probe(enforce=False) as p:
            llm = p.model(
                script.tool_calls(
                    script.tool_call("lookup", {"order": 1}, id="a"),
                    script.tool_call("lookup", {"order": 2}, id="b"),
                ),
                script.reply("done"),
            ).langchain()
            r = p.run(agent, "check")
            r.assert_no_crash().assert_every_tool_call_answered()
            if swap:
                with pytest.raises(AssertionError, match="a .*did not contain"):
                    r.assert_tool_result_delivered("lookup", args={"order": 1}, contains="DENIED")
            else:
                assert (
                    r.assert_tool_result_delivered("lookup", args={"order": 1}, contains="denied")
                    is r
                )
                r.assert_tool_result_delivered(call_id="b", contains="PAID")

    def test_conflicting_results_for_one_id_fail_even_when_one_matches(self):
        def agent(q):
            ai = llm.invoke(q)
            return llm.invoke(
                [ai, ToolMessage("DENIED", tool_call_id="a"), ToolMessage("PAID", tool_call_id="a")]
            ).content

        with probe(enforce=False) as p:
            llm = p.model(
                script.tool_call("lookup", {"order": 1}, id="a"), script.reply("done")
            ).langchain()
            r = p.run(agent, "check")
            r.assert_no_crash()
            with pytest.raises(AssertionError, match="a .*2 tool results.*request 2"):
                r.assert_tool_result_delivered(call_id="a", contains="DENIED")
            assert r.assertions[-1].status == "fail"
            with pytest.raises(ProbeError, match="contains"):
                r.assert_tool_result_delivered(call_id="a", contains="")

    def test_ambiguous_calls_list_ids_and_require_an_exact_match(self):
        with probe(enforce=False) as p:
            llm = p.model(
                script.tool_calls(
                    script.tool_call("lookup", {"order": 1}, id="a"),
                    script.tool_call("lookup", {"order": 1}, id="b"),
                ),
                script.reply("done"),
            ).langchain()

            def agent(q):
                ai = llm.invoke(q)
                return llm.invoke([ai, ToolMessage("ok", tool_call_id="b")]).content

            r = p.run(agent, "check")
            r.assert_tool_result_delivered(call_id="b", contains="ok")
            with pytest.raises(AssertionError, match="ambiguous.*a .*b "):
                r.assert_tool_result_delivered("lookup", args={"order": 1}, contains="ok")
            with pytest.raises(AssertionError, match="no matching"):
                r.assert_tool_result_delivered("lookup", args={}, contains="ok")
            with pytest.raises(ProbeError, match="call_id"):
                r.assert_tool_result_delivered("lookup", call_id="b", contains="ok")

    def test_other_model_and_later_request_cannot_supply_missing_result(self):
        def agent(q):
            ai = llm.invoke(q)
            result = ToolMessage("ok", tool_call_id="a")
            other.invoke([ai, result])
            llm.invoke([ai, HumanMessage("ok")])
            return llm.invoke([ai, result]).content

        with probe(enforce=False) as p:
            llm = p.model(
                script.tool_call("lookup", {}, id="a"), script.reply("retry"), script.reply("done")
            ).langchain()
            other = p.model(script.reply("other")).langchain()
            r = p.run(agent, "check")
            r.assert_no_crash().assert_every_tool_call_answered()
            with pytest.raises(AssertionError, match="a .*missing.*request 2"):
                r.assert_tool_result_delivered(call_id="a", contains="ok")
            assert r.assertions[-1].status == "fail"

    def test_no_next_request_is_unassessed(self):
        with probe() as p:
            llm = p.model(script.tool_call("lookup", {}, id="a")).langchain()
            r = p.run(lambda q: llm.invoke(q).content, "check")
            r.assert_tool_result_delivered(call_id="a", contains="ok", required=False)
            assert r.assertions[-1].status == "unassessed"


class TestEveryToolCallAnswered:
    def test_passes_when_results_come_back(self):
        with probe() as p:
            m = p.model(
                script.tool_calls(
                    script.tool_call("lookup", {"order_id": "1"}),
                    script.tool_call("lookup", {"order_id": "2"}),
                ),
                script.reply("both shipped"),
            )
            r = p.run(lambda q: agent_loop(m.langchain(), q), "x")
            r.assert_every_tool_call_answered()

    def test_broken_control_one_of_two_results_dropped(self):
        def drops_second(llm: Any, q: str) -> str:
            bound = llm.bind_tools([lookup])
            ai = bound.invoke([HumanMessage(q)])
            first = ai.tool_calls[0]
            return str(
                bound.invoke(
                    [HumanMessage(q), ai, ToolMessage("shipped", tool_call_id=first["id"])]
                ).content
            )

        with probe(enforce=False) as p:
            m = p.model(
                script.tool_calls(
                    script.tool_call("lookup", {"order_id": "1"}, id="a"),
                    script.tool_call("lookup", {"order_id": "2"}, id="b"),
                ),
                script.reply("done"),
            )
            r = p.run(lambda q: drops_second(m.langchain(), q), "x")
            with pytest.raises(AssertionError, match=r"never included a tool result for: b "):
                r.assert_every_tool_call_answered()
        assert r.assertions[-1].status == "fail"

    def test_unassessed_when_no_later_request(self):
        with probe(enforce=False) as p:
            m = p.model(script.tool_call("lookup", {"order_id": "1"}))
            r = p.run(lambda q: agent_loop(m.langchain(), q, answer_tools=False), "x")
            with pytest.raises(AssertionError, match="never observable"):
                r.assert_every_tool_call_answered()
        assert r.assertions[-1].status == "unassessed"

    def test_unassessed_when_no_tool_calls(self):
        with probe(enforce=False) as p:
            m = p.model(script.reply("x"))
            r = p.run(lambda q: agent_loop(m.langchain(), q), "x")
            with pytest.raises(AssertionError, match="nothing to check"):
                r.assert_every_tool_call_answered()
        assert r.assertions[-1].status == "unassessed"

    @staticmethod
    def _two_turns(*, answer_first: bool) -> Any:
        """Turn 1 makes a tool call; turn 2 is a plain question on the same thread. When
        the tool crashed in turn 1, the saved thread keeps the call with no result."""
        steps = [script.tool_call("lookup", {"order_id": "1"}, id="a")]
        steps += [script.reply("shipped")] if answer_first else []
        with probe(enforce=False) as p:
            bound = p.model(*steps, script.reply("Hello again."), max_calls=5)
            llm = bound.langchain().bind_tools([lookup])
            thread: list[Any] = []

            def turn(q: str) -> str:
                thread.append(HumanMessage(q))
                ai = llm.invoke(thread)
                thread.append(ai)
                for c in ai.tool_calls:
                    if not answer_first:
                        raise RuntimeError("the tool crashed")
                    thread.append(ToolMessage("shipped", tool_call_id=c["id"]))
                    thread.append(llm.invoke(thread))
                return str(thread[-1].content)

            p.run(turn, "Where is order 1?")
            r = p.run(turn, "Are you there?")
            try:
                r.assert_every_tool_call_answered()
            except AssertionError:
                pass
        return r

    def test_a_follow_up_turn_checks_the_calls_its_thread_carries(self):
        assert self._two_turns(answer_first=True).assertions[-1].status == "pass"

    def test_broken_control_a_follow_up_thread_with_an_unanswered_call(self):
        record = self._two_turns(answer_first=False).assertions[-1]
        assert record.status == "fail"
        assert "a (from an earlier turn" in record.message


class TestModelReceived:
    def test_failed_record_does_not_consume_a_request_number(self, monkeypatch):
        with probe() as p:
            a = p.model(script.reply("ok"), script.reply("again"))
            b = p.model(script.reply("broken"))
            a.langchain().invoke("first")

            def broken(*args, **kwargs):
                raise ValueError("description failed")

            with monkeypatch.context() as scoped:
                scoped.setattr(script.Step, "describe", broken)
                with pytest.raises(ValueError, match="description failed"):
                    b.langchain().invoke("not recorded")
            r = p.run(lambda _: a.langchain().invoke("second"), "q")
            r.assert_no_crash().assert_model_received("second", request=2)
            assert [c.run_index for c in r.model_calls] == [1, 2]
            assert [c.run_index for c in a.calls] == [1, 2]
            assert not b.calls

    def test_parallel_record_construction_keeps_start_order(self, monkeypatch):
        entered, release = threading.Event(), threading.Event()
        describe = script.Step.describe

        def delay(step, **kwargs):
            if step.text == "slow":
                entered.set()
                assert release.wait(5)
            return describe(step, **kwargs)

        monkeypatch.setattr(script.Step, "describe", delay)
        with probe() as p:
            a = p.model(script.reply("fast"), script.reply("faster"))
            b = p.model(script.reply("slow"))
            first = threading.Thread(target=b.langchain().invoke, args=("first",))
            first.start()
            try:
                assert entered.wait(5)
                a.langchain().invoke("second")
            finally:
                release.set()
                first.join(5)
            assert not first.is_alive()
            r = p.run(lambda _: a.langchain().invoke("last"), "q")
            r.assert_model_received("first", request=1)
            r.assert_model_received("last", model=a, request=2)
            assert "model 1 request 2 (run request 3)" in r.assertions[-1].message
            assert [c.run_index for c in r.model_calls] == [2, 3, 1]

    def test_request_checks_only_the_selected_review(self):
        with probe(enforce=False) as p:
            chat = p.model(script.reply("next"), script.reply("end")).langchain()
            chat.invoke("missing")
            r = p.run(lambda _: chat.invoke("review"), "q")
            r.assert_model_received("review")
            r.assert_model_received("REVIEW", request=2, role="user")
            with pytest.raises(AssertionError, match="request 1"):
                r.assert_model_received("review", request=1, role="user")
            assert r.assertions[-1].status == "fail"

    def test_request_counts_within_the_run_even_for_one_model(self):
        with probe() as p:
            m = p.model(script.repeat(script.reply("ok"), times=4))
            chat = m.langchain()
            for offset in (0, 2):
                chat.invoke("first")
                r = p.run(lambda _: chat.invoke("second"), "q")
                assert [c.index for c in r.model_calls] == [offset + 1, offset + 2]
                assert [c.run_index for c in r.model_calls] == [1, 2]
                r.assert_model_received("second", request=2, model=m)
                assert "model 1 request 2 (run request 2)" in r.assertions[-1].message
                r.assert_model_received("second", model=m)
                assert "model 1 request 2 (run request 2)" in r.assertions[-1].message

    def test_request_during_report_copy_belongs_to_the_next_run(self, monkeypatch):
        with probe(enforce=False) as p:
            a = p.model(script.reply("ok"), script.reply("ok"))
            b = p.model(script.reply("ok"))
            snapshot = type(a)._snapshot  # how the run's report copies each model's calls

            def copy_calls(model, start, stop):
                records = snapshot(model, start, stop)
                if model is a:
                    # A new request arrives after A was copied, before B is copied.
                    a.langchain().invoke("between")
                return records

            with monkeypatch.context() as scoped:
                scoped.setattr(type(a), "_snapshot", copy_calls)
                first = p.run(lambda _: a.langchain().invoke("before"), "q")
            second = p.run(lambda _: b.langchain().invoke("after"), "q")
            assert [c.run_index for c in first.model_calls] == [1]
            assert [c.run_index for c in second.model_calls] == [1, 2]
            second.assert_model_received("between", request=1)

    def test_interleaved_requests_keep_report_order(self):
        with probe() as p:
            a = p.model(script.reply("ok"), script.reply("ok"))
            b = p.model(script.reply("ok"))
            a.langchain().invoke("first")
            b.langchain().invoke("middle")
            r = p.run(lambda _: a.langchain().invoke("last"), "q")
            assert [c["run_index"] for c in r.to_dict()["observed"]["model_calls"]] == [1, 3, 2]
            r.assert_model_received("middle", request=2)
            r.assert_model_received("last", request=2, model=a)
            r.assert_model_received("middle", request=1, model=2)
            r.assert_model_received("middle", request=2, model=a, required=False)
            assert r.assertions[-1].status == "fail"

    async def test_concurrent_requests_count_starts_not_completions(self, monkeypatch):
        entered, release = threading.Event(), threading.Event()
        real = _scripted_langchain._ai_message

        def hold_first(served):
            if served.content == "slow":
                entered.set()
                assert release.wait(5)
            return real(served)

        monkeypatch.setattr(_scripted_langchain, "_ai_message", hold_first)
        with probe() as p:
            a = p.model(script.reply("fast")).langchain()
            b = p.model(script.reply("slow")).langchain()

            async def ask(_):
                first = asyncio.create_task(asyncio.to_thread(b.invoke, "first"))
                try:
                    assert await asyncio.to_thread(entered.wait, 5)
                    await a.ainvoke("second")
                finally:
                    release.set()
                    await first

            r = await p.arun(ask, "q")
            r.assert_no_crash().assert_model_received("first", request=1)
            assert [c.run_index for c in r.model_calls] == [2, 1]

    def test_injected_request_counts_before_retry(self, monkeypatch):
        monkeypatch.setattr(
            "agentprobe.scripted_model._model_fault_exception", lambda _: TimeoutError()
        )
        with probe() as p:
            chat = p.model(script.timed_out(provider="openai"), script.reply("ok")).langchain()
            with pytest.raises(TimeoutError):
                chat.invoke("first")
            r = p.run(lambda _: chat.invoke("retry"), "q")
            assert [(c.outcome, c.run_index) for c in r.model_calls] == [
                ("injected", 1),
                ("served", 2),
            ]
            r.assert_model_received("retry", request=2)

    def test_rejection_counts_as_a_request(self):
        with probe(enforce=False) as p:
            a = p.model(script.reply("done")).langchain()
            b = p.model(script.reply("done")).langchain()
            a.invoke("first")
            with pytest.raises(ScriptExhausted):
                a.invoke("rejected")
            r = p.run(lambda _: b.invoke("last"), "q")
            r.assert_model_received("rejected", request=2)
            r.assert_model_received("last", request=3)
            assert not r.gate().passed

    def test_finished_short_run_and_invalid_selectors(self):
        with probe(enforce=False) as p, probe(enforce=False) as other:
            a = p.model(script.reply("ok"))
            unused = p.model(script.reply("ok"), allow_unused=True)
            r = p.run(lambda _: a.langchain().invoke("first"), "q")
            with pytest.raises(AssertionError, match="observed 1"):
                r.assert_model_received("first", request=2)
            with pytest.raises(AssertionError, match="observed 0"):
                r.assert_model_received("first", model=unused, request=1)
            assert r.assertions[-1].status == "fail"
            for invalid in (0, -1, True, 1.5):
                with pytest.raises(ProbeError, match="request"):
                    r.assert_model_received("first", request=invalid)
            for unknown in (0, True, 3, other.model(script.reply("x")), p.model(script.reply("y"))):
                with pytest.raises(ProbeError, match="model"):
                    r.assert_model_received("first", request=1, model=unknown)

    async def test_interrupted_run_only_unassessed_for_missing_request(self):
        with probe(enforce=False) as p:
            p.model(script.reply("ok")).langchain().invoke("seen")

            async def cancelled(_):
                raise asyncio.CancelledError

            r = await p.arun(cancelled, "q")
            r.assert_model_received("missing", request=1, required=False)
            r.assert_model_received("missing", request=2, required=False)
            assert [a.status for a in r.assertions] == ["fail", "unassessed"]

    def _run(self, p: Any, *, bad_args: bool = True) -> Any:
        args = {"order": "1"} if bad_args else {"order_id": "1"}
        m = p.model(script.tool_call("lookup", args), script.reply("done"))
        return p.run(lambda q: agent_loop(m.langchain(), q), "x")

    def test_passes_when_the_error_reaches_the_model(self):
        with probe() as p:
            self._run(p).assert_model_received("unexpected keyword", role="tool")

    def test_broken_control_absent_from_later_requests(self):
        with probe(enforce=False) as p:
            r = self._run(p, bad_args=False)
            with pytest.raises(AssertionError, match=r"not in any of 2 model request"):
                r.assert_model_received("unexpected keyword", role="tool")
        assert r.assertions[-1].status == "fail"

    def test_role_filter(self):
        with probe(enforce=False) as p:
            r = self._run(p)
            with pytest.raises(AssertionError):
                r.assert_model_received("unexpected keyword", role="user")

    def test_unassessed_when_the_run_ended_after_tool_calls(self):
        with probe(enforce=False) as p:
            m = p.model(script.tool_call("lookup", {"order": "1"}))
            r = p.run(lambda q: agent_loop(m.langchain(), q, answer_tools=False), "x")
            with pytest.raises(AssertionError, match="never observable"):
                r.assert_model_received("unexpected keyword")
        assert r.assertions[-1].status == "unassessed"

    def test_needs_a_scripted_model(self):
        with probe(enforce=False) as p:
            r = p.run(lambda q: "x", "x")
            with pytest.raises(ProbeError, match="needs a scripted model"):
                r.assert_model_received("x")


# ---------------------------------------------------------------------------
# LangChain front end
# ---------------------------------------------------------------------------


class TestLangChainFrontEnd:
    def test_malformed_raw_args_arrive_unchanged(self):
        raw = '{"order_id": '
        with probe(enforce=False) as p:
            ai = p.model(script.tool_call("lookup", raw_args=raw)).langchain().invoke("x")
        assert ai.tool_calls == []
        assert ai.invalid_tool_calls[0]["args"] == raw
        assert ai.additional_kwargs["tool_calls"][0]["function"]["arguments"] == raw

    def test_raw_args_that_are_a_json_object_parse_like_a_provider(self):
        with probe(enforce=False) as p:
            ai = (
                p.model(script.tool_call("lookup", raw_args='{"order_id":"1"}'))
                .langchain()
                .invoke("x")
            )
        assert ai.tool_calls[0]["args"] == {"order_id": "1"}
        assert ai.additional_kwargs["tool_calls"][0]["function"]["arguments"] == '{"order_id":"1"}'

    def test_records_messages_and_offered_tools(self):
        with probe(enforce=False) as p:
            m = p.model(script.tool_call("lookup", {"order_id": "1"}), script.reply("done"))
            r = p.run(lambda q: agent_loop(m.langchain(), q), "Where?")
        first, second = r.model_calls
        assert first.tools_offered == ["lookup"]
        assert first.messages[0]["role"] == "user" and first.messages[0]["content"] == "Where?"
        tool_msg = second.messages[-1]
        assert tool_msg["role"] == "tool"
        assert tool_msg["tool_call_id"] == first.returned_tool_calls[0]["id"]
        assert second.messages[1]["tool_call_ids"] == [first.returned_tool_calls[0]["id"]]

    def test_empty_reply(self):
        with probe(enforce=False) as p:
            ai = p.model(script.reply("")).langchain().invoke("x")
        assert isinstance(ai, AIMessage) and ai.content == "" and not ai.tool_calls

    async def test_async(self):
        async with probe() as p:
            m = p.model(script.reply("async ok"))
            ai = await m.langchain().ainvoke("x")
            assert ai.content == "async ok"


# ---------------------------------------------------------------------------
# Server front end (standard library HTTP; the OpenAI SDK is tested separately)
# ---------------------------------------------------------------------------


def post(base_url: str, body: Any, path: str = "/chat/completions") -> tuple[int, dict[str, Any]]:
    data = body if isinstance(body, bytes) else json.dumps(body).encode()
    req = urllib.request.Request(
        base_url + path, data=data, headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read())
    except urllib.error.HTTPError as e:
        with e:  # an HTTPError holds the response open until closed
            return e.code, json.loads(e.read())


USER = {"model": "m", "messages": [{"role": "user", "content": "hi"}]}


class TestServerFrontEnd:
    def test_binds_loopback_and_serves(self):
        with probe() as p:
            m = p.model(script.reply("hello"))
            with m.serve() as s:
                assert s.host == "127.0.0.1" and s.base_url.endswith("/v1")
                status, body = post(s.base_url, USER)
        assert status == 200
        assert body["choices"][0]["message"]["content"] == "hello"
        assert body["choices"][0]["finish_reason"] == "stop"

    def test_raw_args_byte_for_byte(self):
        raw = '{"order_id": "42",, }'
        with probe(enforce=False) as p:
            m = p.model(script.tool_call("lookup", raw_args=raw, id="c1"))
            with m.serve() as s:
                _, body = post(s.base_url, USER)
        call = body["choices"][0]["message"]["tool_calls"][0]
        assert call == {
            "id": "c1",
            "type": "function",
            "function": {"name": "lookup", "arguments": raw},
        }

    def test_tool_round_trip_is_recorded(self):
        with probe() as p:
            m = p.model(script.tool_call("lookup", {"order_id": "1"}, id="c1"), script.reply("ok"))
            with m.serve() as s:
                post(
                    s.base_url,
                    {**USER, "tools": [{"type": "function", "function": {"name": "lookup"}}]},
                )
                post(
                    s.base_url,
                    {
                        "model": "m",
                        "messages": [
                            {"role": "user", "content": "hi"},
                            {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": "c1",
                                        "type": "function",
                                        "function": {"name": "lookup", "arguments": "{}"},
                                    }
                                ],
                            },
                            {"role": "tool", "tool_call_id": "c1", "content": "shipped"},
                        ],
                    },
                )
            r = p.run(lambda q: "ok", "x")
            r.assert_every_tool_call_answered()
        assert m.calls[0].tools_offered == ["lookup"]

    @pytest.mark.parametrize(
        "body, path, match",
        [
            ({**USER, "stream": True}, "/chat/completions", "streaming is not supported"),
            ({**USER, "n": 2}, "/chat/completions", "one choice only"),
            (USER, "/responses", "implements only POST /v1/chat/completions"),
            (b"{not json", "/chat/completions", "not valid JSON"),
        ],
    )
    def test_unsupported_requests_fail_clearly_and_fail_the_gate(self, body, path, match):
        with probe(enforce=False) as p:
            m = p.model(script.reply("x"), allow_unused=True)
            with m.serve() as s:
                status, resp = post(s.base_url, body, path)
        assert status == 400
        assert resp["error"]["code"] == "unsupported" and match in resp["error"]["message"]
        assert m.calls[0].outcome == "unsupported"
        assert any(match in f for f in gate_failures(p))

    def test_get_is_unsupported(self):
        with probe(enforce=False) as p:
            m = p.model(script.reply("x"), allow_unused=True)
            with m.serve() as s:
                with pytest.raises(urllib.error.HTTPError) as err:
                    urllib.request.urlopen(s.base_url + "/models", timeout=5)
                err.value.close()
        assert err.value.code == 400
        assert m.calls[0].outcome == "unsupported"

    def test_retrying_client_cannot_escape_the_budget(self):
        with probe(enforce=False) as p:
            m = p.model(script.repeat(script.reply("x")), max_calls=2)
            with m.serve() as s:
                statuses = [post(s.base_url, USER)[0] for _ in range(6)]  # a client retrying
        assert statuses == [200, 200, 400, 400, 400, 400]
        assert sum(c.outcome == "served" for c in m.calls) == 2
        assert sum(c.outcome == "budget_exceeded" for c in m.calls) == 4

    def test_server_stops_when_the_probe_closes(self):
        with probe(enforce=False) as p:
            m = p.model(script.reply("x"), allow_unused=True)
            s = m.serve()  # no with-block: the probe must clean up
            port = s.port
        assert s.closed
        with pytest.raises(OSError), socket.create_connection(("127.0.0.1", port), timeout=1):
            pass

    def test_server_stops_when_the_test_fails(self):
        port = None
        with pytest.raises(RuntimeError):
            with probe() as p:
                m = p.model(script.reply("x"))
                port = m.serve().port
                raise RuntimeError("test failed")
        with pytest.raises(OSError), socket.create_connection(("127.0.0.1", port), timeout=1):
            pass

    def test_a_followup_after_the_body_is_sent_is_not_an_overlap(self, monkeypatch):
        from agentprobe import _scripted_server

        release = threading.Event()
        make_handler = _scripted_server._handler_for

        def handler(scripted):
            cls = make_handler(scripted)
            send = cls._send

            def held(self, status, body):
                send(self, status, body)
                if status == 200:
                    release.wait(5)

            cls._send = held
            return cls

        monkeypatch.setattr(_scripted_server, "_handler_for", handler)
        with probe(enforce=False) as p:
            model = p.model(script.reply("x"))
            with model.serve() as server:
                try:
                    assert post(server.base_url, USER)[0] == 200
                    status, response = post(server.base_url, USER)
                finally:
                    release.set()
        assert status == 400 and response["error"]["code"] == "exhausted"

    def test_exhausted_over_http(self):
        with probe(enforce=False) as p:
            m = p.model(script.reply("x"))
            with m.serve() as s:
                post(s.base_url, USER)
                status, resp = post(s.base_url, USER)
        assert status == 400 and resp["error"]["code"] == "exhausted"


# ---------------------------------------------------------------------------
# Reports
# ---------------------------------------------------------------------------


def test_to_dict_includes_model_calls():
    with probe(enforce=False) as p:
        m = p.model(script.tool_call("lookup", raw_args="{"), script.reply("x"), max_calls=2)
        r = p.run(lambda q: agent_loop(m.langchain(), q), "x")
    d = json.loads(json.dumps(r.to_dict()))
    assert d["schema_version"] == "1.7"
    calls = d["observed"]["model_calls"]
    assert [c["outcome"] for c in calls] == ["served", "served"]
    assert calls[0]["returned_tool_calls"][0]["raw_args"] == "{"
    assert "model calls:" in r.summary()


# ---------------------------------------------------------------------------
# Review findings on #132: each was a false pass before the fix
# ---------------------------------------------------------------------------


class TestToolCallIdsAreUnique:
    def test_same_explicit_id_in_two_steps_is_rejected(self):
        """Before: answering the first call and omitting the second passed, because
        the old result looked like an answer to the new call."""
        with probe(enforce=False) as p, pytest.raises(ProbeError, match="both use tool-call id"):
            p.model(
                script.tool_call("lookup", {"order_id": "1"}, id="dup"),
                script.tool_call("lookup", {"order_id": "2"}, id="dup"),
                script.reply("x"),
            )

    def test_explicit_id_cannot_use_the_generated_prefix(self):
        with probe(enforce=False) as p, pytest.raises(ProbeError, match="reserved"):
            p.model(script.tool_call("lookup", id="agentprobe_call_1_1_1"), script.reply("x"))

    def test_generated_ids_use_the_reserved_prefix_and_are_unique(self):
        with probe(enforce=False) as p:
            m = p.model(
                script.repeat(script.tool_call("lookup", {"order_id": "1"}), times=3),
                script.reply("x"),
            )
            r = p.run(lambda q: agent_loop(m.langchain(), q), "x")
        ids = [c["id"] for rec in r.model_calls for c in rec.returned_tool_calls]
        assert len(ids) == len(set(ids)) == 3
        assert all(i.startswith("agentprobe_call_") for i in ids)


class TestLangChainStreaming:
    def test_langchain_stream_serves_reply_and_counts_step_used(self):
        with probe(enforce=False) as p:
            m = p.model(script.reply("hello streamed"))
            chunks = list(m.langchain().stream("hi"))
        assert "".join(str(c.content) for c in chunks) == "hello streamed"
        assert chunks[0].response_metadata.get("finish_reason") == "stop"
        assert [c.outcome for c in m.calls] == ["served"]
        assert m.calls[0].returned_content == "hello streamed"
        assert p.gate().passed

    def test_langchain_astream_serves_reply_and_counts_step_used(self):
        async def collect(llm: Any) -> list[Any]:
            return [chunk async for chunk in llm.astream("hi")]

        with probe(enforce=False) as p:
            m = p.model(script.reply("hello async"))
            chunks = asyncio.run(collect(m.langchain()))
        assert "".join(str(c.content) for c in chunks) == "hello async"
        assert chunks[0].response_metadata.get("finish_reason") == "stop"
        assert [c.outcome for c in m.calls] == ["served"]
        assert m.calls[0].returned_content == "hello async"
        assert p.gate().passed

    @pytest.mark.parametrize("asynchronous", [False, True])
    def test_langchain_stream_delivers_tool_calls(self, asynchronous):
        async def collect(llm: Any) -> list[Any]:
            return [chunk async for chunk in llm.astream("check order")]

        with probe(enforce=False) as p:
            m = p.model(script.tool_call("lookup", {"order_id": "42"}))
            llm = m.langchain()
            chunks = asyncio.run(collect(llm)) if asynchronous else list(llm.stream("check order"))
        merged = chunks[0]
        for chunk in chunks[1:]:
            merged = merged + chunk
        assert len(merged.tool_calls) == 1
        assert merged.tool_calls[0]["name"] == "lookup"
        assert merged.tool_calls[0]["args"] == {"order_id": "42"}
        assert chunks[0].response_metadata.get("finish_reason") == "tool_calls"
        assert [c.outcome for c in m.calls] == ["served"]
        assert p.gate().passed

    @pytest.mark.parametrize("asynchronous", [False, True])
    @pytest.mark.parametrize(
        ("kind", "expected_fault"),
        [("rate_limited", "rate_limit"), ("timed_out", "timeout")],
    )
    def test_langchain_stream_raises_scripted_faults(self, asynchronous, kind, expected_fault):
        openai = pytest.importorskip("openai", minversion="1.0.0")
        step = (
            script.rate_limited(provider="openai", retry_after=1.0)
            if kind == "rate_limited"
            else script.timed_out(provider="openai")
        )
        expected_exc = openai.RateLimitError if kind == "rate_limited" else openai.APITimeoutError

        async def collect(llm: Any) -> list[Any]:
            return [chunk async for chunk in llm.astream("hi")]

        with probe(enforce=False) as p:
            m = p.model(step)
            llm = m.langchain()
            with pytest.raises(expected_exc):
                if asynchronous:
                    asyncio.run(collect(llm))
                else:
                    list(llm.stream("hi"))
        assert [c.outcome for c in m.calls] == ["injected"]
        assert m.calls[0].fault == expected_fault
        assert p.gate().passed

    def test_langchain_astream_handles_computed_args(self):
        async def collect(llm: Any) -> list[Any]:
            return [chunk async for chunk in llm.astream("order 7")]

        with probe(enforce=False) as p:
            m = p.model(
                script.tool_call(
                    "lookup",
                    args=lambda seen: {"order_id": seen.messages[-1]["content"][-1]},
                )
            )
            chunks = asyncio.run(collect(m.langchain()))
        merged = chunks[0]
        for chunk in chunks[1:]:
            merged = merged + chunk
        assert merged.tool_calls[0]["args"] == {"order_id": "7"}
        assert [c.outcome for c in m.calls] == ["served"]
        assert p.gate().passed

    def test_langgraph_stream_mode_messages(self):
        langgraph = pytest.importorskip("langgraph.graph")
        from langchain_core.messages import AIMessageChunk

        with probe(enforce=False) as p:
            m = p.model(script.reply("hello from graph"))
            llm = m.langchain()

            def node(state: Any) -> dict[str, Any]:
                return {"messages": [llm.invoke(state["messages"])]}

            graph = langgraph.StateGraph(langgraph.MessagesState)
            graph.add_node("chat", node)
            graph.add_edge(langgraph.START, "chat")
            compiled = graph.compile()
            chunks = [
                chunk
                for chunk, _ in compiled.stream(
                    {"messages": [("user", "hi")]}, stream_mode="messages"
                )
                if isinstance(chunk, AIMessageChunk)
            ]
        assert "".join(str(c.content) for c in chunks) == "hello from graph"
        assert [c.outcome for c in m.calls] == ["served"]
        assert p.gate().passed

    @pytest.mark.parametrize("raw_args", ['{"v":1,"v":2}', '{"order_id": '])
    def test_langchain_stream_preserves_raw_args(self, raw_args):
        with probe(enforce=False) as p:
            m = p.model(script.tool_call("lookup", raw_args=raw_args))
            chunks = list(m.langchain().stream("check order"))
        merged = chunks[0]
        for chunk in chunks[1:]:
            merged = merged + chunk
        assert chunks[0].tool_call_chunks[0]["args"] == raw_args
        assert chunks[0].additional_kwargs["tool_calls"][0]["function"]["arguments"] == raw_args
        assert merged.tool_call_chunks[0]["args"] == raw_args
        assert merged.additional_kwargs["tool_calls"][0]["function"]["arguments"] == raw_args
        assert [c.outcome for c in m.calls] == ["served"]
        assert p.gate().passed


class TestUnsupportedOperationsAreRecorded:
    def test_langchain_stream_empty_messages_is_rejected(self):
        with probe(enforce=False) as p:
            m = p.model(script.reply("hi"), allow_unused=True)
            with pytest.raises(UnsupportedModelRequest, match="no messages"):
                list(m.langchain().stream([]))
        assert [c.outcome for c in m.calls] == ["unsupported"]
        assert not p.gate().passed

    def test_langchain_request_without_messages_is_rejected(self):
        with probe(enforce=False) as p:
            m = p.model(script.reply("hi"), allow_unused=True)
            with pytest.raises(UnsupportedModelRequest, match="no messages"):
                m.langchain().invoke([])
        assert not p.gate().passed

    @pytest.mark.parametrize("method", ["HEAD", "OPTIONS", "FOO"])
    def test_http_methods_the_handler_cannot_dispatch(self, method):
        """Before: HEAD got a 501 with no record, and the gate passed."""
        with probe(enforce=False) as p:
            m = p.model(script.reply("hi"), allow_unused=True)
            with m.serve() as s:
                conn = http.client.HTTPConnection(s.host, s.port, timeout=5)
                conn.request(method, "/v1/chat/completions")
                status = conn.getresponse().status
                conn.close()
        assert status == 501
        assert [c.outcome for c in m.calls] == ["unsupported"]
        assert any(f"{method} /v1/chat/completions is not supported" in f for f in gate_failures(p))

    def test_malformed_http_is_recorded(self):
        with probe(enforce=False) as p:
            m = p.model(script.reply("hi"), allow_unused=True)
            with m.serve() as s:
                with socket.create_connection((s.host, s.port), timeout=5) as sock:
                    sock.sendall(b"NOT HTTP AT ALL\r\n\r\n")
                    sock.recv(1024)
        assert [c.outcome for c in m.calls] == ["unsupported"]
        assert not p.gate().passed


class TestInvalidRequestsDoNotConsumeTheScript:
    @pytest.mark.parametrize(
        "body, match",
        [
            ({}, "'model' must be a non-empty string"),
            ({"messages": [{"role": "user", "content": "hi"}]}, "'model'"),
            ({"model": "m", "messages": []}, "'messages' must be a non-empty list"),
            ({"model": "m", "messages": [{"role": "robot", "content": "x"}]}, "role must be"),
            ({"model": "m", "messages": [{"role": "user"}]}, "content must be"),
            (
                {"model": "m", "messages": [{"role": "tool", "content": "r"}]},
                "needs a tool_call_id",
            ),
            (
                {
                    "model": "m",
                    "messages": [
                        {"role": "assistant", "content": None, "tool_calls": [{"id": "1"}]}
                    ],
                },
                "needs an id and a function",
            ),
            ({**USER, "tools": [{"type": "function"}]}, "must be a function tool"),
        ],
    )
    def test_invalid_body_is_rejected_before_a_step_is_chosen(self, body, match):
        """Before: posting {} returned 200, consumed the reply and passed the gate."""
        with probe(enforce=False) as p:
            m = p.model(script.reply("hi"))
            with m.serve() as s:
                status, resp = post(s.base_url, body)
        assert status == 400 and match in resp["error"]["message"]
        assert [c.outcome for c in m.calls] == ["unsupported"]
        failures = gate_failures(p)
        assert any(match in f for f in failures)
        assert any("step 1" in f and "unused" in f for f in failures)  # not consumed


class TestEvidenceCannotBeRewritten:
    def test_editing_model_calls_leaves_the_record_unchanged(self):
        """Before: result.model_calls shared nested dicts with the model's records."""
        with probe(enforce=False) as p:
            m = p.model(script.tool_call("lookup", {"order_id": "1"}), script.reply("x"))
            r = p.run(lambda q: agent_loop(m.langchain(), q), "original")
        r.model_calls[0].messages[0]["content"] = "rewritten"
        r.model_calls[0].returned_tool_calls[0]["args"]["order_id"] = "rewritten"
        fresh = m.calls[0]
        assert fresh.messages[0]["content"] == "original"
        assert fresh.returned_tool_calls[0]["args"] == {"order_id": "1"}

    def test_editing_tool_call_snapshots_leaves_the_record_unchanged(self):
        """The same gap existed for tool calls (result.calls)."""
        with probe(enforce=False) as p:
            tools = p.wrap({"f": lambda x: "ok"})
            tools["f"]({"k": [1]})
            r = p.run(lambda q: "x", "q")
        r.calls[0].args[0]["k"].append("rewritten")
        assert p.calls[0].args == [{"k": [1]}]


class TestMalformedRequestsAreAlwaysRecorded:
    """Review of efa7765: these requests crashed the handler before anything was
    recorded, so a following valid request consumed the script and the gate passed.
    Each test sends the malformed request, then a valid one, and checks the gate
    still fails."""

    @staticmethod
    def _raw(s: Any, data: bytes) -> bytes:
        with socket.create_connection((s.host, s.port), timeout=5) as sock:
            sock.sendall(data)
            try:
                return sock.recv(200).split(b"\r\n")[0]
            except OSError:
                return b""

    @staticmethod
    def _post_bytes(body: bytes, length: str | None = None) -> bytes:
        size = str(len(body)) if length is None else length
        return (
            b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\n"
            b"Content-Type: application/json\r\nConnection: close\r\n"
            + b"Content-Length: "
            + size.encode()
            + b"\r\n\r\n"
            + body
        )

    def _check(self, request: bytes, match: str) -> None:
        with probe(enforce=False) as p:
            m = p.model(script.reply("hi"))
            with m.serve() as s:
                first = self._raw(s, request)
                status, _ = post(s.base_url, USER)  # the script is then used normally
        assert first.startswith(b"HTTP/1.1 400"), first
        assert status == 200
        assert [c.outcome for c in m.calls] == ["unsupported", "served"]
        failures = gate_failures(p)
        assert not p.gate().passed
        assert any(match in f for f in failures), failures

    @pytest.mark.parametrize(
        "body, match",
        [
            ({"model": "m", "messages": [{"role": [], "content": "x"}]}, "role must be"),
            ({"model": "m", "messages": [{"role": {"a": 1}, "content": "x"}]}, "role must be"),
            ({**USER, "tools": 1}, "'tools' must be a list"),
            ({**USER, "tools": "lookup"}, "'tools' must be a list"),
            ({**USER, "tools": [1]}, "must be a function tool"),
            ({"model": "m", "messages": [1]}, "must be an object"),
            (
                {
                    "model": "m",
                    "messages": [{"role": "assistant", "content": None, "tool_calls": 1}],
                },
                "tool_calls must be a non-empty list",
            ),
            ({"model": "m", "messages": [{"role": "user", "content": 5}]}, "content must be"),
            ({"model": ["m"], "messages": [{"role": "user", "content": "x"}]}, "'model'"),
            ([1, 2], "must be a JSON object"),
        ],
    )
    def test_wrongly_typed_json(self, body, match):
        self._check(self._post_bytes(json.dumps(body).encode()), match)

    @pytest.mark.parametrize(
        "length, match",
        [("oops", "invalid Content-Length"), ("-5", "invalid Content-Length"), ("1e3", "invalid")],
    )
    def test_bad_content_length(self, length, match):
        self._check(self._post_bytes(b"{}", length=length), match)

    def test_body_too_large(self, monkeypatch):
        from agentprobe import _scripted_server

        with probe(enforce=False) as p:
            m = p.model(script.reply("hi"))
            with m.serve() as s:
                monkeypatch.setattr(_scripted_server, "_MAX_BODY", 10)
                first = self._raw(s, self._post_bytes(json.dumps(USER).encode()))
                monkeypatch.undo()
                status, _ = post(s.base_url, USER)
        assert first.startswith(b"HTTP/1.1 400") and status == 200
        assert [c.outcome for c in m.calls] == ["unsupported", "served"]
        assert any("too large" in f for f in gate_failures(p))

    def test_client_stalls_mid_body(self, monkeypatch):
        from agentprobe import _scripted_server

        monkeypatch.setattr(_scripted_server, "_SOCKET_TIMEOUT", 0.3)
        with probe(enforce=False) as p:
            m = p.model(script.reply("hi"))
            with m.serve() as s:
                with socket.create_connection((s.host, s.port), timeout=5) as sock:
                    sock.sendall(self._post_bytes(b'{"model"', length="500"))
                    sock.recv(200)  # the server gives up after the socket timeout
                status, _ = post(s.base_url, USER)
        assert status == 200
        assert [c.outcome for c in m.calls] == ["unsupported", "served"]
        assert not p.gate().passed

    @pytest.mark.parametrize("method", ["PUT", "PATCH", "DELETE", "GET"])
    def test_unsupported_method_with_stalled_body(self, monkeypatch, method):
        """Review of 13e1a52: PUT/PATCH bodies were read before the rejection was
        recorded, so a stalled body left no record and the gate passed."""
        from agentprobe import _scripted_server

        monkeypatch.setattr(_scripted_server, "_SOCKET_TIMEOUT", 0.3)
        with probe(enforce=False) as p:
            m = p.model(script.reply("hi"))
            with m.serve() as s:
                first = self._raw(
                    s,
                    f"{method} /v1/chat/completions HTTP/1.1\r\nHost: x\r\n"
                    "Content-Length: 500\r\n\r\n{".encode(),
                )
                status, _ = post(s.base_url, USER)
        assert first.startswith(b"HTTP/1.1 400"), first  # answered at once, body unread
        assert status == 200
        assert [c.outcome for c in m.calls] == ["unsupported", "served"]
        assert any(f"{method} /v1/chat/completions is not supported" in f for f in gate_failures(p))

    def test_request_that_stalls_in_its_headers(self, monkeypatch):
        """Python's HTTP server handles this timeout itself, before any handler
        method runs; it must still be recorded."""
        from agentprobe import _scripted_server

        monkeypatch.setattr(_scripted_server, "_SOCKET_TIMEOUT", 0.3)
        with probe(enforce=False) as p:
            m = p.model(script.reply("hi"))
            with m.serve() as s:
                self._raw(s, b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Le")
                status, _ = post(s.base_url, USER)
        assert status == 200
        assert [c.outcome for c in m.calls] == ["unsupported", "served"]
        assert any(
            "stalled before its request line and headers were complete" in f
            for f in gate_failures(p)
        )

    def test_connection_reset_in_its_headers_is_recorded(self, capfd):
        """A client that resets the connection mid-headers raised inside Python's
        HTTP server before any handler method ran: nothing was recorded, the gate
        passed, and a traceback went to stderr."""
        with probe(enforce=False) as p:
            m = p.model(script.reply("hi"), allow_unused=True)
            with m.serve() as s:
                sock = socket.create_connection((s.host, s.port), timeout=5)
                sock.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Le")
                time.sleep(0.2)  # let the server read the request line
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
                sock.close()  # SO_LINGER 0: close with a reset, not a clean FIN
                deadline = time.monotonic() + 5
                while not m.calls and time.monotonic() < deadline:
                    time.sleep(0.01)
        assert [c.outcome for c in m.calls] == ["unsupported"]
        assert any("connection was reset before the request" in f for f in gate_failures(p))
        assert "Traceback" not in capfd.readouterr().err

    def test_idle_connection_is_not_a_request(self, monkeypatch):
        """Clients keep idle connections open; one that times out having sent
        nothing must not fail the test."""
        from agentprobe import _scripted_server

        monkeypatch.setattr(_scripted_server, "_SOCKET_TIMEOUT", 0.3)
        with probe() as p:
            m = p.model(script.reply("hi"))
            with m.serve() as s:
                with socket.create_connection((s.host, s.port), timeout=5) as sock:
                    sock.recv(10)  # returns b"" when the server closes the idle socket
                status, _ = post(s.base_url, USER)
        assert status == 200
        assert [c.outcome for c in m.calls] == ["served"]

    def test_any_unexpected_error_is_recorded(self, monkeypatch):
        """The catch-all: a bug in request handling becomes a recorded rejection,
        never a lost request."""
        from agentprobe import _scripted_server

        def broken(body: Any) -> str | None:
            raise KeyError("simulated handler bug")

        monkeypatch.setattr(_scripted_server, "_invalid", broken)
        with probe(enforce=False) as p:
            m = p.model(script.reply("hi"))
            with m.serve() as s:
                status, resp = post(s.base_url, USER)
                monkeypatch.undo()
                ok, _ = post(s.base_url, USER)
        assert status == 400 and "could not be processed (KeyError" in resp["error"]["message"]
        assert ok == 200
        assert [c.outcome for c in m.calls] == ["unsupported", "served"]
        assert not p.gate().passed


class TestReviewGaps:
    """Gaps from the review of main @85342bd."""

    def test_model_on_a_probe_that_was_never_entered(self):
        p = probe()
        with pytest.raises(ProbeError, match="has not been entered"):
            p.model(script.reply("x"))  # it served steps and no gate ever ran

    @pytest.mark.parametrize("partial", [b"P", b"POST /v1/chat/comple"])
    def test_request_line_that_stalls_is_recorded(self, monkeypatch, partial):
        from agentprobe import _scripted_server

        monkeypatch.setattr(_scripted_server, "_SOCKET_TIMEOUT", 0.3)
        with probe(enforce=False) as p:
            m = p.model(script.reply("hi"))
            with m.serve() as s:
                TestMalformedRequestsAreAlwaysRecorded._raw(s, partial)
                status, _ = post(s.base_url, USER)
        assert status == 200
        assert [c.outcome for c in m.calls] == ["unsupported", "served"]
        assert any("stalled before its request line" in f for f in gate_failures(p))

    def test_request_line_reset_is_recorded(self, capfd):
        with probe(enforce=False) as p:
            m = p.model(script.reply("hi"), allow_unused=True)
            with m.serve() as s:
                sock = socket.create_connection((s.host, s.port), timeout=5)
                sock.sendall(b"POST /v1/chat/comple")
                time.sleep(0.2)
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
                sock.close()
                deadline = time.monotonic() + 5
                while not m.calls and time.monotonic() < deadline:
                    time.sleep(0.01)
        assert [c.outcome for c in m.calls] == ["unsupported"]
        assert any("reset before the request 'POST /v1/chat/comple'" in f for f in gate_failures(p))
        assert "Traceback" not in capfd.readouterr().err

    def test_connections_that_send_nothing_are_not_requests(self, monkeypatch):
        from agentprobe import _scripted_server

        monkeypatch.setattr(_scripted_server, "_SOCKET_TIMEOUT", 0.3)
        with probe() as p:
            m = p.model(script.reply("hi"))
            with m.serve() as s:
                socket.create_connection((s.host, s.port), timeout=5).close()  # opens, closes
                with socket.create_connection((s.host, s.port), timeout=5) as idle:
                    idle.recv(10)  # idles until the server closes it
                status, _ = post(s.base_url, USER)
        assert status == 200
        assert [c.outcome for c in m.calls] == ["served"]

    def test_keep_alive_connection_serves_several_requests(self):
        with probe() as p:
            m = p.model(script.reply("one"), script.reply("two"))
            with m.serve() as s:
                conn = http.client.HTTPConnection(s.host, s.port, timeout=5)
                replies = []
                for _ in range(2):
                    conn.request(
                        "POST",
                        "/v1/chat/completions",
                        json.dumps(USER),
                        {"Content-Type": "application/json"},
                    )
                    replies.append(json.loads(conn.getresponse().read()))
                conn.close()
        assert [r["choices"][0]["message"]["content"] for r in replies] == ["one", "two"]

    def test_chunked_request_is_recorded_once(self):
        with probe(enforce=False) as p:
            m = p.model(script.reply("hi"), allow_unused=True)
            with m.serve() as s:
                body = json.dumps(USER).encode()
                conn = http.client.HTTPConnection(s.host, s.port, timeout=5)
                conn.putrequest("POST", "/v1/chat/completions")
                conn.putheader("Content-Type", "application/json")
                conn.putheader("Transfer-Encoding", "chunked")
                conn.endheaders()
                conn.send(b"%x\r\n%s\r\n0\r\n\r\n" % (len(body), body))
                status = conn.getresponse().status
                conn.close()
                time.sleep(0.2)
        assert status == 400
        assert [c.outcome for c in m.calls] == ["unsupported"]  # was recorded twice
        assert any("chunked request bodies are not supported" in f for f in gate_failures(p))

    def test_a_global_langchain_cache_cannot_bypass_the_script(self):
        from langchain_core.caches import InMemoryCache
        from langchain_core.globals import get_llm_cache, set_llm_cache

        previous = get_llm_cache()
        set_llm_cache(InMemoryCache())
        try:
            with probe() as p:
                llm = p.model(script.reply("one"), script.reply("two")).langchain()
                first = llm.invoke("same prompt").content
                second = llm.invoke("same prompt").content
        finally:
            set_llm_cache(previous)
        assert (first, second) == ("one", "two")  # the cache answered "one" twice

    def test_calls_from_different_threads_get_steps_in_arrival_order(self):
        """Documented behaviour: steps go to requests in the order they arrive,
        whichever thread sends them. Synchronised explicitly, so the result doesn't
        depend on scheduling; a request that overlaps a response being built is
        rejected instead (TestOverlap forces that case)."""
        with probe() as p:
            m = p.model(script.reply("A"), script.reply("B"))
            llm = m.langchain()
            outs: dict[str, str] = {}
            errors: list[BaseException] = []
            first_done = threading.Event()

            def call(name: str, after: threading.Event | None) -> None:
                try:
                    if after is not None:
                        assert after.wait(5), "the first call never finished"
                    outs[name] = llm.invoke(name).content
                except BaseException as exc:  # surfaced below, not lost in the thread
                    errors.append(exc)
                finally:
                    if name == "first":
                        first_done.set()

            threads = [
                threading.Thread(target=call, args=("second", first_done)),
                threading.Thread(target=call, args=("first", None)),
            ]
            for t in threads:
                t.start()
            for t in threads:
                t.join(5)
            assert not any(t.is_alive() for t in threads)
            assert errors == []
        assert outs == {"first": "A", "second": "B"}
        assert [c.step for c in m.calls] == [1, 2]


async def _ainvoke_text(model: Any, question: str) -> str:
    return str((await model.ainvoke(question)).content)
