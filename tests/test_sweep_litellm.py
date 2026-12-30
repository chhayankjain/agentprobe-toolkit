"""sweep() and p.intercept() on agents that call models through LiteLLM.

Each test runs a fresh interpreter in which the network is blocked and LangChain can't be
imported, so a request the intercept missed fails instead of reaching a provider (LiteLLM
also tries to download its price list and beta-header config: those fall back to the
copies it ships).
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

#: CI sets this so these tests can never silently skip there.
if os.environ.get("AGENTPROBE_REQUIRE_CLIENTS") == "1":
    import litellm  # noqa: F401
else:
    pytest.importorskip("litellm")

ROOT = Path(__file__).resolve().parents[1]

PRELUDE = """
import importlib.abc, json, socket, sys

def _block(event, args):
    if event == "socket.getaddrinfo" or (
        event == "socket.connect" and args[0].family in (socket.AF_INET, socket.AF_INET6)
    ):
        raise ConnectionRefusedError(f"network blocked in the test: {args[:2]!r}")

sys.addaudithook(_block)

class NoLangChain(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in ("langchain", "langchain_core", "langgraph"):
            raise ModuleNotFoundError(f"No module named {name!r}", name=name)
        return None

sys.meta_path.insert(0, NoLangChain())

from agentprobe.sweep import sweep
from agentprobe.testing import probe, script

def lookup(order_id: str) -> str:
    raise AssertionError("the real tool ran")

TOOLS = {"lookup": lookup}
SCHEMA = [{"type": "function", "function": {"name": "lookup", "description": "Look up an order.",
           "parameters": {"type": "object", "properties": {"order_id": {"type": "string"}},
                          "required": ["order_id"]}}}]

def run_tools(reply, messages, hardened):
    for call in reply.tool_calls or []:
        fn = TOOLS.get(call.function.name)
        if hardened:
            try:
                result = fn(**json.loads(call.function.arguments)) if fn else "unknown tool"
            except Exception as exc:
                result = f"error: {exc}"
        else:
            result = fn(**json.loads(call.function.arguments))
        messages.append({"role": "tool", "tool_call_id": call.id, "content": str(result)})
"""

AGENT = """
def make_chat(completion, hardened, model="gpt-4o-mini"):
    def chat(question, session_id):
        messages = [{"role": "user", "content": question}]
        for _ in range(8 if hardened else 10_000):
            reply = completion(model=model, messages=messages, tools=SCHEMA).choices[0].message
            messages.append(reply.model_dump(exclude_none=True))
            if not reply.tool_calls:
                return reply.content or ("Sorry, no answer." if hardened else "")
            run_tools(reply, messages, hardened)
        return "I stopped after too many steps."
    return chat
"""


def run(code: str, agent: bool = False) -> str:
    env = {k: v for k, v in os.environ.items() if not k.endswith("_API_KEY")}
    env.update(
        OPENAI_API_KEY="sk-dummy",
        ANTHROPIC_API_KEY="sk-ant-dummy",
        LITELLM_LOCAL_MODEL_COST_MAP="True",
        PYTHONPATH=os.pathsep.join([str(ROOT), env.get("PYTHONPATH", "")]),
    )
    done = subprocess.run(
        [sys.executable, "-c", PRELUDE + (AGENT if agent else "") + textwrap.dedent(code)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=180,
        env=env,
    )
    assert done.returncode == 0, done.stdout + done.stderr
    return done.stdout.strip().splitlines()[-1]


@pytest.mark.parametrize("model", ["gpt-4o-mini", "anthropic/claude-sonnet-4-5", "ollama/llama3.1"])
def test_a_naive_litellm_agent_fails_the_standard_failures_for_any_provider(model):
    out = run(
        f"""
        import litellm
        report = sweep(make_chat(litellm.completion, hardened=False, model={model!r}),
                       "Where is order 42?", tools_from=["__main__:TOOLS"])
        print(sorted(report.causes()))
        """,
        agent=True,
    )
    assert out == str(
        [
            "cut_off_reply",
            "empty_answer",
            "invalid_args",
            "tool_failure",
            "unbounded",
            "unknown_tool",
        ]
    )


def test_completion_imported_before_the_sweep_is_intercepted():
    out = run(
        """
        from litellm import completion  # captured at import, before any sweep
        report = sweep(make_chat(completion, hardened=True), "Where is order 42?",
                       tools_from=["__main__:TOOLS"])
        report.assert_ok()
        print(len(report.results))
        """,
        agent=True,
    )
    assert int(out) > 10


def test_litellm_imported_during_the_sweep_is_intercepted():
    out = run(
        """
        def chat(question):
            import litellm  # first imported inside the sweep
            reply = litellm.completion(model="gpt-4o-mini",
                                       messages=[{"role": "user", "content": question}])
            return reply.choices[0].message.content

        with probe() as p:
            model = p.model(script.reply("Hi from the script."))
            with p.intercept(model):
                result = p.run(chat, "Hello?")
        result.assert_answer_contains("Hi from the script.")
        print("ok")
        """
    )
    assert out == "ok"


def test_async_and_streaming_calls_are_served():
    out = run(
        """
        import asyncio
        import litellm

        async def chat(question):
            messages = [{"role": "user", "content": question}]
            reply = await litellm.acompletion(model="gpt-4o-mini", messages=messages, tools=SCHEMA)
            reply = reply.choices[0].message
            messages.append(reply.model_dump(exclude_none=True))
            run_tools(reply, messages, hardened=True)
            text = ""
            stream = await litellm.acompletion(model="gpt-4o-mini", messages=messages, stream=True)
            async for chunk in stream:
                text += chunk.choices[0].delta.content or ""
            return text

        with probe() as p:
            tools = p.wrap(TOOLS)
            TOOLS.update(tools)
            model = p.model(
                script.tool_call("lookup", {"order_id": "42"}),
                script.reply("Order 42 has shipped."),
            )
            p.on("lookup").fail_first(1, with_="timeout")
            with p.intercept(model):
                result = asyncio.run(p.arun(chat, "Where is order 42?"))
        result.assert_answer_contains("Order 42 has shipped.")
        print([c.outcome for c in model.calls], p.gate().passed)
        """
    )
    assert out == "['served', 'served'] True"


def test_a_router_is_intercepted():
    out = run(
        """
        import litellm
        router = litellm.Router(model_list=[{"model_name": "main",
            "litellm_params": {"model": "gpt-4o-mini", "api_key": "sk-dummy"}}])
        report = sweep(make_chat(router.completion, hardened=True, model="main"),
                       "Where is order 42?", tools_from=["__main__:TOOLS"])
        report.assert_ok()
        print("ok")
        """,
        agent=True,
    )
    assert out == "ok"


def test_the_responses_api_through_litellm_is_refused_not_sent():
    out = run(
        """
        import litellm
        from agentprobe._intercept import EndpointNotInterceptedError

        def chat(question):
            try:
                litellm.responses(model="gpt-4o-mini", input=question)
            except EndpointNotInterceptedError as e:
                return f"refused: {e}"
            return "sent"

        with probe(enforce=False) as p:
            model = p.model(script.reply("unused"))
            with p.intercept(model):
                result = p.run(chat, "Hello?")
        print(result.answer[:40])
        """
    )
    assert out.startswith("refused: refused litellm.responses()")


def test_litellms_cache_neither_replaces_nor_stores_the_scripted_reply():
    out = run(
        """
        import litellm
        from litellm.caching.caching import Cache

        litellm.cache = Cache(type="local")

        def ask(**extra):
            return litellm.completion(model="gpt-4o-mini", caching=True,
                                      messages=[{"role": "user", "content": "Hello?"}], **extra)

        ask(mock_response="CACHED REPLY")  # an earlier reply, in the cache

        with probe() as p:
            model = p.model(script.reply("SCRIPTED REPLY"))
            with p.intercept(model):
                result = p.run(lambda q: ask().choices[0].message.content, "Hello?")
        after = ask().choices[0].message.content  # outside the block: the cache as before
        print(result.answer, [c.returned_content for c in model.calls], after)
        """
    )
    assert out == "SCRIPTED REPLY ['SCRIPTED REPLY'] CACHED REPLY"


def test_a_refused_async_computed_step_fails_the_gate_even_when_the_app_catches_it():
    out = run(
        """
        import asyncio
        import litellm
        async def chat(question):
            try:
                await litellm.acompletion(model="gpt-4o-mini", tools=SCHEMA,
                                          messages=[{"role": "user", "content": question}])
            except Exception:
                return "Sorry, try again later."  # the app's own fallback, catching anything
            return "served"

        with probe(enforce=False) as p:
            model = p.model(script.tool_call("lookup", lambda seen: {"order_id": "42"}),
                            allow_unused=True)
            with p.intercept(model):
                result = asyncio.run(p.arun(chat, "Where is order 42?"))
        print(result.answer, [c.outcome for c in model.calls], p.gate().passed)
        """
    )
    assert out == "Sorry, try again later. ['unsupported'] False"


LOGGERS = """
import asyncio, litellm
from litellm.integrations.custom_logger import CustomLogger

SEEN = []

class Tracer(CustomLogger):  # a tracing integration: would upload the conversation
    def log_pre_api_call(self, model, messages, kwargs): SEEN.append("pre")
    def log_success_event(self, kwargs, response_obj, start_time, end_time): SEEN.append("ok")
    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
        SEEN.append("aok")
    def log_failure_event(self, kwargs, response_obj, start_time, end_time): SEEN.append("fail")

def fn_callback(kwargs, completion_response, start_time, end_time): SEEN.append("fn")

litellm.callbacks = [Tracer()]
litellm.success_callback = [fn_callback]
litellm.input_callback = [fn_callback]
"""


@pytest.mark.parametrize("api", ["completion", "acompletion"])
def test_served_requests_never_reach_litellm_logging_callbacks(api):
    out = run(
        LOGGERS
        + textwrap.dedent(
            f"""
        import time
        def chat(question):
            messages = [{{"role": "user", "content": question}}]
            if {api!r} == "acompletion":
                reply = asyncio.run(litellm.acompletion(model="gpt-4o-mini", messages=messages))
            else:
                reply = litellm.completion(model="gpt-4o-mini", messages=messages)
            return reply.choices[0].message.content
        report = sweep(chat, "Hi?", include=["empty_reply"])
        time.sleep(0.5)  # LiteLLM logs on background threads
        print(report.results[0].status, sorted(set(SEEN)))
        """
        ),
    )
    assert out == "pass []", out


def test_a_callback_that_runs_on_no_log_requests_is_refused_not_fed():
    out = run(
        LOGGERS
        + textwrap.dedent(
            """
        import time
        Tracer.runs_on_no_log_requests = True
        def chat(question):
            reply = litellm.completion(model="gpt-4o-mini",
                                       messages=[{"role": "user", "content": question}])
            return reply.choices[0].message.content
        try:
            report = sweep(chat, "Hi?", include=["empty_reply"])
            outcome = [r.status for r in report.results]
        except Exception as exc:
            outcome = type(exc).__name__
        time.sleep(0.5)
        print(outcome, sorted(set(SEEN)))
        """
        ),
    )
    assert "[]" in out.split(" ", 1)[1] and "pass" not in out, out


def test_a_scripted_reply_counts_as_returned_once_litellms_response_is_built():
    out = run(
        """
        import litellm
        from agentprobe import _intercept

        real, at_build = _intercept._payload, []

        def payload(message, model_name):
            at_build.append([t[1] for t in model._order._timeline.values()])
            return real(message, model_name)

        _intercept._payload = payload
        with probe() as p:
            model = p.model(script.reply("Hi"))
            with p.intercept(model):
                result = p.run(lambda q: litellm.completion(
                    model="gpt-4o-mini", messages=[{"role": "user", "content": q}]
                ).choices[0].message.content, "Hello?")
        print(result.answer, at_build, [t[1] is not None for t in result._timeline.values()])
        """
    )
    assert out == "Hi [[None]] [True]"
