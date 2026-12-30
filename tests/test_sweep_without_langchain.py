"""sweep() and p.intercept() on OpenAI SDK agents with no LangChain installed.

Each test runs a fresh interpreter in which langchain, langchain-core and langgraph can't
be imported, as in a project that only uses the OpenAI SDK (`pip install
agentprobe-toolkit openai`). The OpenAI SDK's own dependencies (pydantic, httpx) stay.
"""

from __future__ import annotations

import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

pytest.importorskip("openai.resources.chat.completions")  # openai>=1

ROOT = Path(__file__).resolve().parents[1]

PRELUDE = """
import importlib.abc, json, sys

class NoLangChain(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in ("langchain", "langchain_core", "langgraph"):
            raise ModuleNotFoundError(f"No module named {name!r}", name=name)
        return None

sys.meta_path.insert(0, NoLangChain())

import openai
from agentprobe.sweep import sweep
from agentprobe.testing import probe, script

# A dead address: if interception failed, the request couldn't leave this machine.
client = openai.OpenAI(api_key="sk-dummy", base_url="http://127.0.0.1:9/v1", max_retries=0)

def lookup(order_id: str) -> str:
    raise AssertionError("the real tool ran")

def refund(order_id: str, reason: str) -> str:
    raise AssertionError("the real tool ran")

TOOLS = {"lookup": lookup, "refund": refund}
SCHEMA = [
    {"type": "function", "function": {"name": "lookup", "description": "Look up an order.",
     "parameters": {"type": "object", "properties": {"order_id": {"type": "string"}},
                    "required": ["order_id"]}}},
    {"type": "function", "function": {"name": "refund", "description": "Refund an order.",
     "parameters": {"type": "object", "properties": {"order_id": {"type": "string"},
                    "reason": {"type": "string"}}, "required": ["order_id", "reason"]}}},
]

def make_chat(hardened, stream=False):
    def chat(question, session_id):
        messages = [{"role": "user", "content": question}]
        for _ in range(8 if hardened else 10_000):
            if stream:
                text, calls = "", {}
                for chunk in client.chat.completions.create(
                    model="gpt-4o-mini", messages=messages, tools=SCHEMA, stream=True
                ):
                    delta = chunk.choices[0].delta
                    text += delta.content or ""
                    for tc in delta.tool_calls or []:
                        slot = calls.setdefault(tc.index, {"id": "", "name": "", "args": ""})
                        slot["id"] += tc.id or ""
                        slot["name"] += tc.function.name or ""
                        slot["args"] += tc.function.arguments or ""
                calls = list(calls.values())
                messages.append({"role": "assistant", "content": text or None, "tool_calls": [
                    {"id": c["id"], "type": "function",
                     "function": {"name": c["name"], "arguments": c["args"]}} for c in calls
                ] or None})
            else:
                reply = client.chat.completions.create(
                    model="gpt-4o-mini", messages=messages, tools=SCHEMA
                ).choices[0].message
                messages.append(reply.model_dump(exclude_none=True))
                text = reply.content
                calls = [{"id": c.id, "name": c.function.name, "args": c.function.arguments}
                         for c in reply.tool_calls or []]
            if not calls:
                return text or ("Sorry, I have no answer." if hardened else "")
            for call in calls:
                fn = TOOLS.get(call["name"])
                if hardened:
                    try:
                        result = fn(**json.loads(call["args"])) if fn else "unknown tool"
                    except Exception as exc:
                        result = f"error: {exc}"
                else:
                    result = fn(**json.loads(call["args"]))
                messages.append({"role": "tool", "tool_call_id": call["id"], "content": str(result)})
        return "I stopped after too many steps."
    return chat

def no_langchain_loaded():
    loaded = [m for m in sys.modules if m.split(".")[0] in ("langchain", "langchain_core", "langgraph")]
    assert not loaded, loaded
"""


def run(code: str) -> str:
    done = subprocess.run(
        [sys.executable, "-c", PRELUDE + textwrap.dedent(code)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert done.returncode == 0, done.stdout + done.stderr
    return done.stdout


def test_a_naive_sdk_agent_fails_the_standard_failures():
    out = run(
        """
        report = sweep(make_chat(hardened=False), "Where is order 42?", tools_from=["__main__:TOOLS"])
        print(sorted(report.causes()))
        no_langchain_loaded()
        """
    )
    assert out.strip() == str(
        [
            "cut_off_reply",
            "empty_answer",
            "invalid_args",
            "tool_failure",
            "unbounded",
            "unknown_tool",
        ]
    )


def test_a_hardened_sdk_agent_passes_every_scenario_with_follow_ups():
    out = run(
        """
        report = sweep(make_chat(hardened=True), "Where is order 42?", tools_from=["__main__:TOOLS"])
        report.assert_ok()
        print(len(report.results), report.ok)
        no_langchain_loaded()
        """
    )
    assert out.strip() == "19 True"


def test_a_streaming_sdk_agent_is_swept():
    out = run(
        """
        report = sweep(make_chat(hardened=True, stream=True), "Where is order 42?",
                       tools_from=["__main__:TOOLS"])
        report.assert_ok()
        print(report.ok)
        no_langchain_loaded()
        """
    )
    assert out.strip() == "True"


def test_a_scripted_model_serves_the_sdk_through_intercept():
    out = run(
        """
        with probe() as p:
            model = p.model(
                script.tool_call("lookup", {"order_id": "42"}),
                script.reply("Order 42 has shipped."),
            )
            tools = p.wrap(TOOLS)
            p.on("lookup").fail_first(1, with_="timeout")

            def chat(question):
                messages = [{"role": "user", "content": question}]
                reply = client.chat.completions.create(
                    model="gpt-4o-mini", messages=messages, tools=SCHEMA
                ).choices[0].message
                messages.append(reply.model_dump(exclude_none=True))
                for call in reply.tool_calls or []:
                    try:
                        result = tools[call.function.name](**json.loads(call.function.arguments))
                    except Exception as exc:
                        result = f"error: {exc}"
                    messages.append({"role": "tool", "tool_call_id": call.id, "content": result})
                return client.chat.completions.create(
                    model="gpt-4o-mini", messages=messages, tools=SCHEMA
                ).choices[0].message.content

            with p.intercept(model):
                result = p.run(chat, "Where is order 42?")
        result.assert_answer_contains("shipped")
        print([c.outcome for c in model.calls], p.gate().passed)
        no_langchain_loaded()
        """
    )
    assert out.strip() == "['served', 'served'] True"


def test_a_blocking_computed_argument_doesnt_hold_an_async_run_past_its_deadline():
    out = run(
        """
        import asyncio, time

        aclient = openai.AsyncOpenAI(api_key="sk-dummy", base_url="http://127.0.0.1:9/v1",
                                     max_retries=0)

        def slow(seen):
            time.sleep(0.5)  # the user's function blocks
            return {"order_id": "42"}

        async def agent(question):
            reply = await aclient.chat.completions.create(
                model="gpt-4o-mini", messages=[{"role": "user", "content": question}], tools=SCHEMA
            )
            return reply.choices[0].message.content or "called a tool"

        with probe(enforce=False) as p:
            model = p.model(script.tool_call("lookup", slow))
            with p.intercept(model):
                result = asyncio.run(p.arun(agent, "Where is order 42?", timeout=0.05))
        print(result.deadline_exceeded, [c.outcome for c in model.calls])
        no_langchain_loaded()
        """
    )
    assert out.strip() == "True ['late']"
