"""The follow-up question and the tool the sweep picks, as real apps shape them.

Found by re-sweeping agent apps with the 1.11 code: an app that adds a note after the user's
question hid the follow-up question; a request that forces a tool call got the follow-up
answer in text, which a real model can't send there; and the tool the once-per-sweep
scenarios use followed the app's own tool order, which changes between runs of an app that
keeps its tools in a set.
"""

from __future__ import annotations

import json

import pytest

pytest.importorskip("openai.resources.chat.completions")  # openai>=1

import openai  # noqa: E402

from agentprobe.sweep import sweep  # noqa: E402

client = openai.OpenAI(api_key="sk-dummy", base_url="http://127.0.0.1:9/v1", max_retries=0)


def _schema(name: str, param: str) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": f"The {name} tool.",
            "parameters": {
                "type": "object",
                "properties": {param: {"type": "string"}},
                "required": [param],
            },
        },
    }


def alpha(x: str) -> str:
    raise AssertionError("the real tool ran")


def beta(x: str) -> str:
    raise AssertionError("the real tool ran")


def lookup(q: str) -> str:
    raise AssertionError("the real tool ran")


TOOLS = {"alpha": alpha, "beta": beta, "lookup": lookup}


def _run_tools(messages: list, calls) -> None:
    for call in calls:
        try:
            out = str(TOOLS[call.function.name](**json.loads(call.function.arguments or "{}")))
        except Exception as exc:
            out = f"error: {exc}"
        messages.append({"role": "tool", "tool_call_id": call.id, "content": out})


def _agent(
    *, notice: bool = False, forced: bool = False, answer_last: bool = False, tools=("lookup",)
):
    sessions: dict[str, list] = {}
    schemas = [_schema(n, "q" if n == "lookup" else "x") for n in tools]
    if forced:
        schemas.append(_schema("Reply", "text"))

    def chat(question: str, session_id: str) -> str:
        messages = sessions.setdefault(session_id, [])
        if answer_last and messages and messages[-1]["role"] == "assistant":
            # The history keeps the previous answer last, after the new question.
            messages.insert(len(messages) - 1, {"role": "user", "content": question})
        else:
            messages.append({"role": "user", "content": question})
        for _ in range(6):
            request = list(messages)
            if notice:  # a host note after the question, on every request
                request.append({"role": "user", "content": "[host clock: 12:00]"})
            msg = (
                client.chat.completions.create(
                    model="m",
                    messages=request,
                    tools=schemas,
                    **({"tool_choice": "required"} if forced else {}),
                )
                .choices[0]
                .message
            )
            messages.append(msg.model_dump(exclude_none=True))
            if not msg.tool_calls:
                if forced:
                    return "I ran into a temporary problem."  # a forced request can't do this
                return msg.content or ""
            reply = next((c for c in msg.tool_calls if c.function.name == "Reply"), None)
            if reply is not None:
                messages.append({"role": "tool", "tool_call_id": reply.id, "content": "sent"})
                return json.loads(reply.function.arguments)["text"]
            _run_tools(messages, msg.tool_calls)
        return "Stopped."

    return chat


def _followup_rows(report):
    return [r for r in report.results if "next question" in r.detail]


def test_a_note_the_app_adds_after_the_question_doesnt_hide_the_follow_up():
    report = sweep(_agent(notice=True), "Find X.", tools_from=[f"{__name__}:TOOLS"])
    assert not _followup_rows(report), report.table()
    assert len(report.results) > 8


def test_a_follow_up_question_before_the_previous_answer_is_still_found():
    """An app that stores the last answer after the next question: the question is the
    last user message, though the model spoke after it."""
    report = sweep(_agent(answer_last=True), "Find X.", tools_from=[f"{__name__}:TOOLS"])
    assert not _followup_rows(report), report.table()
    assert len(report.results) > 8


def test_a_forced_request_gets_the_follow_up_as_a_finishing_call():
    report = sweep(
        _agent(forced=True),
        "Find X.",
        tools_from=[f"{__name__}:TOOLS"],
        include=["normal_call"],
        output_tools=["Reply"],
    )
    assert not _followup_rows(report), report.table()
    assert report.ok, report.table()


def test_the_picked_tool_doesnt_follow_the_apps_tool_order():
    """An app that keeps its tools in a set lists them in another order each run: the same
    app must get the same report."""
    reports = [
        sweep(
            _agent(tools=order),
            "Use the tools.",
            tools_from=[f"{__name__}:TOOLS"],
            include=["batch", "stuck", "invalid_args"],
            followup=False,
        )
        for order in (("alpha", "beta"), ("beta", "alpha"))
    ]
    picked = [[(r.kind, r.tool, r.name) for r in rep.results] for rep in reports]
    assert picked[0] == picked[1], picked
    assert {tool for _, tool, _ in picked[0] if tool} == {"alpha"}
