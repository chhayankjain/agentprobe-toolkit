"""OpenAI custom tools are named in sweep notes instead of reported as missing."""

from __future__ import annotations

import json

import pytest

from agentprobe._sweep.schemas import _custom_tool_names, _schemas
from agentprobe.sweep import sweep

CUSTOM_RUN_CODE = {
    "type": "custom",
    "custom": {"name": "run_code", "description": "Runs code."},
}
CUSTOM_WRITE_SQL = {
    "type": "custom",
    "custom": {"name": "write_sql", "description": "Writes SQL."},
}
LOOKUP_TOOL = {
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


def _openai_client():
    openai = pytest.importorskip("openai", minversion="1.0.0")
    return openai.OpenAI(api_key="sk-dummy", base_url="http://127.0.0.1:9/v1", max_retries=0)


@pytest.mark.parametrize(
    "custom_tool",
    [CUSTOM_RUN_CODE, {"type": "custom", "name": "run_code"}],
    ids=["nested", "flat"],
)
def test_only_custom_tool_is_named_in_note(custom_tool):
    client = _openai_client()

    def agent(question: str) -> str:
        reply = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": question}],
            tools=[custom_tool],
        )
        return reply.choices[0].message.content or ""

    report = sweep(agent, "Run a check.", followup=False)
    assert report.tools == []
    assert not report.complete
    assert any(
        "run_code" in note and "custom tool" in note and "can't test" in note
        for note in report.notes
    ), report.notes
    assert all("no tools were bound" not in note for note in report.notes), report.notes
    row = next(r for r in report.results if r.name == "run_code: all tool scenarios")
    assert row.status == "untested"
    assert row.tool == "run_code"
    assert row.detail == "run_code is an OpenAI custom tool, which the sweep can't test yet."


def test_multiple_custom_tools_are_all_named():
    client = _openai_client()

    def agent(question: str) -> str:
        reply = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": question}],
            tools=[CUSTOM_RUN_CODE, CUSTOM_WRITE_SQL],
        )
        return reply.choices[0].message.content or ""

    report = sweep(agent, "Run a check.", followup=False)
    assert report.tools == []
    assert not report.complete
    assert any(
        "run_code" in note
        and "write_sql" in note
        and "OpenAI custom tools were bound" in note
        and "can't test" in note
        for note in report.notes
    ), report.notes
    statuses = {r.name: r.status for r in report.results}
    assert statuses["run_code: all tool scenarios"] == "untested"
    assert statuses["write_sql: all tool scenarios"] == "untested"


@pytest.mark.parametrize(
    "custom_tool",
    [CUSTOM_RUN_CODE, {"type": "custom", "name": "run_code"}],
    ids=["nested", "flat"],
)
def test_custom_tool_alongside_function_tool_is_named_in_note(custom_tool):
    client = _openai_client()

    def agent(question: str) -> str:
        messages: list[dict] = [{"role": "user", "content": question}]
        for _ in range(4):
            reply = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=messages,
                tools=[custom_tool, LOOKUP_TOOL],
            )
            msg = reply.choices[0].message
            if not msg.tool_calls:
                return msg.content or ""
            messages.append(msg.model_dump(exclude_none=True))
            for call in msg.tool_calls:
                try:
                    args = json.loads(call.function.arguments)
                    result = f"order {args['order_id']} shipped"
                except Exception as exc:
                    result = f"error: {exc}"
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.id,
                        "content": result,
                    }
                )
        return "stopped"

    report = sweep(agent, "Where is order 42?", followup=False)
    assert report.tools == ["lookup"]
    assert not report.complete
    assert any(
        "run_code" in note and "is an OpenAI custom tool" in note and "can't test" in note
        for note in report.notes
    ), report.notes
    row = next(r for r in report.results if r.name == "run_code: all tool scenarios")
    assert row.status == "untested"
    assert row.tool == "run_code"
    assert row.detail == "run_code is an OpenAI custom tool, which the sweep can't test yet."
    assert row in report.unwaived_gaps()
    assert row not in report.unwaived_gaps(waive=["run_code"])


def test_targeted_sweep_omits_unrequested_custom_tool():
    client = _openai_client()

    def agent(question: str) -> str:
        messages: list[dict] = [{"role": "user", "content": question}]
        for _ in range(4):
            reply = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=messages,
                tools=[CUSTOM_RUN_CODE, LOOKUP_TOOL],
            )
            msg = reply.choices[0].message
            if not msg.tool_calls:
                return msg.content or ""
            messages.append(msg.model_dump(exclude_none=True))
            for call in msg.tool_calls:
                try:
                    args = json.loads(call.function.arguments)
                    result = f"order {args['order_id']} shipped"
                except Exception as exc:
                    result = f"error: {exc}"
                messages.append({"role": "tool", "tool_call_id": call.id, "content": result})
        return "stopped"

    report = sweep(agent, "Where is order 42?", tools=["lookup"], followup=False)
    assert report.tools == ["lookup"]
    assert all(r.name != "run_code: all tool scenarios" for r in report.results)
    assert all(r.tool != "run_code" for r in report.unwaived_gaps())


def test_targeted_sweep_accepts_requested_custom_tool():
    client = _openai_client()

    def agent(question: str) -> str:
        messages: list[dict] = [{"role": "user", "content": question}]
        for _ in range(4):
            reply = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=messages,
                tools=[CUSTOM_RUN_CODE, LOOKUP_TOOL],
            )
            msg = reply.choices[0].message
            if not msg.tool_calls:
                return msg.content or ""
            messages.append(msg.model_dump(exclude_none=True))
            for call in msg.tool_calls:
                try:
                    args = json.loads(call.function.arguments)
                    result = f"order {args['order_id']} shipped"
                except Exception as exc:
                    result = f"error: {exc}"
                messages.append({"role": "tool", "tool_call_id": call.id, "content": result})
        return "stopped"

    both = sweep(agent, "Where is order 42?", tools=["lookup", "run_code"], followup=False)
    assert both.tools == ["lookup"]
    row = next(r for r in both.results if r.name == "run_code: all tool scenarios")
    assert row.status == "untested"
    assert row.tool == "run_code"

    only_custom = sweep(agent, "Where is order 42?", tools=["run_code"], followup=False)
    assert only_custom.tools == []
    assert all("none of the requested tools were found" not in n for n in only_custom.notes)
    assert any(r.name == "run_code: all tool scenarios" for r in only_custom.results)


def test_responses_style_custom_tool_is_excluded_from_schemas():
    kwargs = {"tools": [{"type": "custom", "name": "run_code"}, LOOKUP_TOOL]}
    assert list(_schemas(kwargs)) == ["lookup"]
    assert _custom_tool_names(kwargs) == ["run_code"]


def test_policy_tracks_custom_tools_and_formats_note():
    from agentprobe._sweep.judge import _no_tools_note
    from agentprobe._sweep.policy import _Policy

    single = _Policy("baseline")
    single._respond(object(), [], {"tools": [CUSTOM_RUN_CODE]})
    assert _no_tools_note(single) == (
        "only an OpenAI custom tool was bound (run_code), which the sweep can't test yet, "
        "so no tool scenarios ran."
    )

    multiple = _Policy("baseline")
    multiple._respond(object(), [], {"tools": [CUSTOM_RUN_CODE, CUSTOM_WRITE_SQL]})
    assert _no_tools_note(multiple) == (
        "only OpenAI custom tools were bound (run_code and write_sql), "
        "which the sweep can't test yet, so no tool scenarios ran."
    )

    mixed = _Policy("baseline")
    mixed._respond(object(), [], {"tools": [CUSTOM_RUN_CODE, LOOKUP_TOOL]})
    assert mixed.custom_tools == {"run_code"}

    empty = _Policy("baseline")
    empty._respond(object(), [], {})
    assert "no tools were bound" in _no_tools_note(empty)

    assert (
        _custom_tool_names(
            {
                "tools": [
                    {"type": "custom"},
                    {"type": "custom", "custom": {}},
                    {"type": "custom", "custom": "bad"},
                ]
            }
        )
        == []
    )


def test_anthropic_custom_tool_with_input_schema_is_preserved():
    anthropic_tool = {
        "type": "custom",
        "name": "lookup",
        "input_schema": {
            "type": "object",
            "properties": {"order_id": {"type": "string"}},
            "required": ["order_id"],
        },
    }
    kwargs = {"tools": [anthropic_tool, CUSTOM_RUN_CODE]}
    assert _schemas(kwargs) == {"lookup": anthropic_tool["input_schema"]}
    assert _custom_tool_names(kwargs) == ["run_code"]


def test_custom_tools_are_reported_after_router_or_forced_call():
    from agentprobe._sweep.judge import _no_tools_note
    from agentprobe._sweep.policy import _Policy

    routed = _Policy("baseline")
    routed.structured.add("Route")
    routed._respond(object(), [], {"tools": [CUSTOM_RUN_CODE]})
    note = _no_tools_note(routed)
    assert "structured output (Route)" in note
    assert "run_code is an OpenAI custom tool, which the sweep can't test yet." in note

    forced = _Policy("baseline")
    forced.forced_names.add("final_result")
    forced._respond(object(), [], {"tools": [CUSTOM_RUN_CODE]})
    forced_note = _no_tools_note(forced)
    assert "forced a call to final_result" in forced_note
    assert "run_code is an OpenAI custom tool, which the sweep can't test yet." in forced_note


def _make_fake_runner(policy, covered: set[str] | None = None):
    from types import SimpleNamespace

    from agentprobe._sweep.runner import _Run

    first = SimpleNamespace(
        error=None,
        exception=None,
        value="ok",
        calls=[],
        still_running=False,
        deadline_exceeded=False,
        answer="ok",
        seconds=0.0,
        _shown_answer=lambda: "ok",
    )
    run = _Run(
        policy=policy,
        first=first,
        followup=None,
        question="Where is order 42?",
        covered=covered or set(),
    )

    class _FakeRunner:
        def __init__(self, *args, **kwargs):
            self.elsewhere = {}
            self.events = []
            self.followup = None

        def run(self, pol, rules=None):
            return run

        def registry_functions(self):
            return {}

        def find_other_references(self):
            return None

        def close(self):
            return None

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    return _FakeRunner


def test_missing_tool_guard_raises_when_custom_tool_selected_with_typo():
    from unittest.mock import patch

    from agentprobe._sweep.policy import _Policy
    from agentprobe.errors import ProbeError
    from agentprobe.sweep import sweep

    policy = _Policy("baseline")
    policy._respond(object(), [], {"tools": [CUSTOM_RUN_CODE, LOOKUP_TOOL]})
    fake_runner = _make_fake_runner(policy)

    with (
        patch("agentprobe.sweep._Runner", fake_runner),
        pytest.raises(ProbeError, match="typo"),
    ):
        sweep(lambda q: "ok", "Where is order 42?", tools=["run_code", "typo"], followup=False)


def test_same_named_custom_tool_emits_untested_row_for_assert_ok():
    from unittest.mock import patch

    from agentprobe._sweep.policy import _Policy
    from agentprobe.sweep import sweep

    policy = _Policy("baseline")
    policy._respond(object(), [], {"tools": [LOOKUP_TOOL]})
    policy._respond(
        object(),
        [],
        {"tools": [{"type": "custom", "custom": {"name": "lookup"}}]},
    )
    fake_runner = _make_fake_runner(policy, covered={"lookup"})

    with patch("agentprobe.sweep._Runner", fake_runner):
        report = sweep(
            lambda q: "ok",
            "Where is order 42?",
            tools=["lookup"],
            followup=False,
        )

    row = next(
        r for r in report.results if r.tool == "lookup" and "is an OpenAI custom tool" in r.detail
    )
    assert row.status == "untested"
    assert row in report.unwaived_gaps()
    assert row not in report.unwaived_gaps(waive=["lookup"])


def test_custom_only_waiver_hint_includes_allow_no_tools():
    from unittest.mock import patch

    from agentprobe._github_summary import code, sweep_markdown
    from agentprobe._sweep.policy import _Policy
    from agentprobe.sweep import sweep

    policy = _Policy("baseline")
    policy._respond(object(), [], {"tools": [CUSTOM_RUN_CODE]})
    fake_runner = _make_fake_runner(policy)

    with patch("agentprobe.sweep._Runner", fake_runner):
        report = sweep(lambda q: "ok", "Where is order 42?", followup=False)

    assert report.tools == []
    assert "report.assert_ok(waive=['run_code'], allow_no_tools=True)" in str(report)
    summary = sweep_markdown(report)
    assert code("assert_ok(waive=['run_code'], allow_no_tools=True)", 500) in summary
    with pytest.raises(AssertionError):
        report.assert_ok(waive=["run_code"])
    report.assert_ok(waive=["run_code"], allow_no_tools=True)
