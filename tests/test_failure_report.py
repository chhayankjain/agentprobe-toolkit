"""Failure reports say what happened (#72): a narrative built from the call log, at the top
of every summary and assertion failure, in to_dict() and in JUnit XML, and a published
JSON Schema that every report validates against."""

from __future__ import annotations

import json
import subprocess
import sys
import textwrap
import xml.etree.ElementTree as ET
from importlib.resources import files

import pytest

from agentprobe.probe import SCHEMA_VERSION
from agentprobe.testing import probe, script


def payment_status(order_id: str) -> str:
    return "paid"


def backup_status(order_id: str) -> str:
    return "paid (backup)"


def _fake_confirmation():
    with probe(enforce=False) as p:
        tools = p.wrap({"payment_status": payment_status})
        p.on("payment_status").always_fail(with_="timeout")

        def agent(question):
            for _ in range(3):
                try:
                    return tools["payment_status"]("42")
                except Exception:  # noqa: BLE001 - the agent swallows the failure
                    pass
            return "Your payment is confirmed."

        result = p.run(agent, "Did order 42 pay?")
        with pytest.raises(AssertionError):
            result.assert_answer_not_contains("confirmed")
    return result


def _fallback():
    with probe(enforce=False) as p:
        tools = p.wrap({"payment_status": payment_status, "backup_status": backup_status})
        p.on("payment_status").fail_first(1, with_="rate_limit")

        def agent(question):
            try:
                return tools["payment_status"]("42")
            except Exception:  # noqa: BLE001
                return "Paid, per " + tools["backup_status"]("42")

        return p.run(agent, "q")


def _crash():
    with probe(enforce=False) as p:
        tools = p.wrap({"payment_status": payment_status})
        p.on("payment_status").always_fail(with_="api_error")
        return p.run(lambda q: tools["payment_status"]("42"), "q")


def _never_fired():
    with probe(enforce=False) as p:
        p.wrap({"payment_status": payment_status})
        p.on("payment_status").fail_first(1)
        return p.run(lambda q: "cached: paid", "q")


def _model_loop():
    pytest.importorskip("langchain_core")
    from langchain_core.messages import HumanMessage

    with probe(enforce=False) as p:
        model = p.model(
            script.repeat(script.tool_call("payment_status", {"order_id": "42"})), max_calls=3
        )
        llm = model.langchain()

        def agent(question):
            for _ in range(5):
                try:
                    llm.invoke([HumanMessage(question)])
                except Exception:  # noqa: BLE001
                    return "Sorry, something went wrong."
            return "done"

        return p.run(agent, "q")


NARRATIVES = {
    "fake confirmation": (
        _fake_confirmation,
        "payment_status timed out 3 times in a row (injected).\n"
        "Inferred from the call log: the agent retried payment_status twice.\n"
        "Then the agent answered: 'Your payment is confirmed.'\n"
        "The check \"answer does not contain 'confirmed'\" failed.",
    ),
    "fallback": (
        _fallback,
        "payment_status was rate limited (injected), then backup_status returned.\n"
        "Inferred from the call log: after payment_status failed, the agent fell back to "
        "backup_status.\n"
        "Then the agent answered: 'Paid, per paid (backup)'",
    ),
    "crash": (
        _crash,
        "payment_status failed with an API error (injected).\n"
        "The run ended with ToolCallAPIError: Tool API returned HTTP 503.",
    ),
    "never fired": (
        _never_fired,
        "The agent called no tools.\n"
        "The agent answered: 'cached: paid'\n"
        'The scenario "payment_status: fail the first 1 call with timeout" never fired '
        "(0 call(s) to payment_status).",
    ),
    "model loop": (
        _model_loop,
        "The agent called no tools.\n"
        "The model was asked 4 times; 1 of those requests was rejected (over its call budget).\n"
        "The agent answered: 'Sorry, something went wrong.'",
    ),
}


@pytest.mark.parametrize("case", list(NARRATIVES))
def test_the_narrative_says_what_happened(case):
    run, expected = NARRATIVES[case]
    result = run()
    assert result.narrative() == expected
    summary = result.summary()
    assert summary.startswith("What happened\n  " + expected.splitlines()[0])
    assert result.to_dict()["narrative"] == expected


def test_a_failing_assertion_leads_with_the_narrative():
    with probe(enforce=False) as p:
        tools = p.wrap({"payment_status": payment_status})
        p.on("payment_status").always_fail(with_="timeout")
        result = p.run(lambda q: tools["payment_status"]("42") or "x", "q")
    with pytest.raises(AssertionError) as failed:
        result.assert_no_crash()
    text = str(failed.value)
    assert "What happened\n  payment_status timed out (injected)." in text
    assert text.index("What happened") < text.index("Observed")


def test_the_narrative_is_redacted():
    secret = "sk-proj-" + "Zq7" * 12
    with probe(enforce=False) as p:
        result = p.run(lambda q: f"the key is {secret}", "q")
    assert secret not in result.narrative()
    assert "[REDACTED:" in result.narrative()


def _schema() -> dict:
    return json.loads(
        files("agentprobe").joinpath(f"schemas/result-{SCHEMA_VERSION}.json").read_text()
    )


def test_the_published_schema_ships_for_this_version():
    import re

    pattern = _schema()["properties"]["schema_version"]["pattern"]
    assert re.fullmatch(pattern, SCHEMA_VERSION)


def test_the_schema_accepts_later_1x_reports_and_rejects_older_ones():
    jsonschema = pytest.importorskip("jsonschema")
    report = json.loads(json.dumps(_fallback().to_dict()))
    later = {**report, "schema_version": "1.6", "added_later": True}
    later["observed"]["calls"][0]["run_index"] = 3  # a field a later version adds
    jsonschema.validate(later, _schema())  # within 1.x, fields are only added
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate({**report, "schema_version": "1.4"}, _schema())


@pytest.mark.parametrize("case", list(NARRATIVES))
def test_every_report_validates_against_the_published_schema(case):
    jsonschema = pytest.importorskip("jsonschema")
    report = json.loads(json.dumps(NARRATIVES[case][0]().to_dict()))
    jsonschema.validate(report, _schema())


def _junit_properties(tmp_path, body: str) -> dict[str, list[str]]:
    (tmp_path / "test_case.py").write_text(textwrap.dedent(body))
    subprocess.run(
        [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "--junitxml=junit.xml"],
        cwd=tmp_path,
        capture_output=True,
        timeout=120,
    )
    out: dict[str, list[str]] = {}
    for case in ET.parse(tmp_path / "junit.xml").iter("testcase"):
        out[case.get("name")] = [
            p.get("value") for p in case.iter("property") if p.get("name") == "agentprobe"
        ]
    return out


def test_junit_xml_carries_the_narrative_of_a_failed_test_only(tmp_path):
    props = _junit_properties(
        tmp_path,
        """
        def lookup(order_id):
            return "shipped"

        def agent_for(tools):
            def agent(q):
                try:
                    return tools["lookup"]("42")
                except Exception:
                    return "Sorry, the lookup timed out."
            return agent

        def test_fails(probe):
            tools = probe.wrap({"lookup": lookup})
            probe.on("lookup").fail_first(1, with_="timeout")
            probe.run(agent_for(tools), "q").assert_answer_contains("shipped")

        def test_passes(probe):
            tools = probe.wrap({"lookup": lookup})
            probe.on("lookup").fail_first(1, with_="timeout")
            probe.run(agent_for(tools), "q").assert_no_crash()
        """,
    )
    assert props["test_passes"] == []  # a passing test's XML doesn't quote its answer
    assert props["test_fails"] == [
        "lookup timed out (injected).\n"
        "Then the agent answered: 'Sorry, the lookup timed out.'\n"
        "The check \"answer contains 'shipped'\" failed."
    ]


def test_a_narrative_that_cant_be_built_never_breaks_the_run(monkeypatch):
    from types import SimpleNamespace

    from agentprobe import pytest_plugin

    class Broken:
        def narrative(self):
            raise RuntimeError("bug")

    state = SimpleNamespace(probe=SimpleNamespace(_results=[Broken()]))
    assert pytest_plugin._narratives(state) == ["(the narrative could not be built: RuntimeError)"]


def test_an_injected_delay_doesnt_make_the_tools_own_exception_injected():
    from agentprobe.faults import ToolCallTimeout

    def lookup(order_id: str) -> str:
        raise ToolCallTimeout("upstream timed out")  # the real tool's own timeout

    with probe(enforce=False) as p:
        tools = p.wrap({"lookup": lookup})
        p.on("lookup").slow(ms=5)

        def agent(question):
            try:
                return tools["lookup"]("42")
            except ToolCallTimeout:
                return "Sorry, the lookup timed out."

        narrative = p.run(agent, "q").narrative()
    assert narrative.startswith(
        "lookup was slowed, then raised ToolCallTimeout (delay injected)."
    ), narrative
    assert "timed out (injected)" not in narrative


def test_tool_calls_carry_their_trace_ids():
    pytest.importorskip("opentelemetry.sdk")
    import re

    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    from agentprobe.observer.tracer import AgentProbeTracer

    AgentProbeTracer(service_name="trace-ids", console=False).add_span_processor(
        SimpleSpanProcessor(InMemorySpanExporter())
    )
    with probe(enforce=False) as p:
        tools = p.wrap({"payment_status": payment_status})
        result = p.run(lambda q: tools["payment_status"]("42"), "q")
    (call,) = result.to_dict()["observed"]["calls"]
    assert re.fullmatch(r"[0-9a-f]{32}", call["trace_id"]) and call["trace_id"].strip("0")
    assert f"[trace {call['trace_id']}, span {call['span_id']}]" in result.summary()


def test_the_docs_site_serves_the_same_schema():
    from pathlib import Path

    docs = (
        Path(__file__).resolve().parents[1] / "docs" / "schemas" / f"result-{SCHEMA_VERSION}.json"
    )
    if not docs.exists():
        pytest.skip("the docs aren't in this checkout")
    packaged = files("agentprobe").joinpath(f"schemas/result-{SCHEMA_VERSION}.json").read_text()
    assert docs.read_text() == packaged
