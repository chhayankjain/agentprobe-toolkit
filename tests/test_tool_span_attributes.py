"""Tool-call spans carry OpenTelemetry's GenAI tool attributes and AgentProbe's
fault attributes, so observability tools can show injected faults."""

from __future__ import annotations

import pytest

from agentprobe.testing import probe

pytest.importorskip("opentelemetry.sdk")


@pytest.fixture
def spans():
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    from agentprobe.observer.tracer import AgentProbeTracer

    exporter = InMemorySpanExporter()
    AgentProbeTracer(service_name="span-attributes", console=False).add_span_processor(
        SimpleSpanProcessor(exporter)
    )

    def finished(tool: str) -> list:
        return [s for s in exporter.get_finished_spans() if s.name == f"probe.tool.{tool}"]

    return finished


def lookup(order_id: str) -> str:
    return f"order {order_id}: shipped"


def broken(order_id: str) -> str:
    raise KeyError(order_id)


def _run(configure, tool=lookup, calls: int = 1):
    with probe(enforce=False) as p:
        wrapped = p.wrap({tool.__name__: tool})[tool.__name__]
        configure(p.on(tool.__name__))

        def agent(_):
            for _ in range(calls):
                try:
                    wrapped("42")
                except Exception:  # noqa: BLE001 - the agent handles it
                    pass
            return "done"

        p.run(agent, "q")


GEN_AI = {"gen_ai.operation.name": "execute_tool", "gen_ai.tool.type": "function"}


def test_a_normal_call_has_the_gen_ai_attributes_and_no_fault(spans):
    _run(lambda s: None)  # no scenario: the tool just runs
    (span,) = spans("lookup")
    attrs = dict(span.attributes)
    assert attrs | GEN_AI == attrs
    assert attrs["gen_ai.tool.name"] == "lookup"
    assert attrs["agentprobe.fault.injected"] is False
    assert "agentprobe.fault.kind" not in attrs
    assert "agentprobe.scenario.id" not in attrs
    assert "error.type" not in attrs
    # The attributes from before stay, for existing dashboards and queries.
    assert attrs["tool.name"] == "lookup"
    assert attrs["failure.injected"] is False


def test_an_injected_timeout(spans):
    _run(lambda s: s.fail_first(1, with_="timeout"))
    (span,) = spans("lookup")
    attrs = dict(span.attributes)
    assert attrs["agentprobe.fault.injected"] is True
    assert attrs["agentprobe.fault.kind"] == "error"
    assert attrs["agentprobe.scenario.id"] == 1  # the report's rule_id
    assert attrs["agentprobe.fault.injection"] == 1
    assert attrs["error.type"] == "ToolCallTimeout"
    assert attrs["failure.injected"] is True


def test_a_substituted_return_value(spans):
    _run(lambda s: s.returns({"status": "UNKNOWN"}))
    (span,) = spans("lookup")
    attrs = dict(span.attributes)
    assert attrs["agentprobe.fault.kind"] == "return"
    assert attrs["agentprobe.scenario.id"] == 1
    assert "error.type" not in attrs


def test_a_delay(spans):
    _run(lambda s: s.slow(ms=1))
    (span,) = spans("lookup")
    assert span.attributes["agentprobe.fault.kind"] == "delay"


def test_a_changed_result_is_marked_only_when_it_changed(spans):
    def order() -> dict:
        return {"status": "payload-5d1e"}

    _run(lambda s: s.nulls("status").drops("state"), tool=lambda _: order(), calls=2)
    changed, unchanged = spans("<lambda>")
    attrs = dict(changed.attributes)
    assert attrs["failure.injected"] is attrs["agentprobe.fault.injected"] is True
    assert attrs["agentprobe.fault.kind"] == "change"
    assert (attrs["agentprobe.scenario.id"], attrs["agentprobe.fault.injection"]) == (1, 1)
    assert "payload-5d1e" not in " ".join(map(str, attrs.values()))
    assert unchanged.attributes["agentprobe.fault.injected"] is False
    assert "agentprobe.fault.kind" not in unchanged.attributes


def test_only_the_faulted_call_is_marked(spans):
    _run(lambda s: s.fail_first(1, with_="rate_limit"), calls=2)
    first, second = spans("lookup")
    assert first.attributes["agentprobe.fault.injected"] is True
    assert first.attributes["error.type"] == "ToolCallRateLimited"
    assert second.attributes["agentprobe.fault.injected"] is False
    assert "error.type" not in second.attributes


def test_a_real_tool_error_is_not_marked_as_injected(spans):
    _run(lambda s: None, tool=broken)
    (span,) = spans("broken")
    assert span.attributes["agentprobe.fault.injected"] is False
    assert span.attributes["error.type"] == "KeyError"


def test_span_ids_match_the_report_and_count_injections(spans):
    with probe(enforce=False) as p:
        wrapped = p.wrap({"lookup": lookup})["lookup"]
        p.on("lookup").fail_first(2, with_="timeout")
        p.on("lookup").returns({"status": "late"})

        def agent(_):
            for _ in range(3):
                try:
                    wrapped("42")
                except Exception:  # noqa: BLE001
                    pass
            return "done"

        result = p.run(agent, "q")
    marks = [
        (s.attributes.get("agentprobe.scenario.id"), s.attributes.get("agentprobe.fault.injection"))
        for s in spans("lookup")
    ]
    assert marks == [(1, 1), (1, 2), (2, 1)]
    report_ids = {sc["rule_id"] for sc in result.to_dict()["observed"]["scenarios"]}
    assert report_ids == {1, 2}


SECRET_ARG = "argument-payload-7f3c"
SECRET_RESULT = "result-payload-91be"
SECRET_SUBSTITUTE = "substituted-payload-c42d"


def _attribute_values(span) -> list[str]:
    return [str(v) for v in span.attributes.values()]


def test_no_argument_result_or_substituted_value_reaches_span_attributes(spans):
    def lookup_secret(order_id: str) -> str:
        return SECRET_RESULT

    with probe(enforce=False) as p:
        wrapped = p.wrap({"lookup_secret": lookup_secret})["lookup_secret"]
        p.on("lookup_secret").returns({"note": SECRET_SUBSTITUTE})

        def agent(_):
            wrapped(SECRET_ARG)  # substituted
            wrapped(SECRET_ARG)  # runs the real tool
            return "done"

        p.run(agent, "q")
    finished = spans("lookup_secret")
    assert len(finished) == 2
    for span in finished:
        joined = " ".join(_attribute_values(span))
        for payload in (SECRET_ARG, SECRET_RESULT, SECRET_SUBSTITUTE):
            assert payload not in joined


# ---- async tools take a separate code path ----------------------------------------


async def async_lookup(order_id: str) -> str:
    return f"order {order_id}: shipped"


class LookupFailed(RuntimeError):
    pass


async def async_broken(order_id: str) -> str:
    raise LookupFailed(order_id)


async def test_async_success_has_the_gen_ai_attributes(spans):
    with probe(enforce=False) as p:
        wrapped = p.wrap({"async_lookup": async_lookup})["async_lookup"]
        result = await p.arun(lambda _: wrapped("42"), "q")
    assert result.answer == "order 42: shipped"
    (span,) = spans("async_lookup")
    assert span.attributes["gen_ai.operation.name"] == "execute_tool"
    assert span.attributes["gen_ai.tool.name"] == "async_lookup"
    assert span.attributes["agentprobe.fault.injected"] is False


async def test_async_injected_failure_is_marked(spans):
    with probe(enforce=False) as p:
        wrapped = p.wrap({"async_lookup": async_lookup})["async_lookup"]
        p.on("async_lookup").fail_first(1, with_="rate_limit")

        async def agent(_):
            try:
                return await wrapped("42")
            except Exception as exc:  # noqa: BLE001
                return type(exc).__name__

        result = await p.arun(agent, "q")
    assert result.answer == "ToolCallRateLimited"
    (span,) = spans("async_lookup")
    assert span.attributes["agentprobe.fault.kind"] == "error"
    assert span.attributes["agentprobe.scenario.id"] == 1
    assert span.attributes["error.type"] == "ToolCallRateLimited"


async def test_async_tool_error_reaches_the_agent_unchanged(spans):
    caught = []
    with probe(enforce=False) as p:
        wrapped = p.wrap({"async_broken": async_broken})["async_broken"]

        async def agent(_):
            try:
                await wrapped("42")
            except LookupFailed as exc:
                caught.append(exc)
            return "handled"

        await p.arun(agent, "q")
    assert len(caught) == 1 and caught[0].args == ("42",)
    (span,) = spans("async_broken")
    assert span.attributes["agentprobe.fault.injected"] is False
    assert span.attributes["error.type"] == "LookupFailed"
