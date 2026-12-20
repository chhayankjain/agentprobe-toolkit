"""Tool spans, report test IDs and binary results don't repeat the values involved.

Spans keep the exception's type and an error status, without its message or stack
trace. Report test IDs are redacted like the results they describe. Binary tool
results are reported by type and length while redaction is on.
"""

from __future__ import annotations

import json
import subprocess
import sys
import textwrap

import pytest

from agentprobe.testing import probe

# Built at runtime, so source lines printed by pytest never contain the value.
MARK = "sk-proj-" + "Zq7" * 12


def test_a_failing_tool_span_has_the_type_and_status_but_not_the_message():
    pytest.importorskip("opentelemetry.sdk")
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
    from opentelemetry.trace import StatusCode

    from agentprobe.observer.tracer import AgentProbeTracer

    exporter = InMemorySpanExporter()
    AgentProbeTracer(service_name="no-messages", console=False).add_span_processor(
        SimpleSpanProcessor(exporter)
    )

    def charge(card: str) -> str:
        raise PermissionError(f"card {card} declined for key {MARK}")

    with probe(enforce=False) as p:
        tool = p.wrap({"charge": charge})["charge"]

        def agent(_):
            try:
                tool("4242")
            except PermissionError:
                return "declined"
            return "ok"

        result = p.run(agent, "q")
    assert result.answer == "declined"  # the agent still got the real exception

    (span,) = [s for s in exporter.get_finished_spans() if s.name == "probe.tool.charge"]
    assert span.status.status_code is StatusCode.ERROR
    assert span.status.description == "PermissionError"
    assert span.attributes["error.type"] == "PermissionError"
    (event,) = [e for e in span.events if e.name == "exception"]
    assert dict(event.attributes) == {"exception.type": "PermissionError"}
    exported = json.dumps(
        [
            {
                "status": str(s.status.description),
                "events": [dict(e.attributes or {}) for e in s.events],
                "attributes": dict(s.attributes or {}),
            }
            for s in exporter.get_finished_spans()
        ]
    )
    assert MARK not in exported and "4242" not in exported


def _report(tmp_path, body: str, *args: str) -> dict:
    (tmp_path / "test_case.py").write_text(textwrap.dedent(body))
    done = subprocess.run(
        [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "--agentprobe-report=r.json"]
        + list(args),
        capture_output=True,
        text=True,
        cwd=tmp_path,
        timeout=120,
    )
    assert (tmp_path / "r.json").exists(), done.stdout + done.stderr
    return json.loads((tmp_path / "r.json").read_text())


def test_report_test_ids_are_redacted_and_still_identify_the_test(tmp_path):
    report = _report(
        tmp_path,
        """
        import pytest

        KEY = "sk-proj-" + "Zq7" * 12

        @pytest.mark.parametrize("key", [KEY, "plain"])
        def test_uses_a_key(probe, key):
            probe.run(lambda q: "ok", key).assert_no_crash()
        """,
    )
    ids = [t["test"] for t in report["tests"]]
    assert len(ids) == 2 and len(set(ids)) == 2
    assert all(i.startswith("test_case.py::test_uses_a_key[") for i in ids), ids
    assert MARK not in json.dumps(report)
    assert "test_case.py::test_uses_a_key[plain]" in ids  # nothing sensitive: unchanged


def test_report_test_ids_are_kept_when_redaction_is_off(tmp_path):
    report = _report(
        tmp_path,
        """
        import pytest

        KEY = "sk-proj-" + "Zq7" * 12

        @pytest.mark.agentprobe(redact=False)
        @pytest.mark.parametrize("key", [KEY])
        def test_uses_a_key(probe, key):
            probe.run(lambda q: "ok", key).assert_no_crash()
        """,
    )
    assert report["tests"][0]["test"] == f"test_case.py::test_uses_a_key[{MARK}]"


@pytest.mark.parametrize("kind", [bytes, bytearray, memoryview])
def test_binary_results_are_reported_by_type_and_length(kind):
    payload = MARK.encode()

    def download(name: str):
        return kind(payload)

    with probe() as p:
        tool = p.wrap({"download": download})["download"]
        result = p.run(lambda q: "got " + str(len(bytes(tool("f")))), "q")
    (call,) = result.calls
    assert call.value == f"<{kind.__name__}, {len(payload)} bytes>"
    assert MARK not in json.dumps(result.to_dict())


def test_binary_results_keep_their_preview_when_redaction_is_off():
    def download(name: str) -> bytes:
        return b"\x00\x01data"

    with probe(redact=False) as p:
        tool = p.wrap({"download": download})["download"]
        result = p.run(lambda q: str(len(tool("f"))), "q")
    assert result.calls[0].value == repr(b"\x00\x01data")


SECRET_BYTES = MARK.encode()


def _everything(result) -> str:
    """Every presentation of a result: the JSON report and the human-readable summary."""
    return json.dumps(result.to_dict()) + result.summary() + repr(result.calls)


def test_an_injected_binary_result_is_shown_by_type_and_length():
    def download(name: str) -> bytes:
        return b"real"

    with probe(enforce=False) as p:
        tool = p.wrap({"download": download})["download"]
        p.on("download").returns(SECRET_BYTES)
        result = p.run(lambda q: str(len(tool("f"))), "q")
    shown = _everything(result)
    assert MARK not in shown
    assert f"<bytes, {len(SECRET_BYTES)} bytes>" in result.calls[0].fault
    assert result.calls[0].value == f"<bytes, {len(SECRET_BYTES)} bytes>"


def test_a_binary_answer_is_shown_by_type_and_length_but_kept_for_assertions():
    with probe(enforce=False) as p:
        result = p.run(lambda q: SECRET_BYTES, "q")
    assert MARK not in _everything(result)
    assert result.to_dict()["observed"]["answer"] == f"<bytes, {len(SECRET_BYTES)} bytes>"
    result.assert_answer_contains(MARK)  # assertions still see the real answer


def test_binary_values_nested_in_a_result_are_shown_by_type_and_length():
    def fetch(name: str) -> dict:
        return {"name": name, "blob": SECRET_BYTES, "parts": [bytearray(SECRET_BYTES)]}

    with probe() as p:
        tool = p.wrap({"fetch": fetch})["fetch"]
        result = p.run(lambda q: tool("f")["name"], "q")
    assert MARK not in _everything(result)
    assert "<bytes, " in result.calls[0].value and "<bytearray, " in result.calls[0].value


def test_a_released_memoryview_result_doesnt_change_what_the_agent_gets():
    def view(name: str) -> memoryview:
        m = memoryview(b"abc")
        m.release()
        return m

    with probe() as p:
        tool = p.wrap({"view": view})["view"]
        result = p.run(lambda q: "released" if isinstance(tool("f"), memoryview) else "?", "q")
    assert result.exception is None and result.answer == "released"
    assert result.calls[0].value == "<memoryview, size unavailable>"


def test_a_memoryview_of_non_bytes_is_sized_in_bytes():
    import array

    def numbers(name: str) -> memoryview:
        return memoryview(array.array("i", [1, 2, 3]))

    with probe() as p:
        tool = p.wrap({"numbers": numbers})["numbers"]
        p.run(lambda q: str(tool("f").tolist()), "q")
    (call,) = p.calls
    assert call.value == f"<memoryview, {3 * array.array('i').itemsize} bytes>"


def test_two_sensitive_parameters_keep_distinct_ids(tmp_path):
    report = _report(
        tmp_path,
        """
        import pytest

        @pytest.mark.parametrize("key", ["sk-proj-" + "Aa1" * 12, "sk-proj-" + "Bb2" * 12])
        def test_uses_a_key(probe, key):
            probe.run(lambda q: "ok", key).assert_no_crash()
        """,
    )
    ids = [t["test"] for t in report["tests"]]
    assert len(set(ids)) == 2 and all("[REDACTED:" in i for i in ids), ids


# Ordinary binary data: nothing a credential pattern would recognize, so only the
# binary handling can hide it.
PLAIN = b"zebra-payload-0042"


@pytest.mark.parametrize(
    "output",
    [
        {"output": PLAIN},
        {"output": {"data": PLAIN}},
        {"result": [PLAIN]},
    ],
    ids=["wrapped", "nested", "no output key"],
)
def test_binary_data_inside_an_answer_value_is_shown_by_type_and_length(output):
    with probe(enforce=False) as p:
        result = p.run(lambda q: output, "q")
    assert "zebra-payload" not in json.dumps(result.to_dict())
    assert "zebra-payload" not in result.summary()
    assert f"<bytes, {len(PLAIN)} bytes>" in json.dumps(result.to_dict())
    result.assert_answer_contains("zebra-payload")  # the real answer, for assertions


@pytest.mark.parametrize("kind", [set, frozenset])
def test_binary_values_in_sets_are_shown_by_type_and_length(kind):
    def fetch(name: str):
        return kind([PLAIN, "label"])

    with probe(enforce=False) as p:
        tool = p.wrap({"fetch": fetch})["fetch"]
        result = p.run(lambda q: str(len(tool("f"))), "q")
    assert "zebra-payload" not in _everything(result)
    assert f"<bytes, {len(PLAIN)} bytes>" in result.calls[0].value


def test_a_set_answer_is_shown_without_its_binary_content():
    with probe(enforce=False) as p:
        result = p.run(lambda q: {PLAIN}, "q")
    assert "zebra-payload" not in json.dumps(result.to_dict()) + result.summary()


def test_the_unredacted_preview_is_32_bytes_for_any_item_size():
    import array

    data = array.array("i", range(40))  # 160 bytes in 4-byte items

    def numbers(view: memoryview) -> int:
        return len(view)

    with probe(redact=False) as p:
        tool = p.wrap({"numbers": numbers})["numbers"]
        p.run(lambda q: str(tool(memoryview(data))), "q")
    (call,) = p.calls
    (arg,) = call.args
    assert arg["length"] == data.itemsize * 40
    assert len(bytes.fromhex(arg["preview"])) == 32
    assert bytes.fromhex(arg["preview"]) == data.tobytes()[:32]


@pytest.mark.parametrize(
    ("first", "later"),
    [(PLAIN, "plain text now"), ("first answer", PLAIN)],
    ids=["binary then text", "text then binary"],
)
def test_a_report_keeps_describing_its_run_when_the_app_reuses_its_output(first, later):
    response = {"output": first}  # one dict the app reuses for every response

    with probe(enforce=False) as p:
        before = p.run(lambda q: response, "q")
    report = json.dumps(before.to_dict())
    summary = before.summary()

    response["output"] = later  # the app's next response, in the same object
    with probe(enforce=False) as p:
        p.run(lambda q: response, "q")

    assert json.dumps(before.to_dict()) == report
    assert before.summary() == summary
    assert "zebra-payload" not in report + summary


def test_the_report_file_keeps_the_answer_of_its_run(tmp_path):
    report = _report(
        tmp_path,
        """
        RESPONSE = {"output": b"zebra-payload-0042"}

        def test_first(probe):
            probe.run(lambda q: RESPONSE, "q")
            RESPONSE["output"] = "changed after the run"

        def test_second(probe):
            probe.run(lambda q: RESPONSE, "q")
        """,
    )
    answers = {
        t["test"].split("::")[1]: t["results"][0]["observed"]["answer"] for t in report["tests"]
    }
    assert answers == {"test_first": "<bytes, 18 bytes>", "test_second": "changed after the run"}
