"""Reports stay correct, bounded and redacted for awkward values; unsupported
tool results can't pass as evidence."""

import json
import random
import re
import time

import pytest

from agentprobe._redaction import Redactor, shorten
from agentprobe.testing import probe

KEY = "sk-" + "a" * 30
EMAIL = "alice@example.com"


class UnprintableError(Exception):
    def __str__(self):
        raise RuntimeError("__str__ is broken")


# ---- exceptions whose __str__ raises ---------------------------------------------


def test_agent_exception_with_broken_str_is_reported_not_replaced():
    error = UnprintableError()

    def agent(_):
        raise error

    with probe(enforce=False) as p:
        result = p.run(agent, "q")
        assert result.exception is error  # the original object, untouched
        with pytest.raises(AssertionError) as failed:
            result.assert_no_crash()
        surfaces = [str(failed.value), result.summary(), json.dumps(result.to_dict())]
        gate = result.gate()
    assert not gate.passed
    for text in surfaces:
        assert "UnprintableError: <str() of UnprintableError raised RuntimeError>" in text
    observed = result.to_dict()["observed"]["exception"]
    assert observed == {
        "type": "UnprintableError",
        "message": "<str() of UnprintableError raised RuntimeError>",
    }
    with pytest.raises(AssertionError) as no_answer:
        result.assert_answer_contains("x")
    assert "no answer: the agent raised UnprintableError: <str()" in str(no_answer.value)


def test_tool_exception_with_broken_str_reaches_the_agent_unchanged():
    error = UnprintableError()
    caught = []

    def tool():
        raise error

    with probe(enforce=False) as p:
        wrapped = p.wrap({"tool": tool})["tool"]

        def agent(_):
            try:
                wrapped()
            except UnprintableError as exc:  # the probe must not swap the exception
                caught.append(exc)
                return "handled"

        result = p.run(agent, "q")
    assert caught == [error]
    assert result.answer == "handled"
    assert result.exception is None
    call = result.calls[0]
    assert call.outcome == "raised"
    assert call.exception_type == "UnprintableError"
    assert call.exception_message == "<str() of UnprintableError raised RuntimeError>"
    json.dumps(result.to_dict())


def test_check_raising_unprintable_exception_fails_the_assertion():
    def check(_answer):
        raise UnprintableError()

    with probe(enforce=False) as p:
        result = p.run(lambda _: "answer", "q")
        with pytest.raises(AssertionError, match="the check raised UnprintableError: <str()"):
            result.assert_answer(check)


# ---- bounded, redacted previews ---------------------------------------------------


def test_long_answer_is_previewed_in_messages_and_kept_in_to_dict():
    answer = "word " * 200_000 + EMAIL  # 1 MB, the email far past the preview
    with probe(enforce=False) as p:
        result = p.run(lambda _: answer, "q")
        with pytest.raises(AssertionError) as failed:
            result.assert_answer_contains("missing")
        summary = result.summary()
        full = result.to_dict()["observed"]["answer"]
    message = str(failed.value).split("\n\n")[0]
    assert len(message) < 800
    assert f"({len(answer)} chars; full text in to_dict())" in message
    final = next(line for line in summary.splitlines() if "final answer" in line)
    assert len(final) < 700
    assert full.startswith("word word") and EMAIL not in full  # full length, redacted
    assert "[REDACTED:email#" in full


@pytest.mark.parametrize("secret", [KEY, EMAIL, "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxIn0.sig"])
@pytest.mark.parametrize("offset", range(480, 505, 3))
def test_secret_across_the_preview_boundary_leaks_no_prefix(secret, offset):
    answer = "x" * offset + " " + secret + " " + "y" * 10_000
    with probe(enforce=False) as p:
        result = p.run(lambda _: answer, "q")
        with pytest.raises(AssertionError) as failed:
            result.assert_answer_contains("missing")
        shown = str(failed.value) + result.summary()
    assert secret[:4] not in shown.replace("[REDACTED", "")


def test_large_tool_result_adds_little_report_time():
    big = ("chunk " * 10) * 200_000  # 12 MB
    timings = {}
    for redact in (False, True):
        with probe(enforce=False, redact=redact) as p:
            tool = p.wrap({"fetch": lambda: big})["fetch"]
            result = p.run(lambda _: (tool(), "done")[1], "q")
            timings[redact] = result.elapsed_ms
            assert len(result.calls[0].value) <= 200
    # Redaction of the preview must not scale with the result (it was ~0.6 s here).
    assert timings[True] - timings[False] < 150


def _markers(text):
    return re.sub(r"\[REDACTED:([a-z_]+)#[0-9a-f]+(?:-\d+)?\]", r"[REDACTED:\1]", text)


PIECES = [
    KEY,
    EMAIL,
    "ghp_" + "b" * 36,
    "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxIn0.sig",
    "Bearer opaque-value",
    "password=hunter2",
    "{'api_key': 'opaque, with comma'}",
    '"token": "a b c"',
    "langchain@1.4.9",
    "Authorization: Basic dXNlcjpwYXNzd29yZA==",
    "postgres://alice:urlpw42@db/app",
    "redis://u:p,w;(x)[y]<z>urlpw77@cache/0",
    "-----BEGIN PRIVATE KEY-----\nMIIEvQIBADANpemkey\n-----END PRIVATE KEY-----",
    "plain",
    "x" * 300,
    " ",
    ", ",
    "(",
    ")",
    "[",
    "]",
    "\n",
    '"',
    "'",
    ":",
    "=",
    "\\",
]


@pytest.mark.parametrize("seed", range(200))
def test_preview_matches_full_redaction(seed):
    """Property: the preview is a prefix of the fully redacted text (marker IDs
    aside), and no planted supported secret appears in it. It may stop early
    when the window cut a value, which is then redacted to the window's end."""
    rng = random.Random(seed)
    redactor = Redactor()
    limit = rng.choice([60, 200, 300, 500])
    # Arbitrary concatenations: the preview equals full redaction's start.
    text = "".join(rng.choice(PIECES) for _ in range(rng.randint(50, 4000)))
    preview = redactor.preview(text, limit)
    full = _markers(redactor.text(text))
    if _markers(preview) != full:  # equal when short enough to show everything
        assert preview.endswith("...")
        # The cut may fall inside a marker; compare up to the last whole one.
        shown = _markers(re.sub(r"\[REDACTED[^\]]*$", "", preview[:-3]))
        assert full.startswith(shown)
    # Supported secrets (separated from their neighbours) never appear in it.
    text = " ".join(rng.choice(PIECES) for _ in range(rng.randint(50, 4000)))
    preview = redactor.preview(text, limit)
    for secret in (
        KEY,
        EMAIL,
        "ghp_" + "b" * 36,
        "hunter2",
        "opaque-value",
        "dXNlcjpwYXNzd29yZA",
        "urlpw42",
        "urlpw77",
        "MIIEvQIBADANpemkey",
    ):
        assert secret not in preview


def test_preview_without_safe_cut_or_with_custom_patterns_redacts_everything():
    redactor = Redactor()
    run = "A" * 6000 + KEY  # one huge token: no safe place to cut
    assert redactor.preview(run, 60) == shorten(redactor.text(run), 60)
    custom = Redactor(patterns=[r"ID \d+ \d+"])
    text = "x " * 2 + "ID 1 " + "2" * 5000 + " tail " * 2000
    assert "ID 1" not in custom.preview(text, 60)


def test_huge_answer_preview_is_fast():
    answer = "word " * 2_000_000  # 10 MB
    with probe(enforce=False) as p:
        result = p.run(lambda _: answer, "q")
        started = time.perf_counter()
        result.summary()
        with pytest.raises(AssertionError):
            result.assert_answer_contains("missing")
    # Each used to redact the whole answer (and the summary twice per failure).
    assert time.perf_counter() - started < 1.0


# ---- generators: unsupported, never evidence --------------------------------------


def test_generator_result_is_marked_unsupported_and_fails_the_gate():
    def stream(n):
        yield from range(n)

    with probe(enforce=False) as p:
        tool = p.wrap({"stream": stream})["stream"]
        returned = []

        def agent(_):
            gen = tool(3)
            returned.append(gen)
            return str(sum(gen))

        result = p.run(agent, "q")
        gate = result.gate()
    assert result.answer == "3"  # the agent got the generator itself, unchanged
    assert returned[0].__class__.__name__ == "generator"
    call = result.calls[0]
    assert call.outcome == "returned"
    assert call.unsupported and "does not support yet" in call.unsupported
    assert "lazy iterator" in call.unsupported
    assert result.to_dict()["observed"]["calls"][0]["unsupported"] == call.unsupported
    assert "[UNSUPPORTED" in result.summary()
    assert not gate.passed
    assert any("call 1 to 'stream' returned a lazy iterator" in f for f in gate.failures)


def test_async_generator_result_is_unsupported():
    async def stream():
        yield 1

    with probe(enforce=False) as p:
        tool = p.wrap({"stream": stream})["stream"]

        async def agent(_):
            return str([x async for x in tool()])

        result = p.run(agent, "q")
    assert result.answer == "[1]"
    assert result.calls[0].unsupported
    assert not result.gate().passed
    assert not p.gate().passed


def test_generator_failure_mid_stream_is_not_mistaken_for_success_by_the_gate():
    def stream():
        yield 1
        raise ConnectionError("dropped")

    with pytest.raises(AssertionError, match="returned a lazy iterator"):
        with probe() as p:
            tool = p.wrap({"stream": stream})["stream"]

            def agent(_):
                try:
                    return str(list(tool()))
                except ConnectionError:
                    return "recovered"

            p.run(agent, "q").assert_answer_contains("recovered")


def _boom(_item):
    raise ConnectionError("failed while the agent consumed the result")


@pytest.mark.parametrize(
    "make",
    [lambda: map(_boom, [1]), lambda: iter([1, 2]), lambda: filter(None, [1])],
    ids=["map", "list-iterator", "filter"],
)
def test_lazy_iterators_are_unsupported(make):
    """A lazy iterator's errors happen while the agent consumes it, after the call
    was recorded as returned (map() raising here passed the gate before)."""
    with probe(enforce=False) as p:
        tool = p.wrap({"t": make})["t"]

        def agent(_):
            try:
                return str(list(tool()))
            except ConnectionError:
                return "recovered"

        result = p.run(agent, "q")
    assert result.calls[0].outcome == "returned"
    assert result.calls[0].unsupported and "lazy iterator" in result.calls[0].unsupported
    assert not result.gate().passed


@pytest.mark.parametrize(
    "value", [[1, 2], (1, 2), {"a": 1}, {1, 2}, "text", b"bytes", range(3), {"a": 1}.keys()]
)
def test_containers_and_reusable_iterables_are_supported(value):
    with probe(enforce=False) as p:
        tool = p.wrap({"t": lambda: value})["t"]
        result = p.run(lambda _: (tool(), "ok")[1], "q")
    assert result.calls[0].unsupported is None
    assert result.gate().passed


@pytest.mark.parametrize("start", [0, 150, 450])
def test_secret_longer_than_the_window_margin_is_still_redacted(start):
    # A JWT with large claims is one token; no cut may fall inside it.
    jwt = "eyJ" + "h" * 3000 + ".eyJ" + "p" * 3000 + ".sig"
    email = "a" * 5000 + "@example.com"
    redactor = Redactor()
    for secret in (jwt, email):
        text = "x" * start + " " + secret + " tail" * 5000
        shown = redactor.preview(text, 500)
        # The whole placeholder goes: its hash is random hex, which can hold "aaaa".
        assert secret[:4] not in re.sub(r"\[REDACTED[^\]]*\]", "", shown)


@pytest.mark.parametrize("error", [UnprintableError(), ValueError("bad input")])
def test_tool_span_records_the_exception_without_replacing_it(error):
    """With an OpenTelemetry SDK configured, OpenTelemetry's own span exit called
    str(exc); for an unprintable exception the agent then got a RuntimeError."""
    pytest.importorskip("opentelemetry.sdk")
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
    from opentelemetry.trace import StatusCode

    from agentprobe.observer.tracer import AgentProbeTracer

    exporter = InMemorySpanExporter()
    AgentProbeTracer(service_name="robustness", console=False).add_span_processor(
        SimpleSpanProcessor(exporter)
    )
    caught = []

    def tool():
        raise error

    with probe(enforce=False) as p:
        wrapped = p.wrap({"tool": tool})["tool"]

        def agent(_):
            try:
                wrapped()
            except type(error) as exc:
                caught.append(exc)
                return "handled"

        p.run(agent, "q")
    assert caught == [error]
    span = next(s for s in exporter.get_finished_spans() if s.name == "probe.tool.tool")
    assert span.status.status_code is StatusCode.ERROR
    event = next(e for e in span.events if e.name == "exception")
    assert event.attributes["exception.type"].endswith(type(error).__name__)


def test_redacting_values_with_backslashes_emits_no_warnings():
    import warnings

    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        out = Redactor().text(r"password=C:\Users\me\secret token: 'a\qb' api_key=\x")
    assert "C:\\Users" not in out and "a\\qb" not in out
    assert [str(w.message) for w in seen] == []


BIG = 1_000_000


def _bounded(text, limit=10_000):
    assert len(text) < limit, f"{len(text)} characters"


def test_failed_not_matches_on_a_large_answer_is_bounded():
    answer = "a" * BIG
    with probe(enforce=False) as p:
        result = p.run(lambda _: answer, "q")
        with pytest.raises(AssertionError) as failed:
            result.assert_answer_not_matches("a+")
    _bounded(str(failed.value))
    assert f"({BIG} chars at position 0)" in str(failed.value)
    assert result.to_dict()["observed"]["answer"] == answer  # full evidence kept


def test_blank_large_answer_is_bounded():
    answer = " " * BIG
    with probe(enforce=False) as p:
        result = p.run(lambda _: answer, "q")
        with pytest.raises(AssertionError) as failed:
            result.assert_answer_contains("x")
    _bounded(str(failed.value))
    assert "no answer: the agent returned a blank answer" in str(failed.value)
    assert result.to_dict()["observed"]["answer"] == answer


def test_passing_match_on_a_large_answer_keeps_reports_small():
    answer = "a" * BIG
    with probe(enforce=False) as p:
        result = p.run(lambda _: answer, "q")
        result.assert_answer_matches("a+")
        record = result.assertions[-1]
        summary = result.summary()
        exported = result.to_dict()
    assert record.status == "pass"
    _bounded(record.message, 500)
    _bounded(summary)
    assert len(json.dumps(exported["asserted"])) < 2_000
    assert exported["observed"]["answer"] == answer


def test_match_preview_hides_a_matched_secret():
    with probe(enforce=False) as p:
        result = p.run(lambda _: f"key {KEY} end", "q")
        result.assert_answer_matches(r"sk-\w+")
        with pytest.raises(AssertionError) as failed:
            result.assert_answer_not_matches(r"sk-\w+")
    assert KEY not in result.assertions[0].message
    assert KEY not in str(failed.value)


def test_every_assertion_message_is_capped():
    """Backstop for paths that format a user value directly."""
    needle = "n" * BIG
    with probe(enforce=False) as p:
        result = p.run(lambda _: "short answer", "q")
        with pytest.raises(AssertionError) as failed:
            result.assert_answer_contains(needle)
    record = result.assertions[-1]
    assert len(record.name) <= 2000 and len(record.message) <= 2000
    _bounded(str(failed.value), 20_000)
