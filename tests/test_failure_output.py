"""Failure output names what happened, not the values involved.

pytest prints the arguments of every frame in a failing test's traceback, including
``self`` of an ``assert_*`` call. Those reprs, and AgentProbe's own error messages, must
not repeat the agent's input, answer, tool arguments or results: they end up in CI logs.
"""

from __future__ import annotations

import functools
import subprocess
import sys
import textwrap

import pytest

from agentprobe.config import Settings
from agentprobe.testing import ProbeError, probe

# Built at runtime, so pytest's printed source lines never contain the value itself.
MARK = "sk-proj-" + "Zq7" * 12


def _pytest_output(tmp_path, body: str) -> str:
    test = tmp_path / "test_case.py"
    test.write_text(
        textwrap.dedent(
            f"""
            from agentprobe.testing import probe

            MARK = "sk-proj-" + "Zq7" * 12

            {textwrap.indent(textwrap.dedent(body), "            ").strip()}
            """
        )
    )
    done = subprocess.run(
        [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", str(test)],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        timeout=120,
    )
    return done.stdout + done.stderr


def test_a_failing_answer_assertion_shows_no_input_or_answer(tmp_path):
    out = _pytest_output(
        tmp_path,
        """
        def test_it():
            def agent(question):
                return "the key is " + MARK
            with probe() as p:
                r = p.run(agent, {"question": "hi", "api_key": MARK})
                r.assert_answer_contains("shipped")
        """,
    )
    assert "1 failed" in out
    assert "self = ProbeResult(answer=<" in out  # the frame still says what failed
    assert MARK not in out


def test_a_failing_tool_assertion_shows_no_arguments_or_results(tmp_path):
    out = _pytest_output(
        tmp_path,
        """
        def lookup(token):
            raise RuntimeError("upstream rejected " + token)

        def test_it():
            def agent(question):
                try:
                    tools["lookup"](MARK)
                except RuntimeError:
                    pass
                return "done"
            with probe() as p:
                tools = p.wrap({"lookup": lookup})
                r = p.run(agent, "hi")
                r.assert_tool_not_called("lookup")
        """,
    )
    assert "1 failed" in out
    assert MARK not in out


@pytest.mark.parametrize("value", [MARK, "customer-" + "Ab9" * 6], ids=["key", "plain"])
def test_records_repr_as_metadata(value):
    def lookup(token: str) -> str:
        return "ok " + token

    with probe() as p:
        tools = p.wrap({"lookup": lookup})
        result = p.run(lambda q: tools["lookup"](value) and "the answer " + value, value)
    assert value not in repr(result)
    assert value not in repr(result.calls)
    assert repr(result.calls[0]).startswith("CallRecord(#1 'lookup', returned")
    assert result.answer.endswith(value)  # the raw values are still there to read


def test_bytes_arguments_are_reported_by_length_only():
    def upload(blob: bytes) -> str:
        return "stored"

    with probe() as p:
        tools = p.wrap({"upload": upload})
        p.run(lambda q: tools["upload"](MARK.encode()), "hi")
    (call,) = p.calls
    assert call.args == [{"type": "bytes", "length": len(MARK)}]


def test_a_partial_with_bound_arguments_is_named_without_them():
    def search(query: str, api_key: str) -> str:
        return "results"

    with probe() as p, pytest.raises(ProbeError) as err:
        p.wrap([functools.partial(search, api_key=MARK)])
    assert MARK not in str(err.value)
    assert "functools.partial of function 'test_a_partial_with_bound_arguments" in str(err.value)


def test_settings_repr_hides_provider_keys(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", MARK)
    monkeypatch.setenv("ANTHROPIC_API_KEY", MARK)
    settings = Settings.from_env()
    assert MARK not in repr(settings)
    assert settings.require_openai() == MARK
