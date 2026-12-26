"""Tests for the mutation prototype. Run with: pytest research/mutation

Each test writes a small suite into a temporary directory and runs mutate.py on it.
"""

from __future__ import annotations

import json
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("langchain_core")

MUTATE = Path(__file__).resolve().parent / "mutate.py"

# A chat model that answers with the content of the last tool result it was sent, and the
# helper every suite below uses to send it one.
MODEL = """
import os
from pathlib import Path

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult


class EchoModel(BaseChatModel):
    mode: str = "echo"

    @property
    def _llm_type(self):
        return "echo"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        tools = [m for m in messages if m.type == "tool"]
        if not tools and self.mode == "strict":
            raise LookupError("no tool result")
        if not tools and self.mode == "flip":
            marker = Path(os.environ["FLIP_MARKER"])
            if not marker.exists():
                marker.write_text("x")
                raise LookupError("no tool result")
        text = tools[-1].content if tools else "nothing"
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=text))])


def ask(model, result="42 widgets"):
    call = {"name": "lookup", "args": {}, "id": "c1", "type": "tool_call"}
    return model.invoke(
        [
            HumanMessage("how many?"),
            AIMessage(content="", tool_calls=[call]),
            ToolMessage(result, tool_call_id="c1", name="lookup"),
        ]
    ).content
"""


def write_suite(tmp_path: Path, tests: str, conftest: str = "") -> None:
    (tmp_path / "echo_model.py").write_text(MODEL)
    (tmp_path / "test_suite.py").write_text(textwrap.dedent(tests))
    if conftest:
        (tmp_path / "conftest.py").write_text(textwrap.dedent(conftest))


def run(tmp_path: Path, *args: str, isolated: bool = True) -> tuple[int, str, dict[str, Any]]:
    report = tmp_path / "report.json"
    cmd = [sys.executable, str(MUTATE), "--python", sys.executable, "--out", str(report)]
    if isolated:
        cmd.append("--tools-isolated")
    proc = subprocess.run(
        [*cmd, *args],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=300,
        env={**_env(), "FLIP_MARKER": str(tmp_path / "flip")},
    )
    data = json.loads(report.read_text()) if report.exists() else {}
    return proc.returncode, proc.stdout + proc.stderr, data


def _env() -> dict[str, str]:
    import os

    env = dict(os.environ)
    env.pop("PYTEST_ADDOPTS", None)
    return env


def verdicts(report: dict[str, Any]) -> dict[str, str]:
    return {s["test"]: s["verdict"] for s in report["sites"]}


def test_refuses_without_the_isolation_declaration(tmp_path: Path) -> None:
    write_suite(tmp_path, "def test_x():\n    pass\n")
    code, out, _ = run(tmp_path, "--", "test_suite.py", isolated=False)
    assert code == 2
    assert "--tools-isolated" in out


def test_verdicts_and_how_a_detection_happened(tmp_path: Path) -> None:
    write_suite(
        tmp_path,
        """
        from echo_model import EchoModel, ask

        def test_checks_the_answer():
            assert "42" in ask(EchoModel())

        def test_checks_nothing():
            ask(EchoModel())

        def test_fake_model_crashes():
            ask(EchoModel(mode="strict"))

        def test_no_model():
            assert 1 + 1 == 2
        """,
    )
    code, out, report = run(tmp_path, "--", "test_suite.py")
    assert code == 0, out
    v = verdicts(report)
    assert v == {
        "test_suite.py::test_checks_the_answer": "detected",
        "test_suite.py::test_checks_nothing": "survived",
        "test_suite.py::test_fake_model_crashes": "detected",
    }
    why = {s["test"]: s["why"] for s in report["sites"]}
    assert "an assertion failed" in why["test_suite.py::test_checks_the_answer"]
    assert "broke with LookupError" in why["test_suite.py::test_fake_model_crashes"]
    assert report["baseline"]["no_watched_model_calls"] == ["test_suite.py::test_no_model"]


@pytest.mark.parametrize("target", ["test_missing.py", "test_suite.py::test_nope"])
def test_a_baseline_that_runs_nothing_is_an_error(tmp_path: Path, target: str) -> None:
    write_suite(tmp_path, "def test_x():\n    pass\n")
    code, out, report = run(tmp_path, "--", target)
    assert code == 1
    assert "exit code 4 (usage error)" in out or "exit code 5" in out or "no tests" in out
    assert not report.get("sites")


def test_a_pytest_internal_error_makes_the_site_invalid(tmp_path: Path) -> None:
    write_suite(
        tmp_path,
        """
        from echo_model import EchoModel, ask

        def test_checks_the_answer():
            assert "42" in ask(EchoModel())
        """,
        conftest="""
        import os

        def pytest_runtest_logfinish(nodeid, location):
            if os.environ.get("APM_MUTATE"):
                raise RuntimeError("hook broke")
        """,
    )
    code, out, report = run(tmp_path, "--", "test_suite.py")
    assert code == 1, out
    assert verdicts(report) == {"test_suite.py::test_checks_the_answer": "invalid"}
    assert "exit code 3 (internal error)" in report["sites"][0]["why"]


def test_a_failure_that_changes_between_runs_is_inconclusive(tmp_path: Path) -> None:
    # First mutated run: the fake model raises LookupError. Second: it answers "nothing" and
    # the assertion fails instead. Not the same failure, so not a confirmed detection.
    write_suite(
        tmp_path,
        """
        from echo_model import EchoModel, ask

        def test_checks_the_answer():
            assert "42" in ask(EchoModel(mode="flip"))
        """,
    )
    code, out, report = run(tmp_path, "--", "test_suite.py")
    assert code == 0, out
    site = report["sites"][0]
    assert site["verdict"] == "inconclusive"
    assert "changed between runs" in site["why"]


def test_parameter_values_never_reach_the_output(tmp_path: Path) -> None:
    secret = "PRIVATE-ACCOUNT-7731"
    write_suite(
        tmp_path,
        f"""
        import pytest
        from echo_model import EchoModel, ask

        @pytest.mark.parametrize("value", ["{secret}", "ok::[odd]"])
        def test_param(value):
            assert value in ask(EchoModel(), result=value)
        """,
    )
    code, out, report = run(tmp_path, "--", "test_suite.py")
    assert code == 0, out
    assert secret not in out
    assert secret not in json.dumps(report)
    assert "odd" not in out
    assert verdicts(report) == {
        "test_suite.py::test_param[param 1]": "detected",
        "test_suite.py::test_param[param 2]": "detected",
    }


@pytest.mark.parametrize("n", ["0", "-1"])
def test_sample_must_be_positive(tmp_path: Path, n: str) -> None:
    write_suite(tmp_path, "def test_x():\n    pass\n")
    code, out, _ = run(tmp_path, "--sample", n, "--", "test_suite.py")
    assert code == 2
    assert "must be at least 1" in out


def test_plan_mutates_nothing(tmp_path: Path) -> None:
    write_suite(
        tmp_path,
        """
        from echo_model import EchoModel, ask

        def test_checks_the_answer():
            assert "42" in ask(EchoModel())
        """,
    )
    code, out, report = run(tmp_path, "--plan", "--", "test_suite.py")
    assert code == 0, out
    assert "Sites (drop-tool-result): 1" in out
    assert report["sites"] == []
