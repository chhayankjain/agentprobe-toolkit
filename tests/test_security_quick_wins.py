"""Security fixes: the demo calculators no longer eval model text, and a bad
environment variable no longer breaks importing agentprobe.config."""

import ast
import os
import pathlib
import random
import subprocess
import sys
import time

import pytest

from agentprobe.agents._calc import ALLOWED_CHARACTERS, MAX_EXPRESSION_LENGTH, evaluate

HOSTILE = [
    "9**9**9**9",  # ran for hours under eval
    "9**9**9",
    "2**100000",
    "(10**1000)**1000",
    "9" * 400 + "**" + "9" * 90,
    "-(9**9**9)",
    "((((((9**9))))))**((9**9))",
]


@pytest.mark.parametrize("expression", HOSTILE)
def test_huge_powers_are_refused_quickly(expression):
    started = time.perf_counter()
    with pytest.raises(ValueError, match="too large"):
        evaluate(expression)
    assert time.perf_counter() - started < 0.1


def test_long_input_is_refused():
    with pytest.raises(ValueError, match="longer than"):
        evaluate("1+" * MAX_EXPRESSION_LENGTH + "1")


@pytest.mark.parametrize(
    "expression", ["__import__('os')", "[1]*10**9", "abs(-1)", "1 if 1 else 2", "x"]
)
def test_anything_but_arithmetic_is_refused(expression):
    with pytest.raises(ValueError):
        evaluate(expression)


def _random_expression(rng, depth=0):
    if depth > 3 or rng.random() < 0.3:
        return rng.choice(["0", "1", "2", "7", "12", "3.5", "0.25", "100", "999"])
    op = rng.choice(["+", "-", "*", "/", "//", "**"])
    left, right = _random_expression(rng, depth + 1), _random_expression(rng, depth + 1)
    if op == "**":
        right = rng.choice(["0", "1", "2", "3"])
    expr = f"{left} {op} {right}"
    return f"({expr})" if rng.random() < 0.5 else expr


@pytest.mark.parametrize("seed", range(20))
def test_results_match_the_old_eval(seed):
    """Same output as eval(expr, {"__builtins__": {}}) for ordinary arithmetic,
    so experiment results don't change."""
    rng = random.Random(seed)
    for _ in range(50):
        expression = _random_expression(rng)
        if rng.random() < 0.2:
            expression = "-" + expression
        assert set(expression) <= ALLOWED_CHARACTERS
        try:
            expected = repr(eval(expression, {"__builtins__": {}}))  # noqa: S307 - the reference
        except ZeroDivisionError:
            with pytest.raises(ZeroDivisionError):
                evaluate(expression)
            continue
        assert repr(evaluate(expression)) == expected, expression


def test_known_benchmark_answers_are_unchanged():
    assert str(evaluate("847 * 0.15")) == str(847 * 0.15)
    assert evaluate("7919 * 6841") == 54173879
    assert evaluate("1, 2") == (1, 2)  # commas were allowed; eval made a tuple


@pytest.mark.parametrize("module", ["langchain_agent", "langgraph_agent"])
def test_demo_calculator_tools_refuse_huge_powers(module):
    pytest.importorskip("langchain_core")
    agents = __import__(f"agentprobe.agents.{module}", fromlist=["_make_tools"])
    calculator = next(t for t in agents._make_tools() if t.name == "calculator")
    started = time.perf_counter()
    out = calculator.invoke({"expression": "9**9**9**9"})
    assert "too large" in out and time.perf_counter() - started < 0.5
    assert calculator.invoke({"expression": "7919 * 6841"}) == "54173879"


def test_no_eval_calls_remain_in_the_package():
    root = pathlib.Path(__file__).parents[1] / "agentprobe"
    offenders = []
    for path in root.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Call) and getattr(node.func, "id", None) in ("eval", "exec"):
                offenders.append(f"{path.relative_to(root)}:{node.lineno}")
    assert offenders == []


def _python(code, **env):
    return subprocess.run(
        [sys.executable, "-c", code], env={**os.environ, **env}, capture_output=True, text=True
    )


def test_a_bad_environment_variable_does_not_break_the_import():
    done = _python("import agentprobe.config; print('imported')", AGENTPROBE_PROMETHEUS_PORT="abc")
    assert done.returncode == 0 and "imported" in done.stdout, done.stderr


def test_settings_report_a_bad_port_clearly_when_used():
    done = _python("from agentprobe.config import settings", AGENTPROBE_PROMETHEUS_PORT="abc")
    assert done.returncode != 0
    assert "AGENTPROBE_PROMETHEUS_PORT must be a port number, got 'abc'" in done.stderr


def test_settings_are_read_once_on_first_use(monkeypatch):
    import agentprobe.config as config

    monkeypatch.setattr(config, "_settings", None)
    monkeypatch.setenv("AGENTPROBE_PROMETHEUS_PORT", "9100")
    first = config.settings
    monkeypatch.setenv("AGENTPROBE_PROMETHEUS_PORT", "9200")
    assert config.settings is first and first.prometheus_port == 9100
    with pytest.raises(AttributeError):
        config.no_such_setting  # noqa: B018


@pytest.mark.parametrize(
    "expression",
    [
        "(1,)*1000000",  # review of #139: built a million-element tuple
        "1000000*(1,)",
        "(1,2)+(3,4)",
        "((1,),)*1000000",  # nested
        "-(1,)",
        "(1,)*(10**9)",
        "((1,2),3)*2",
    ],
)
def test_tuples_cannot_be_operands(expression):
    """Rejected before the operation runs, so nothing is allocated."""
    started = time.perf_counter()
    with pytest.raises(ValueError, match="only supported on numbers"):
        evaluate(expression)
    assert time.perf_counter() - started < 0.1


def test_plain_and_nested_tuples_are_still_values():
    assert evaluate("1, 2") == (1, 2)
    assert evaluate("(1, 2), 3 * 4") == ((1, 2), 12)


def test_output_stays_small_through_the_real_tool():
    pytest.importorskip("langchain_core")
    from agentprobe.agents import langgraph_agent

    calculator = next(t for t in langgraph_agent._make_tools() if t.name == "calculator")
    out = calculator.invoke({"expression": "(1,)*1000000"})
    assert "only supported on numbers" in out and len(out) < 200
