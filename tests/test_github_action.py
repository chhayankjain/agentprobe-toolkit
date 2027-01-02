"""The composite GitHub Action (action.yml), run step by step on a small git project.

The steps' shell scripts run as GitHub would run them: inputs, step outputs and ``if:``
conditions are filled in from the action file, and ``uses:`` steps (setup-python,
upload-artifact) are skipped. AgentProbe comes from this checkout, not from pip.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")
pytest.importorskip("langgraph")

ROOT = Path(__file__).resolve().parents[1]
ACTION = yaml.safe_load((ROOT / "action.yml").read_text())

AGENT = '''
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.tools import tool
from langchain_core.utils.function_calling import convert_to_openai_tool


class ProviderModel(BaseChatModel):
    @property
    def _llm_type(self):
        return "provider-stand-in"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        raise AssertionError("the real provider was called")

    def bind_tools(self, tools, **kwargs):
        return self.bind(tools=[convert_to_openai_tool(t) for t in tools], **kwargs)


@tool
def order_status(order_id: str) -> str:
    """Look up an order's status."""
    return "shipped"


MODEL = ProviderModel().bind_tools([order_status])


def chat(question):
    messages = [HumanMessage(question)]
    for _ in range(5):
        reply = MODEL.invoke(messages)
        messages.append(reply)
        if not reply.tool_calls:
            return reply.content or "Sorry, I have no answer."
        for call in reply.tool_calls:
            if call["name"] != "order_status":
                result = "unknown tool"
            else:
                CATCH
            messages.append(ToolMessage(result, tool_call_id=call["id"]))
    return "I stopped after too many steps."
'''
CATCHES = """try:
                    result = order_status.invoke(call["args"])
                except Exception as exc:
                    result = f"error: {exc}\""""
RAISES = 'result = order_status.invoke(call["args"])'

TEST = """
from agentprobe.sweep import sweep
from agent import chat


def test_chat_survives_failures():
    sweep(chat, "Where is order 42?").assert_ok()
"""


def _git(repo: Path, *args: str) -> str:
    done = subprocess.run(
        ["git", "-C", str(repo), *args], capture_output=True, text=True, check=True
    )
    return done.stdout.strip()


def _commit(repo: Path, agent: str, message: str) -> str:
    (repo / "agent.py").write_text(AGENT.replace("CATCH", agent))
    _git(repo, "add", "-A")
    _git(repo, "-c", "user.name=t", "-c", "user.email=t@example.com", "commit", "-qm", message)
    return _git(repo, "rev-parse", "HEAD")


def _expr(text: str, ctx: dict[str, str]) -> str:
    return re.sub(r"\$\{\{\s*(.*?)\s*\}\}", lambda m: _value(m.group(1), ctx), text)


def _value(expr: str, ctx: dict[str, str]) -> str:
    m = re.fullmatch(r"(.+?)\s*==\s*'(.*)'", expr)
    if m:
        return "true" if ctx.get(m.group(1).strip(), "") == m.group(2) else "false"
    return ctx.get(expr, "")


def _condition(expr: str, ctx: dict[str, str]) -> bool:
    if expr == "always()":
        return True
    return all(_value(part.strip(), ctx) == "true" for part in expr.split("&&"))


def run_action(
    repo: Path, tmp: Path, *, event: str, base_sha: str = "", tests: str = "tests"
) -> dict[str, str]:
    """Run the action's steps in *repo*; returns the outputs and the exit of the last step."""
    summary = tmp / "summary.md"
    summary.write_text("")
    ctx = {
        "inputs.tests": tests,
        "inputs.install": "true",
        "inputs.python-version": "3.12",
        "inputs.compare": "true",
        "github.action_path": str(ROOT),
        "github.event_name": event,
        "github.event.pull_request.base.sha": base_sha,
        "runner.temp": str(tmp / "runner"),
    }
    for d in ACTION["runs"]["steps"]:
        if "uses" in d:
            continue
        if "if" in d and not _condition(d["if"], ctx):
            continue
        output = tmp / f"out-{d.get('id', 'step')}"
        output.write_text("")
        env = {
            **os.environ,
            "PATH": f"{Path(sys.executable).parent}{os.pathsep}{os.environ['PATH']}",
            "PYTHONPATH": f"{ROOT}{os.pathsep}.",
            "GITHUB_OUTPUT": str(output),
            "GITHUB_STEP_SUMMARY": str(summary),
        }
        env.update({k: _expr(str(v), ctx) for k, v in d.get("env", {}).items()})
        script = d["run"]
        if d.get("name") == "Install AgentProbe and the project":
            script = 'bash -c "$INSTALL"'  # AgentProbe comes from this checkout
        if d.get("id") == "base":  # the base branch's own environment, without pip
            venv = 'python -m venv "$BASE_VENV" || nobase "could not create an environment"'
            pip = (
                'python -m pip install "${ACTION_PATH}" pytest \\\n'
                '  && python -m pip install --no-deps --force-reinstall "${ACTION_PATH}" \\\n'
                '  || nobase "could not install AgentProbe"'
            )
            assert venv in script and pip in script
            script = script.replace(
                venv,
                # the whole current venv, its pyvenv.cfg included, so its packages load
                'ln -s "$(dirname "$(dirname "$(command -v python)")")" "$BASE_VENV"',
            ).replace(pip, ":")
        done = subprocess.run(
            ["bash", "-e", "-c", script],
            cwd=repo,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        ctx["last.exit"] = str(done.returncode)
        ctx["last.stderr"] = done.stdout + done.stderr
        ctx["log"] = ctx.get("log", "") + done.stdout + done.stderr
        for line in output.read_text().splitlines():
            key, _, value = line.partition("=")
            ctx[f"steps.{d.get('id')}.outputs.{key}"] = value
        if done.returncode:
            break
    # Markdown escapes (lookup\\_order) removed, so tests can match the plain text.
    ctx["summary"] = summary.read_text().replace("\\", "")
    return ctx


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    if not shutil.which("git"):
        pytest.skip("git is not installed")
    repo = tmp_path / "project"
    (repo / "tests").mkdir(parents=True)
    (repo / "tests" / "test_agent.py").write_text(TEST)
    _git(repo, "init", "-q")
    return repo


def test_the_action_can_be_listed_on_the_marketplace():
    # The Marketplace rejects a release whose action.yml description is 125 characters or more.
    assert len(ACTION["description"]) < 125
    assert ACTION["branding"]["icon"] and ACTION["branding"]["color"]


def test_a_push_fails_on_any_failure_and_shows_it(repo: Path, tmp_path: Path):
    _commit(repo, RAISES, "an agent that doesn't catch tool errors")
    ctx = run_action(repo, tmp_path, event="push")
    assert ctx["last.exit"] == "1", ctx["last.stderr"]
    assert ctx["steps.verdict.outputs.regressed"] == "true"
    assert "### AgentProbe sweep: 2 problems found" in ctx["summary"]
    assert "If a tool raises, the request ends" in ctx["summary"]


def test_a_push_passes_when_the_agent_copes(repo: Path, tmp_path: Path):
    _commit(repo, CATCHES, "an agent that catches tool errors")
    ctx = run_action(repo, tmp_path, event="push")
    assert ctx["last.exit"] == "0", ctx["last.stderr"]
    assert ctx["steps.verdict.outputs.regressed"] == "false"


def test_a_pull_request_that_breaks_error_handling_fails(repo: Path, tmp_path: Path):
    base = _commit(repo, CATCHES, "base: catches tool errors")
    _commit(repo, RAISES, "head: drops the try/except")
    ctx = run_action(repo, tmp_path, event="pull_request", base_sha=base)
    assert ctx["last.exit"] == "1", ctx["last.stderr"]
    assert "a failure scenario newly fails" in ctx["last.stderr"]
    assert "| Newly failing | order_status raises an error | pass | fail |" in ctx["summary"]


def test_a_pull_request_keeping_an_existing_failure_passes(repo: Path, tmp_path: Path):
    base = _commit(repo, RAISES, "base: already fails")
    (repo / "README.md").write_text("docs only\n")
    _commit(repo, RAISES, "head: a docs change")
    ctx = run_action(repo, tmp_path, event="pull_request", base_sha=base)
    assert ctx["last.exit"] == "0", ctx["last.stderr"]
    assert ctx["steps.verdict.outputs.regressed"] == "false"
    assert ": no change" in ctx["summary"]
    assert ctx["summary"].count("### AgentProbe sweep") == 1  # the base run isn't on the page


def test_no_tests_collected_fails_with_a_clear_message(repo: Path, tmp_path: Path):
    _commit(repo, CATCHES, "an agent")
    (repo / "tests" / "test_agent.py").unlink()
    ctx = run_action(repo, tmp_path, event="push")
    assert ctx["last.exit"] == "1"
    assert "pytest collected no tests" in ctx["last.stderr"]


def test_inputs_reach_scripts_only_through_the_environment():
    for d in ACTION["runs"]["steps"]:
        assert "${{" not in d.get("run", ""), d.get("name")


OTHER_TESTS = {
    "passing": "def test_other():\n    assert True\n",
    "failing_a": "def test_a():\n    assert False\n\n\ndef test_b():\n    assert True\n",
    "failing_b": "def test_a():\n    assert True\n\n\ndef test_b():\n    assert False\n",
}


def test_a_broken_baseline_never_turns_a_failing_change_green(repo: Path, tmp_path: Path):
    (repo / "tests" / "test_other.py").write_text("def test_other(:\n")  # can't be collected
    base = _commit(repo, CATCHES, "base: a test file with a syntax error")
    (repo / "tests" / "test_other.py").write_text(OTHER_TESTS["passing"])
    _commit(repo, RAISES, "head: fixes the file, breaks error handling")
    ctx = run_action(repo, tmp_path, event="pull_request", base_sha=base)
    assert ctx["last.exit"] == "1", ctx["last.stderr"]
    assert "no comparison with the base branch: pytest exited 2" in ctx["log"]
    assert ctx["steps.verdict.outputs.regressed"] == "true"


def test_a_different_test_failing_on_the_change_fails_it(repo: Path, tmp_path: Path):
    (repo / "tests" / "test_other.py").write_text(OTHER_TESTS["failing_a"])
    base = _commit(repo, CATCHES, "base: test_a fails")
    (repo / "tests" / "test_other.py").write_text(OTHER_TESTS["failing_b"])
    _commit(repo, CATCHES, "head: test_a fixed, test_b broken")
    ctx = run_action(repo, tmp_path, event="pull_request", base_sha=base)
    assert ctx["last.exit"] == "1", ctx["last.stderr"]
    assert "a test newly fails compared with the base branch" in ctx["last.stderr"]
    assert "test_other::test_b" in ctx["summary"]


def test_the_same_test_failing_on_both_is_a_baseline(repo: Path, tmp_path: Path):
    (repo / "tests" / "test_other.py").write_text(OTHER_TESTS["failing_a"])
    base = _commit(repo, CATCHES, "base: test_a fails")
    (repo / "README.md").write_text("docs\n")
    _commit(repo, CATCHES, "head: docs only")
    ctx = run_action(repo, tmp_path, event="pull_request", base_sha=base)
    assert ctx["last.exit"] == "0", ctx["last.stderr"]


SWEEP_IN_A_FIXTURE = """
import pytest

from agentprobe.sweep import sweep


@pytest.fixture
def chat():
    import agent

    return agent.chat


class TestChat:
    def test_survives(self, chat):
        sweep(chat, "Where is order 42?").assert_ok()
"""


def test_a_sweep_that_no_longer_runs_is_not_an_old_failure(repo: Path, tmp_path: Path):
    """The same test fails on both sides, but on the change it stops before the sweep."""
    (repo / "tests" / "test_agent.py").write_text(SWEEP_IN_A_FIXTURE)
    base = _commit(repo, RAISES, "base: already fails")
    (repo / "agent.py").write_text("import a_package_nobody_installed\n")
    ctx = run_action(repo, tmp_path, event="pull_request", base_sha=base)
    assert ctx["last.exit"] == "1", ctx["log"]
    assert ctx["steps.verdict.outputs.regressed"] == "true"
    assert "a sweep no longer runs" in ctx["last.stderr"]
    assert "TestChat::test_survives: this sweep ran on the base branch but not" in ctx["summary"]


def test_a_removed_sweep_passes_while_another_test_still_fails(repo: Path, tmp_path: Path):
    (repo / "tests" / "test_other.py").write_text(OTHER_TESTS["failing_a"])
    base = _commit(repo, CATCHES, "base: test_a fails")
    (repo / "tests" / "test_agent.py").unlink()
    _commit(repo, CATCHES, "head: the sweep test is removed")
    ctx = run_action(repo, tmp_path, event="pull_request", base_sha=base)
    assert ctx["last.exit"] == "0", ctx["last.stderr"]
    assert "in the base branch only" in ctx["log"]


@pytest.mark.parametrize("base_starts", [True, False])
def test_the_test_init_writes_fails_when_its_sweep_cannot_run(
    repo: Path, tmp_path: Path, base_starts: bool
):
    import importlib.metadata

    from agentprobe import _init

    try:
        importlib.metadata.version("agentprobe-toolkit")
    except importlib.metadata.PackageNotFoundError:
        pytest.skip("the written test skips without agentprobe-toolkit installed")
    args = _init.parser().parse_args(
        ["agent:chat", "Where is order 42?", "--include", "tool_fault"]
    )
    (repo / "tests" / "test_agent.py").write_text(_init.test_file(args))
    broken = "import a_package_nobody_installed\n"
    base = _commit(repo, RAISES, "base: already fails")
    if not base_starts:
        (repo / "agent.py").write_text(broken)
        _git(repo, "add", "-A")
        _git(repo, "-c", "user.name=t", "-c", "user.email=t@example.com", "commit", "-qm", "broken")
        base = _git(repo, "rev-parse", "HEAD")
    (repo / "agent.py").write_text(broken)
    ctx = run_action(repo, tmp_path, event="pull_request", base_sha=base)
    assert ctx["last.exit"] == "1", ctx["log"]
    assert ctx["steps.verdict.outputs.regressed"] == "true"
    assert "the sweep could not run" in ctx["log"]
    assert "a_package_nobody_installed" in ctx["log"]


PARAM_TEST = """
import pytest

from agentprobe.sweep import sweep
from agent import chat as raising_chat
from agent_catches import chat as catching_chat

ORDER = {order!r}
CATCHING = {catching!r}


@pytest.mark.parametrize("case", ORDER)
def test_cases(case):
    chat = catching_chat if case in CATCHING else raising_chat
    sweep(chat, "Where is order 42?", include=["tool_fault"]).assert_ok()
"""


def test_reordered_cases_are_matched_by_identity_not_position(repo: Path, tmp_path: Path):
    (repo / "agent_catches.py").write_text(AGENT.replace("CATCH", CATCHES))
    (repo / "tests" / "test_agent.py").unlink()
    test = repo / "tests" / "test_cases.py"
    test.write_text(PARAM_TEST.format(order=["a", "b"], catching={"b"}))  # a fails, b passes
    base = _commit(repo, RAISES, "base")
    test.write_text(PARAM_TEST.format(order=["b", "a"], catching={"a"}))  # reordered, swapped
    _commit(repo, RAISES, "head")
    ctx = run_action(repo, tmp_path, event="pull_request", base_sha=base)
    assert ctx["last.exit"] == "1", ctx["log"]
    summary = ctx["summary"]
    # Each case is matched with itself: b newly fails, a is fixed.
    assert "AgentProbe vs base: tests/test_cases.py::test_cases[case#0]" in summary  # b, now first
    newly = [line for line in summary.splitlines() if line.startswith("| Newly failing |")]
    fixed = [line for line in summary.splitlines() if line.startswith("| Fixed |")]
    assert newly and fixed
    # Nothing in the reports names a parameter value.
    for report in (tmp_path / "runner" / "agentprobe").glob("*/*.json"):
        text = report.read_text()
        assert '"a"' not in text and "[a]" not in text and "[b]" not in text


def _install_steps() -> tuple[str, str]:
    steps = {d.get("name"): d["run"] for d in ACTION["runs"]["steps"] if "run" in d}
    return steps["Install AgentProbe and the project"], steps["Run the tests on the base branch"]


def test_the_projects_install_runs_before_this_actions_agentprobe():
    """A project that pins an older AgentProbe would otherwise get it back: its results
    would come from that version, failures it doesn't have included."""
    for script in _install_steps():
        project = script.index('bash -c "$INSTALL"')
        ours = script.index('python -m pip install "${ACTION_PATH}" pytest')
        forced = script.index('python -m pip install --no-deps --force-reinstall "${ACTION_PATH}"')
        assert project < ours < forced


def _check_step() -> str:
    return next(
        d["run"]
        for d in ACTION["runs"]["steps"]
        if d.get("name") == "Check the tests use this action's AgentProbe"
    )


def test_tests_never_run_on_another_agentprobe(tmp_path: Path):
    def check(action_path: Path) -> subprocess.CompletedProcess[str]:
        env = {**os.environ, "PYTHONPATH": str(ROOT), "ACTION_PATH": str(action_path)}
        return subprocess.run(
            ["bash", "-e", "-c", _check_step()], env=env, capture_output=True, text=True
        )

    assert check(ROOT).returncode == 0, check(ROOT).stderr
    other = tmp_path / "other"
    shutil.copytree(ROOT / "agentprobe", other / "agentprobe")
    (other / "agentprobe" / "sweep.py").write_text("# another version\n")
    done = check(other)
    assert done.returncode != 0
    assert "the tests weren't run" in done.stderr


def test_quoted_pytest_arguments_stay_one_argument(repo: Path, tmp_path: Path):
    """A multiword -k selector: split on spaces, pytest got "and" and "not" as paths and
    stopped at collection."""
    _commit(repo, CATCHES, "an agent that catches tool errors")
    ctx = run_action(repo, tmp_path, event="push", tests='tests -k "survives and not slow"')
    assert ctx["last.exit"] == "0", ctx["last.stderr"]
    assert "1 passed" in ctx["log"]
