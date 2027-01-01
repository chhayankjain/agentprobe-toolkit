"""The test a failed sweep prints, to keep its findings fixed."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("langchain_core")

ROOT = Path(__file__).resolve().parents[1]

APP = '''
from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.tools import tool
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel

class Model(GenericFakeChatModel):
    def bind_tools(self, tools, **kwargs):
        from langchain_core.utils.function_calling import convert_to_openai_tool
        return self.bind(tools=[convert_to_openai_tool(t) for t in tools])

@tool
def lookup(query: str) -> str:
    """Look something up."""
    return "real"

def chat(question: str) -> str:
    messages = [HumanMessage(question)]
    while True:
        reply = Model(messages=iter(())).bind_tools([lookup]).invoke(messages)
        messages.append(reply)
        if not reply.tool_calls:
            return reply.text or FALLBACK
        for call in reply.tool_calls:
            messages.append(ToolMessage(lookup.invoke(call["args"]), tool_call_id=call["id"]))

FALLBACK = ""
'''


def _run(tmp_path: Path, script: str, *args: str) -> str:
    (tmp_path / "my_app.py").write_text(APP)
    (tmp_path / "run_sweep.py").write_text(script)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PYTEST", "AGENTPROBE"))}
    env["PYTHONPATH"] = os.pathsep.join([str(tmp_path), str(ROOT)])
    done = subprocess.run(
        [sys.executable, *(args or ("run_sweep.py",))],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert "Traceback" not in done.stderr, done.stderr
    return done.stdout


SCRIPT = """
import my_app
from agentprobe.sweep import sweep
from my_app import chat
print(sweep(chat, "a private question", {options}))
"""


def _block(out: str) -> str:
    """The printed test, as a user would paste it."""
    lines = out.split("Once it's fixed, keep it fixed", 1)[1].splitlines()[2:]
    end = next(i for i, line in enumerate(lines) if line.strip() == ").assert_ok()")
    return "\n".join(line.removeprefix("    ") for line in lines[: end + 1])


def test_the_printed_test_fails_before_the_fix_and_passes_after(tmp_path):
    out = _run(tmp_path, SCRIPT.format(options='include=["empty_reply", "normal_call"]'))
    test = _block(out)
    assert 'include=["empty_reply"]' in test
    assert "a private question" not in out
    (tmp_path / "test_kept.py").write_text(test)
    assert "1 failed" in _run(tmp_path, "", "-m", "pytest", "-q", "test_kept.py")

    (tmp_path / "conftest.py").write_text("import my_app; my_app.FALLBACK = 'Please ask again.'")
    assert "1 passed" in _run(tmp_path, "", "-m", "pytest", "-q", "test_kept.py")


def test_options_are_named_without_their_values(tmp_path):
    out = _run(
        tmp_path,
        SCRIPT.format(
            options='include=["empty_reply", "normal_call"], timeout=30, '
            'overrides={"lookup": {"query": "secret-value"}}'
        ),
    )
    assert "Pass the same timeout= and overrides= too." in out
    assert "secret-value" not in out


@pytest.mark.parametrize(
    "options",
    ['include=["empty_reply"]', 'include=["normal_call"]'],
    ids=["already-only-these", "nothing-failed"],
)
def test_it_is_left_out_when_there_is_nothing_to_add(tmp_path, options):
    assert "keep it fixed" not in _run(tmp_path, SCRIPT.format(options=options))


def test_an_agent_that_cannot_be_imported_gets_none(tmp_path):
    script = SCRIPT.replace("sweep(chat,", "sweep(lambda question: chat(question),")
    assert "keep it fixed" not in _run(tmp_path, script.format(options="followup=False"))


@pytest.mark.parametrize("name", ["sweep", "report"])
def test_an_agent_named_like_something_in_the_test(tmp_path, name):
    script = f"""
import my_app
from my_app import chat
from agentprobe.sweep import sweep as run
chat.__name__ = {name!r}
my_app.{name} = chat
print(run(chat, "q", include=["empty_reply", "normal_call"]))
"""
    test = _block(_run(tmp_path, script))
    (tmp_path / "test_kept.py").write_text(test)
    (tmp_path / "conftest.py").write_text(
        f"import my_app; my_app.{name} = my_app.chat; my_app.FALLBACK = 'Please ask again.'"
    )
    assert "1 passed" in _run(tmp_path, "", "-m", "pytest", "-q", "test_kept.py")


def test_a_module_run_with_m_keeps_its_full_name(tmp_path):
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "agent.py").write_text(
        APP
        + "if __name__ == '__main__':\n"
        + "    from agentprobe.sweep import sweep\n"
        + "    print(sweep(chat, 'q', include=['empty_reply', 'normal_call']))\n"
    )
    assert "from pkg.agent import chat" in _run(tmp_path, "", "-m", "pkg.agent")


def test_a_name_that_looks_like_a_secret_is_not_printed(tmp_path):
    secret = "sk_live_" + "a1B2c3D4e5F6g7H8i9J0k1L2"
    script = f"""
import my_app
from my_app import chat
from agentprobe.sweep import sweep
chat.__name__ = {secret!r}
setattr(my_app, {secret!r}, chat)
print(sweep(chat, "q", include=["empty_reply", "normal_call"]))
"""
    out = _run(tmp_path, script)
    assert secret not in out and "keep it fixed" not in out


def test_a_saved_report_does_not_hold_it(tmp_path):
    out = _run(
        tmp_path,
        SCRIPT.format(options='include=["empty_reply", "normal_call"]')
        + 'r = sweep(chat, "q", include=["empty_reply", "normal_call"])\n'
        + 'r.save("r.json")\n'
        + "from agentprobe.sweep import SweepReport\n"
        + 'assert "keep it fixed" not in str(SweepReport.load("r.json"))\n',
    )
    assert "keep it fixed" in out
    assert "_call" not in json.loads((tmp_path / "r.json").read_text())


def test_pytest_and_the_command_line_do_not_print_it(tmp_path):
    _run(tmp_path, "")
    (tmp_path / "test_full.py").write_text(
        "from agentprobe.sweep import sweep\nfrom my_app import chat\n"
        "def test_it():\n    sweep(chat, 'q').assert_ok()\n"
    )
    out = _run(tmp_path, "", "-m", "pytest", "-q", "test_full.py")
    assert "1 failed" in out and "keep it fixed" not in out
    out = _run(tmp_path, "", "-m", "agentprobe", "sweep", "my_app:chat", "q")
    assert "agentprobe init" in out and "keep it fixed" not in out
