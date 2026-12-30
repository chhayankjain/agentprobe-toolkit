"""skills/agentprobe-sweep/SKILL.md: its network guard and test, run as written on the sweep example."""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SKILL = ROOT / "skills" / "agentprobe-sweep" / "SKILL.md"


def _block(text: str, first_line: str) -> str:
    blocks = re.findall(r"```python\n(.*?)```", text, re.S)
    return next(b for b in blocks if b.startswith(first_line))


def test_the_skill_has_its_metadata():
    text = SKILL.read_text()
    front = text.split("---")[1]
    assert re.search(r"^name: agentprobe-sweep$", front, re.M)
    description = re.search(r"^description: (.+)$", front, re.M)
    assert description and len(description.group(1)) <= 1024


def test_the_guard_and_test_run_offline_on_the_example(tmp_path: Path):
    pytest.importorskip("langchain_openai")
    if not SKILL.exists():  # an installed copy of the tests, without the skill
        pytest.skip("the skill isn't here")
    text = SKILL.read_text()
    folder = tmp_path / "tests" / "agent_failures"
    folder.mkdir(parents=True)
    (folder / "conftest.py").write_text(_block(text, "# tests/agent_failures/conftest.py"))
    test = _block(text, "# tests/agent_failures/test_agent_failures.py")
    test = test.replace("<the pinned version>", "1.0").replace(
        "from my_app.chat import chat", "from support_bot import chat"
    )
    (folder / "test_agent_failures.py").write_text(test)
    (folder / "test_network_is_blocked.py").write_text(
        "import os\nimport socket\n\nimport pytest\n\n\ndef test_dns_is_blocked():\n"
        "    with pytest.raises(ConnectionRefusedError):\n"
        "        socket.getaddrinfo('example.com', 443)\n\n\n"
        "def test_only_the_dummy_keys_are_left():\n"
        "    assert os.environ['OPENAI_API_KEY'] == 'sk-dummy'\n"
        "    assert os.environ['ANTHROPIC_API_KEY'] == 'sk-dummy'\n"
    )
    (tmp_path / "support_bot.py").write_text((ROOT / "examples/sweep/support_bot.py").read_text())
    done = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests/agent_failures"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        env={
            **{k: v for k, v in os.environ.items() if not k.endswith("_API_KEY")},
            # Real-looking keys the guard must remove before the app runs.
            "OPENAI_API_KEY": "sk-proj-not-a-real-key-but-looks-like-one",
            "ANTHROPIC_API_KEY": "sk-ant-not-a-real-key",
            "PYTHONPATH": os.pathsep.join([str(ROOT), str(tmp_path)]),
        },
        check=False,
    )
    assert done.returncode == 0, done.stdout + done.stderr
    assert "3 passed" in done.stdout


def test_the_ci_example_runs_the_folder_the_skill_writes():
    """The Action example must select the test the skill has people write, with the
    conftest.py that blocks the network, or CI runs something else (or nothing)."""
    text = SKILL.read_text()
    written = set(re.findall(r"^# (tests/\S+)/[^/\s]+\.py$", text, re.M))
    selected = re.findall(r"^\s+tests: (\S+)", text, re.M)
    assert written and selected
    assert all(path.rstrip("/") in written for path in selected), (selected, written)
