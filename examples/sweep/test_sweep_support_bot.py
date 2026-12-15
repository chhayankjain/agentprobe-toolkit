"""One test per bot: the sweep runs the standard failures with no scenarios and no wiring."""

import os

import pytest

os.environ.setdefault("OPENAI_API_KEY", "sk-dummy-never-used")  # the sweep intercepts the model
pytest.importorskip("langchain_openai")

from support_bot import build_chat, chat  # noqa: E402

from agentprobe.sweep import sweep  # noqa: E402


def test_the_hardened_bot_survives_the_sweep():
    sweep(chat, "Where is order 42?").assert_ok()


def test_the_default_setup_is_caught():
    report = sweep(build_chat(hardened=False), "Where is order 42?")
    print(report)
    assert set(report.causes()) >= {"tool_failure", "unbounded"}
