"""Hold the agent to a number of model calls when the model never stops calling a tool."""

import os

import pytest

os.environ.setdefault("OPENAI_API_KEY", "offline")  # the sweep intercepts the model
pytest.importorskip("langchain_openai")

from looping_agent import chat, chat_default_limit  # noqa: E402

from agentprobe.sweep import sweep  # noqa: E402

BUDGET = {"include": ["stuck"], "max_model_calls": 13, "over_budget": "fail"}


def test_a_looping_model_is_stopped():
    sweep(chat, "Where is my order?", **BUDGET).assert_ok()


def test_the_default_limit_goes_over_the_budget():
    report = sweep(chat_default_limit, "Where is my order?", **BUDGET)
    assert report.result("stuck").status == "fail"
