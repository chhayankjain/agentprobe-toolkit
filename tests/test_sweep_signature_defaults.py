"""An option passed with its default value is the same sweep as one that leaves it out."""

from __future__ import annotations

import inspect
from typing import Any

import pytest

from agentprobe.sweep import _IDENTITY_OPTIONS, _sweep_signature, sweep

DEFAULTS = {n: inspect.signature(sweep).parameters[n].default for n in _IDENTITY_OPTIONS}


@pytest.mark.parametrize("name", _IDENTITY_OPTIONS)
def test_a_default_passed_explicitly_changes_nothing(name: str) -> None:
    assert _sweep_signature("q", {name: DEFAULTS[name]}) == _sweep_signature("q", {})


@pytest.mark.parametrize(
    "options",
    [
        {"tools_from": []},
        {"output_tools": []},
        {"extra_tool_args": set()},
        {"overrides": {}},
        {"tools_catch_errors": {}},
        {"timeout": 120},
    ],
)
def test_an_empty_or_equal_value_changes_nothing(options: dict[str, Any]) -> None:
    assert _sweep_signature("q", options) == _sweep_signature("q", {})


@pytest.mark.parametrize(
    "options",
    [
        {"followup": False},
        {"max_tools": 6},
        {"timeout": 60},
        {"include": ["stuck"]},
        {"include": []},
        {"tools": []},
        {"session": ""},
        {"tools_from": ["app:TOOLS"]},
    ],
)
def test_another_value_is_another_sweep(options: dict[str, Any]) -> None:
    assert _sweep_signature("q", options) != _sweep_signature("q", {})
