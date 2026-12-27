"""Calling the ``agentprobe.sweep`` module raises a clear TypeError."""

from __future__ import annotations

import importlib
import inspect
import subprocess
import sys
import types

import pytest


def test_calling_from_agentprobe_import_sweep_names_correct_import() -> None:
    from agentprobe import sweep

    with pytest.raises(TypeError, match="from agentprobe\\.sweep import sweep"):
        sweep(lambda _q: "ok", "Where is order 42?")  # type: ignore[operator]


def test_calling_imported_sweep_module_directly_raises_type_error() -> None:
    import agentprobe.sweep

    assert isinstance(agentprobe.sweep, types.ModuleType)
    assert inspect.ismodule(agentprobe.sweep)

    with pytest.raises(TypeError, match="from agentprobe\\.sweep import sweep"):
        agentprobe.sweep()  # type: ignore[operator]


def test_from_agentprobe_sweep_import_sweep_unchanged() -> None:
    import agentprobe.sweep as sweep_module
    from agentprobe.sweep import sweep

    assert inspect.isfunction(sweep)
    assert sweep is sweep_module.sweep


def test_reload_preserves_callable_module_error() -> None:
    import agentprobe.sweep as sweep_module

    reloaded = importlib.reload(sweep_module)
    assert isinstance(reloaded, types.ModuleType)

    with pytest.raises(TypeError, match="from agentprobe\\.sweep import sweep"):
        reloaded()  # type: ignore[operator]


def test_import_agentprobe_does_not_eagerly_import_sweep() -> None:
    code = "import sys, agentprobe; assert 'agentprobe.sweep' not in sys.modules"
    result = subprocess.run(
        [sys.executable, "-c", code],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def test_runpy_as_main_does_not_mutate_caller_main_module() -> None:
    code = (
        "import runpy, sys, types; "
        "runpy.run_module('agentprobe.sweep', run_name='__main__'); "
        "assert type(sys.modules['__main__']) is types.ModuleType; "
        "assert not callable(sys.modules['__main__'])"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
