"""intercept() refuses to start, clearly and before patching anything, when a framework
internal it hooks has changed; requests never slip through a half-installed intercept."""

from __future__ import annotations

import sys

import pytest

pytest.importorskip("langchain_core")

from langchain_core.language_models.chat_models import BaseChatModel  # noqa: E402
from langchain_core.tools import BaseTool  # noqa: E402

from agentprobe import _intercept  # noqa: E402
from agentprobe.testing import ProbeError, probe, script  # noqa: E402


def _enter_intercept() -> None:
    with probe(enforce=False) as p:  # only entering intercept() is under test
        model = p.model(script.reply("hi"))
        with p.intercept(model):
            pass


def test_a_missing_langchain_hook_is_named_and_nothing_is_patched(monkeypatch):
    run_before = BaseTool.run
    monkeypatch.delattr(BaseChatModel, "_generate_with_cache")
    with pytest.raises(ProbeError) as raised:
        _enter_intercept()
    message = str(raised.value)
    assert "BaseChatModel._generate_with_cache is missing" in message
    assert "langchain-core" in message and "no request was sent" in message
    assert BaseTool.run is run_before  # nothing was patched
    assert not _intercept.installed()


def test_intercept_works_again_once_the_hook_is_back(monkeypatch):
    with monkeypatch.context() as m:
        m.delattr(BaseChatModel, "_agenerate_with_cache")
        with pytest.raises(ProbeError, match="_agenerate_with_cache"):
            _enter_intercept()
    _enter_intercept()  # restored: no state left behind


@pytest.fixture
def openai_completions():
    return pytest.importorskip("openai.resources.chat.completions")  # openai>=1


def test_a_changed_openai_sdk_is_refused(monkeypatch, openai_completions):
    monkeypatch.delattr(openai_completions.Completions, "create")
    with pytest.raises(ProbeError, match=r"openai .*Completions\.create is missing"):
        _enter_intercept()
    assert not _intercept.installed()


def test_a_moved_openai_module_is_refused(monkeypatch, openai_completions):
    monkeypatch.setitem(sys.modules, "openai.resources.chat.completions", None)
    with pytest.raises(ProbeError, match="Completions moved"):
        _enter_intercept()


@pytest.mark.parametrize(
    ("sync_parse", "async_parse"),
    [(True, True), (True, False), (False, True), (False, False)],
    ids=["both", "sync-only", "async-only", "neither"],
)
def test_each_openai_parse_is_patched_when_it_exists(
    monkeypatch, openai_completions, sync_parse, async_parse
):
    sync_cls, async_cls = openai_completions.Completions, openai_completions.AsyncCompletions
    if not sync_parse:
        monkeypatch.delattr(sync_cls, "parse", raising=False)
    if not async_parse:
        monkeypatch.delattr(async_cls, "parse", raising=False)
    before = {
        (cls, name): getattr(cls, name, None)
        for cls in (sync_cls, async_cls)
        for name in ("create", "parse")
    }
    with probe(enforce=False) as p, p.intercept(p.model(script.reply("hi"))):
        for (cls, name), original in before.items():
            if original is not None:  # every method that exists is intercepted
                assert getattr(cls, name) is not original, f"{cls.__name__}.{name}"
    for (cls, name), original in before.items():
        assert getattr(cls, name, None) is original  # and restored afterwards


def test_an_unidentifiable_openai_sdk_is_refused(monkeypatch, openai_completions):
    import openai

    monkeypatch.setattr(_intercept, "_version", lambda package: "unknown")
    monkeypatch.setattr(openai, "__version__", "custom-build", raising=False)
    with pytest.raises(ProbeError, match="can't tell which openai SDK is installed"):
        _enter_intercept()
    assert not _intercept.installed()


def test_a_hook_that_is_no_longer_callable_is_refused(monkeypatch):
    monkeypatch.setattr(BaseTool, "run", None)
    with pytest.raises(ProbeError, match=r"BaseTool\.run is missing or not callable"):
        _enter_intercept()
