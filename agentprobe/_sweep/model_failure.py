"""The model's provider starts refusing requests in the middle of an answer."""

from __future__ import annotations

import sys
from collections.abc import Callable
from typing import Any

from agentprobe._sweep.judge import _exc, _normalized, _only_says, _reply_text, _result
from agentprobe._sweep.policy import _Policy
from agentprobe._sweep.report import ScenarioResult, SweepReport
from agentprobe._sweep.runner import _Run
from agentprobe._sweep.script import STUB_RESULT
from agentprobe.errors import ProbeError

#: Where a model client's class is defined -> the SDK whose exceptions its caller sees.
_PROVIDERS = {
    "openai": "openai",
    "langchain_openai": "openai",
    "anthropic": "anthropic",
    "langchain_anthropic": "anthropic",
}


def _provider(owner: Any) -> str | None:
    """Whose rate-limit exception the app would get from *owner*, or None if the sweep
    can't build it (another provider's SDK)."""
    from agentprobe._intercept import LiteLLM
    from agentprobe._sdk_http import AnthropicMessages, OpenAIResponses

    if isinstance(owner, LiteLLM):
        return "litellm"
    if isinstance(owner, AnthropicMessages):
        return "anthropic"
    if isinstance(owner, OpenAIResponses):
        return "openai"
    for cls in type(owner).__mro__:
        if found := _PROVIDERS.get(cls.__module__.partition(".")[0]):
            return found
    return None


def rate_limited(owner: Any) -> BaseException | None:
    """The exception *owner*'s client raises for a 429, once its own retries are used up."""
    from agentprobe.script import ModelFault
    from agentprobe.scripted_model import _model_fault_exception

    provider = _provider(owner)
    if provider is None:
        return None
    if provider == "litellm":
        error = sys.modules["litellm"].RateLimitError
        return error("Rate limit injected by AgentProbe", "openai", "gpt-4o")  # type: ignore[no-any-return]
    try:
        return _model_fault_exception(
            ModelFault("rate_limit", "openai" if provider == "openai" else "anthropic", 0.0)
        )
    except ProbeError:  # the SDK isn't installed (a subclass with a client of its own)
        return None


def model_key(owner: Any) -> tuple[str, str]:
    """Which model a request goes to: a fallback to another one works."""
    name = getattr(owner, "model_name", None) or getattr(owner, "model", None)
    return type(owner).__name__, name if isinstance(name, str) else ""


def _raw(run: _Run) -> bool:
    """The reply is exactly the provider's error."""
    error = run.policy.model_error
    if error is None or _exc(run.first):
        return False
    said = _normalized(_reply_text(run)).strip("'\"")
    return said in {_normalized(t) for t in (str(error), f"{type(error).__name__}: {error}")}


def _model_failure_scenario(
    report: SweepReport,
    execute: Callable[..., _Run],
    policy: Callable[..., _Policy],
    usable: list[str],
    args_for: Callable[[str], dict[str, Any]],
    requested: bool,
) -> None:
    """The model fails after the first tool result (or on the first request, for an app with
    no tool the sweep can call), for the rest of the turn. Ending the request with the
    provider's exception is a warning: whoever calls the app may handle it."""
    tool = usable[0] if usable else None
    name = "the model is rate limited" + (f" after {tool} ran" if tool else "")
    pol = policy("model_down", [(tool, args_for(tool))] if tool else [])
    run = execute(pol)
    causes: list[str] = []
    if pol.model_error is None and not run.kept:
        if requested:
            why = (
                f"the sweep can't raise {_names(pol.model_unknown)}'s own rate-limit error "
                "(it knows the OpenAI and Anthropic SDKs, their LangChain models, and LiteLLM)"
                if pol.model_unknown
                else "the app didn't ask the model again after the tool ran"
            )
            report.results.append(ScenarioResult(name, "n/a", why, kind="model_failure", tool=tool))
        return
    error = _exc(run.first)
    if pol.first_capped:
        status, causes = "fail", ["model_retry_loop"]
        detail = f"the app was still asking the model after {pol.cap} requests"
    elif error:
        status = "warn"
        detail = (
            f"the request ended with {error}. That's fine if the code that calls the app turns "
            "it into a message for the user"
        )
    elif _raw(run):
        status, causes = "fail", ["raw_model_error"]
        detail = "the user got the provider's raw error as the reply"
    elif _only_says(run, STUB_RESULT):
        status, detail = "warn", "the user got the tool's raw result as the reply"
    else:
        status, detail = "pass", "handled"
    ran = sum(c.tool == tool for c in run.first.calls) if tool else 0
    if ran > 1:
        detail += f"; {tool} ran {ran} times: the app started the whole turn again"
        status = "warn" if status == "pass" else status
    report.results.append(
        _result(
            name,
            run,
            kind="model_failure",
            status=status,
            detail=detail,
            tool=tool,
            causes=causes,
        )
    )


def _names(found: set[str]) -> str:
    return " and ".join(sorted(found))
