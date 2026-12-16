"""Release check: provider faults against a real OpenAI or Anthropic SDK.

Run by the release workflow against the built wheel, with each SDK at its latest version
and at its declared minimum (see RELEASE.md). The checks compare injected rate-limit and
timeout errors with ones the SDK itself raises over a mock transport, and run the retry
patterns the docs show.

Usage: python check_provider_sdks.py openai|anthropic
Prints one PASS/FAIL/SKIP line per check and exits non-zero on any failure or skip: the
release workflow builds each environment on purpose, so a check that can't run there means
the environment isn't what the release is checked against. Run it from
outside the repository root so it imports the installed wheel, not the source tree.
"""

from __future__ import annotations

import asyncio
import importlib
import json
import sys
import traceback

PROVIDER = sys.argv[1]
OTHER = "anthropic" if PROVIDER == "openai" else "openai"

import agentprobe  # noqa: E402
from agentprobe.testing import ProbeError, probe, script  # noqa: E402

sdk = importlib.import_module(PROVIDER)
results: list[tuple[str, bool, str]] = []


def check(name):
    def deco(fn):
        try:
            detail = fn() or ""
            results.append((name, True, detail))
        except Exception:  # noqa: BLE001
            results.append((name, False, traceback.format_exc(limit=3).strip().splitlines()[-1]))
        return fn

    return deco


@check("guide example: sync with_retry recovers from a 429")
def _():
    with probe() as p:
        model = p.model(
            script.rate_limited(provider=PROVIDER, retry_after=25),
            script.reply("Done."),
        )
        llm = model.langchain().with_retry(
            retry_if_exception_type=(sdk.RateLimitError,),
            wait_exponential_jitter=False,
            stop_after_attempt=2,
        )
        answer = llm.invoke("Do the task")
    assert answer.content == "Done.", answer.content
    assert [c.outcome for c in model.calls] == ["injected", "served"]
    assert model.calls[0].retry_after == 25
    assert p.gate().passed


@check("async with_retry recovers from a timeout")
def _():
    async def run():
        async with probe() as p:
            model = p.model(script.timed_out(provider=PROVIDER), script.reply("Done."))
            llm = model.langchain().with_retry(
                retry_if_exception_type=(sdk.APITimeoutError,),
                wait_exponential_jitter=False,
                stop_after_attempt=2,
            )
            answer = await llm.ainvoke("Do the task")
        assert answer.content == "Done."
        assert model.calls[0].fault == "timeout" and model.calls[0].retry_after is None
        assert p.gate().passed

    asyncio.run(run())


def _caught(step):
    with probe() as p:
        model = p.model(step)
        try:
            model.langchain().invoke("x")
        except BaseException as exc:  # noqa: BLE001
            caught = exc
        else:
            raise AssertionError("no exception raised")
    assert p.gate().passed  # a caught injected fault counts as exercised
    return caught, model


@check("429 looks like the SDK's own error to app code")
def _():
    exc, model = _caught(script.rate_limited(provider=PROVIDER, retry_after=7))
    assert type(exc) is sdk.RateLimitError, type(exc)
    assert isinstance(exc, sdk.APIStatusError) and isinstance(exc, sdk.APIError)
    assert exc.status_code == 429
    assert exc.response.status_code == 429
    assert exc.response.headers["retry-after"] == "7"
    assert exc.request.method == "POST"
    assert int(exc.response.headers["retry-after"]) == 7  # parses like a real header
    if PROVIDER == "openai":
        assert exc.response.json()["error"]["code"] == "rate_limit_exceeded"
        if hasattr(exc, "body"):  # SDKs that unwrap "error" (not openai 1.0.0)
            assert exc.code == "rate_limit_exceeded" and exc.type == "requests"
    else:
        assert exc.body["error"]["type"] == "rate_limit_error"
        assert getattr(exc, "type", "rate_limit_error") == "rate_limit_error"
    assert "Rate limit injected by AgentProbe" in str(exc)
    # The report keeps the fault type and retry_after, never the exception text.
    dumped = json.dumps(model.calls[0].to_dict())
    assert "injected by AgentProbe" not in dumped
    return f"str(exc)={str(exc)[:60]!r}"


def _real_sdk_errors():
    """A real 429 and a real timeout, produced by the SDK's own client over a mock transport."""
    exc_mod = importlib.import_module(PROVIDER + "._exceptions")
    hx = getattr(exc_mod, "httpx2", None) or getattr(exc_mod, "httpx")
    payload = (
        {
            "error": {
                "message": "m",
                "type": "requests",
                "param": None,
                "code": "rate_limit_exceeded",
            }
        }
        if PROVIDER == "openai"
        else {"type": "error", "error": {"type": "rate_limit_error", "message": "m"}}
    )

    def handler(req):
        if req.headers.get("x-mode") == "timeout":
            raise hx.ReadTimeout("timed out", request=req)
        return hx.Response(429, json=payload, headers={"retry-after": "7"})

    kw = dict(
        api_key="x", max_retries=0, http_client=hx.Client(transport=hx.MockTransport(handler))
    )
    client = sdk.OpenAI(**kw) if PROVIDER == "openai" else sdk.Anthropic(**kw)
    out = []
    for mode in ("429", "timeout"):
        try:
            if PROVIDER == "openai":
                client.chat.completions.create(
                    model="m",
                    messages=[{"role": "user", "content": "hi"}],
                    extra_headers={"x-mode": mode},
                )
            else:
                client.messages.create(
                    model="m",
                    max_tokens=5,
                    messages=[{"role": "user", "content": "hi"}],
                    extra_headers={"x-mode": mode},
                )
        except sdk.APIError as e:
            out.append(e)
    return out


@check("injected 429 and timeout match SDK-generated ones (mock transport)")
def _():
    real_429, real_timeout = _real_sdk_errors()
    fake_429, _ = _caught(script.rate_limited(provider=PROVIDER, retry_after=7))
    fake_timeout, _ = _caught(script.timed_out(provider=PROVIDER))
    assert type(fake_429) is type(real_429) and type(fake_timeout) is type(real_timeout)
    assert type(fake_429.response) is type(real_429.response), (
        type(fake_429.response),
        type(real_429.response),
    )
    assert type(fake_429.request) is type(real_429.request)
    assert type(fake_timeout.request) is type(real_timeout.request)
    real_json, fake_json = real_429.response.json(), fake_429.response.json()
    fake_json_cmp = json.loads(
        json.dumps(fake_json).replace("Rate limit injected by AgentProbe", "m")
    )
    assert fake_json_cmp == real_json, (fake_json, real_json)
    for attr in ("status_code", "code", "type", "param", "body"):
        r, f = getattr(real_429, attr, None), getattr(fake_429, attr, None)
        if attr == "body" and f is not None:
            f = json.loads(json.dumps(f).replace("Rate limit injected by AgentProbe", "m"))
        assert r == f, (attr, f, r)
    for h in ("retry-after", "content-type"):
        assert fake_429.response.headers.get(h) == real_429.response.headers.get(h), h
    return f"response {type(fake_429.response).__module__}.Response, json matches"


@check("timeout looks like the SDK's own error to app code")
def _():
    exc, _ = _caught(script.timed_out(provider=PROVIDER))
    assert type(exc) is sdk.APITimeoutError, type(exc)
    assert isinstance(exc, sdk.APIConnectionError) and isinstance(exc, sdk.APIError)
    assert not isinstance(exc, sdk.APIStatusError)
    assert exc.request.method == "POST"
    return f"str(exc)={str(exc)!r}"


@check("hand-written retry loop honors retry-after from the response header")
def _():
    slept: list[float] = []
    with probe() as p:
        model = p.model(
            script.rate_limited(provider=PROVIDER, retry_after=3),
            script.rate_limited(provider=PROVIDER, retry_after=5),
            script.reply("ok"),
        )
        llm = model.langchain()
        for _attempt in range(3):
            try:
                answer = llm.invoke("x")
                break
            except sdk.RateLimitError as e:
                slept.append(float(e.response.headers["retry-after"]))
    assert answer.content == "ok" and slept == [3.0, 5.0], slept
    assert p.gate().passed


@check("LangChain agent with ModelRetryMiddleware recovers")
def _():
    try:
        from langchain.agents import create_agent
        from langchain.agents.middleware import ModelRetryMiddleware
    except ImportError:
        return "SKIP: langchain has no ModelRetryMiddleware"
    with probe() as p:
        model = p.model(
            script.rate_limited(provider=PROVIDER, retry_after=1),
            script.reply("Recovered."),
        )
        agent = create_agent(
            model.langchain(),
            tools=[],
            middleware=[
                ModelRetryMiddleware(
                    max_retries=1,
                    retry_on=(sdk.RateLimitError,),
                    initial_delay=0,
                    jitter=False,
                )
            ],
        )
        out = agent.invoke({"messages": [{"role": "user", "content": "go"}]})
    assert out["messages"][-1].content == "Recovered."
    assert [c.outcome for c in model.calls] == ["injected", "served"]
    assert p.gate().passed


@check(f"a {OTHER} step without the {OTHER} SDK fails clearly")
def _():
    try:
        importlib.import_module(OTHER)
        return f"SKIP: {OTHER} is installed here"
    except ImportError:
        pass
    with probe(enforce=False) as p:
        model = p.model(script.rate_limited(provider=OTHER), allow_unused=True)
        try:
            model.langchain().invoke("x")
        except ProbeError as e:
            msg = str(e)
        else:
            raise AssertionError("no error")
    assert f"agentprobe-toolkit[{OTHER}]" in msg, msg
    gate = p.gate()
    assert not gate.passed, "the gate passed although the fault was never injected"
    return f"msg={msg[:90]!r}; gate passed={gate.passed}"


print(f"agentprobe {agentprobe.__file__}")
print(f"{PROVIDER} {sdk.__version__}")
for name, ok, detail in results:
    flag = "SKIP" if detail.startswith("SKIP") else ("PASS" if ok else "FAIL")
    print(f"{flag}  {name}" + (f"  [{detail}]" if detail else ""))
# A skip fails too: every check must run in the environments the release workflow builds.
sys.exit(0 if all(ok and not detail.startswith("SKIP") for _, ok, detail in results) else 1)
