"""Injection instrumentation must preserve a tool's own arguments and failures."""

import pytest

from agentprobe.faults import ToolCallError
from agentprobe.injector.latency_failure import (
    LatencyFailureInjector,
    LatencyFailureType,
    LatencyRecord,
)
from agentprobe.injector.tool_failure import ToolFailureInjector


@pytest.mark.parametrize("factory", [ToolFailureInjector, LatencyFailureInjector])
async def test_wrappers_forward_dispatcher_names(factory):
    injector = factory()

    def tool(**kwargs):
        return kwargs

    async def async_tool(**kwargs):
        return kwargs

    values = dict(name="Ada", fn="lookup", self="client")
    assert injector.wrap(tool)(**values) == values
    assert await injector.wrap_async(async_tool)(**values) == values
    if isinstance(injector, ToolFailureInjector):
        assert injector.call(tool, name="Ada") == {"name": "Ada"}
        assert await injector.call_async(async_tool, name="Ada") == {"name": "Ada"}


@pytest.mark.parametrize("use_async", [False, True])
async def test_real_tool_error_keeps_identity_and_origin(use_async):
    injector = ToolFailureInjector()
    error = ToolCallError("real tool")

    def tool():
        raise error

    async def async_tool():
        raise error

    with pytest.raises(ToolCallError) as caught:
        if use_async:
            await injector.call_async(async_tool)
        else:
            injector.call(tool)
    assert caught.value is error
    assert injector.counts() == (1, 0)
    assert injector.injection_log[0].exception is error


@pytest.mark.parametrize("size", [2, 10, 100])
def test_latency_percentiles_match_benchmark_nearest_rank(size):
    import math

    injector = LatencyFailureInjector()
    injector._log = [LatencyRecord(x, x, 0, x, LatencyFailureType.NONE) for x in range(1, size + 1)]
    summary = injector.summary()
    for pct in (50, 90, 99):
        assert summary[f"p{pct}_latency_ms"] == math.ceil(size * pct / 100)
