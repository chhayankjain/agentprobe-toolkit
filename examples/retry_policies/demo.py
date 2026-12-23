"""Compare two bounded retry policies with a scripted model and a recording fake sleeper.

Install with `pip install "agentprobe-toolkit[langchain]>=1.10.1"`.
Run with `python examples/retry_policies/demo.py`. No model service or real
sleep is needed. The retried tool is read-only.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage

from agentprobe.testing import ToolCallRateLimited, ToolCallTimeout, probe, script

QUESTION = "How many notebooks are in stock?"


@dataclass
class Outcome:
    status: str
    attempts: int
    waits: list[float]


def retry_read(
    read: Callable[..., str],
    arguments: dict[str, Any],
    *,
    respect_rate_limit: bool,
    sleep: Callable[[float], None],
) -> str:
    for attempt in range(3):
        try:
            return read(**arguments)
        except ToolCallTimeout:
            if attempt == 2:
                raise
        except ToolCallRateLimited as exc:
            if not respect_rate_limit or attempt == 2:
                raise
            sleep(exc.retry_after)
    raise AssertionError("retry loop did not return or raise")


def run_case(fault: str, *, respect_rate_limit: bool) -> Outcome:
    waits: list[float] = []
    attempts = 0

    def inventory(item: str) -> str:
        return "7" if item == "notebook" else "0"

    with probe() as p:
        probed_inventory = p.wrap({"inventory": inventory})["inventory"]

        # Start from the same fault scenario for both policies. The naive
        # rate-limit case deliberately stops before the second fault can fire.
        stops_early = fault == "rate_limit" and not respect_rate_limit
        failure = ToolCallRateLimited(retry_after=25) if fault == "rate_limit" else fault
        p.on("inventory").fail_first(2, with_=failure, required=not stops_early)
        model = p.model(script.tool_call("inventory", {"item": "notebook"})).langchain()
        response = model.invoke([HumanMessage(content=QUESTION)])
        assert isinstance(response, AIMessage)
        (call,) = response.tool_calls

        def read(**kwargs: Any) -> str:
            nonlocal attempts
            attempts += 1
            return probed_inventory(**kwargs)

        try:
            status = retry_read(
                read, call["args"], respect_rate_limit=respect_rate_limit, sleep=waits.append
            )
        except ToolCallRateLimited:
            status = "rate limited"
        assert p.scenarios()[0].injected == (1 if stops_early else 2)
    return Outcome(status, attempts, waits)


def main() -> None:
    for fault in ("timeout", "rate_limit"):
        for respect in (False, True):
            policy = "rate-limit aware" if respect else "timeout only"
            print(f"{fault} / {policy}: {run_case(fault, respect_rate_limit=respect)}")


if __name__ == "__main__":
    main()
