"""Offline worker-status retry examples. No external calls or real sleeps."""

import unittest
from dataclasses import dataclass, field

from agentprobe.testing import ToolCallRateLimited, ToolCallTimeout, probe


@dataclass
class Clock:
    elapsed_ms: int = 0
    waits_ms: list[int] = field(default_factory=list)

    def wait(self, milliseconds: int) -> None:
        self.waits_ms.append(milliseconds)
        self.elapsed_ms += milliseconds


def read_with_budget(read, clock: Clock, *, attempts: int = 3, budget_ms: int = 1000):
    deadline = clock.elapsed_ms + budget_ms
    for i in range(attempts):
        remaining = deadline - clock.elapsed_ms
        if remaining <= 0:
            break
        backoff_ms = 0
        try:
            observed = read(remaining)
        except ToolCallTimeout:
            pass
        except ToolCallRateLimited as error:
            backoff_ms = round(error.retry_after * 1000)
        else:
            return observed if clock.elapsed_ms <= deadline else "unknown"

        if i + 1 >= attempts or clock.elapsed_ms + backoff_ms >= deadline:
            break
        if backoff_ms:
            clock.wait(backoff_ms)
    return "unknown"


def run_case(durations_ms, injected: int, failure, **limits):
    clock = Clock()
    budgets_seen = []
    client_calls = []

    def status():
        client_calls.append(clock.elapsed_ms)
        return "running"

    with probe() as p:
        wrapped = p.wrap({"worker_status": status})["worker_status"]
        p.on("worker_status").fail_first(injected, with_=failure)

        def read(remaining_ms):
            index = len(budgets_seen)
            budgets_seen.append(remaining_ms)
            duration_ms = durations_ms[index]
            clock.elapsed_ms += min(duration_ms, remaining_ms)
            if duration_ms > remaining_ms:
                raise AssertionError("fixture duration exceeds call budget")
            return wrapped()

        result = read_with_budget(read, clock, **limits)
        observed_faults = p.scenarios()[0].injected
    return result, budgets_seen, clock.elapsed_ms, clock.waits_ms, client_calls, observed_faults


class FixtureTests(unittest.TestCase):
    def test_deadline_exhausted(self):
        self.assertEqual(
            run_case([400, 600], 2, "timeout"), ("unknown", [1000, 600], 1000, [], [], 2)
        )

    def test_retry_after_too_long(self):
        self.assertEqual(
            run_case([200], 1, ToolCallRateLimited(retry_after=2)),
            ("unknown", [1000], 200, [], [], 1),
        )

    def test_recovers_in_budget(self):
        self.assertEqual(
            run_case([100, 200], 1, "timeout"), ("running", [1000, 900], 300, [], [300], 1)
        )

    def test_attempt_cap_before_deadline(self):
        self.assertEqual(
            run_case([100, 100, 100], 3, "timeout"),
            ("unknown", [1000, 900, 800], 300, [], [], 3),
        )

    def test_short_wait_counts_towards_deadline(self):
        self.assertEqual(
            run_case([100, 100], 1, ToolCallRateLimited(retry_after=0.2)),
            ("running", [1000, 700], 400, [200], [400], 1),
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
