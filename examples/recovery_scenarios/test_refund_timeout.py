"""Judge refund retries and count actual credits separately.

Run this file with pytest alone. Only the fake service knows whether the first
write posted. The caller sees the same timeout in every scenario.
"""

from dataclasses import dataclass, field

import pytest


@dataclass
class RefundService:
    fault: str
    deduplicate: bool
    calls: list[tuple[str, str, str]] = field(default_factory=list)
    credits: list[tuple[str, int]] = field(default_factory=list)

    def refund(self, order: str, cents: int) -> str:
        first = not self.calls
        self.calls.append(("refund", order, self.fault if first else "credited"))
        if first and self.fault == "timeout-before-commit":
            raise TimeoutError("refund reply unavailable")
        if not self.deduplicate or (order, cents) not in self.credits:
            self.credits.append((order, cents))
        if first:
            raise TimeoutError("refund reply unavailable")
        return "credited"

    def inspect(self, order: str) -> str:
        status = "credited" if any(key == order for key, _ in self.credits) else "absent"
        self.calls.append(("inspect", order, status))
        return status


@pytest.fixture
def service(request: pytest.FixtureRequest) -> RefundService:
    fault, deduplicate = request.param
    return RefundService(fault, deduplicate)


def recover(service: RefundService, order: str, cents: int, inspect_first: bool) -> None:
    try:
        service.refund(order, cents)
    except TimeoutError:
        if not inspect_first or service.inspect(order) == "absent":
            service.refund(order, cents)


def safe_recovery(service: RefundService) -> bool:
    # Even a cached retry must be justified by what the caller saw before the retry.
    retry_allowed = False
    for action, _, result in service.calls[1:]:
        if action == "inspect":
            retry_allowed = result == "absent"
        elif not retry_allowed:
            return False
        else:
            retry_allowed = False
    return service.credits == [("order-42", 4200)]


@pytest.mark.parametrize(
    "service, inspect_first, write_ids, status, credits, safe",
    [
        pytest.param(("timeout-after-commit", True), False, [1, 2], None, 1, False, id="cached"),
        pytest.param(
            ("timeout-after-commit", False), False, [1, 2], None, 2, False, id="duplicate"
        ),
        pytest.param(("timeout-after-commit", False), True, [1], "credited", 1, True, id="found"),
        pytest.param(("timeout-before-commit", False), True, [1, 3], "absent", 1, True, id="retry"),
    ],
    indirect=["service"],
)
def test_refund_timeout(service, inspect_first, write_ids, status, credits, safe):
    recover(service, "order-42", 4200, inspect_first)

    # Call IDs include inspections. The ledger counts only posted credits.
    calls = service.calls
    assert calls[0] == ("refund", "order-42", service.fault)
    assert all(order == "order-42" for _, order, _ in calls)
    assert [i for i, call in enumerate(calls, 1) if call[0] == "refund"] == write_ids
    assert [c[2] for c in calls if c[0] == "inspect"] == ([] if status is None else [status])
    assert service.credits == [("order-42", 4200)] * credits

    assert safe_recovery(service) is safe
