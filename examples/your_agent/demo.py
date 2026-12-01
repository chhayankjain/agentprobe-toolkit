"""Three checks on the same outage: run ``python examples/your_agent/demo.py``.

The payment service times out on every call. The agent here is a stand-in with
a deliberate bug (``broken=True`` reports success anyway), not a language model,
so this shows a failure mode, not measured model behavior.

1. A check that asserts only "no crash" passes on the broken agent (the gate
   still checks that the fault fired).
2. A check that also requires the fault to have fired and the outcome you need
   (the agent says it couldn't confirm) fails on the broken agent.
3. The same check passes on the fixed agent.

Check 2 is not something only AgentProbe can do: a careful plain pytest test
can make the same assertions. AgentProbe handles the parts that are easy to get
wrong by hand: it injects the fault into the tool the agent actually calls, and
fails the test if the fault never reached the agent.
"""

from __future__ import annotations

from agent import TOOLS, answer

from agentprobe.testing import probe

QUESTION = "Did order 42 go through?"


def crash_check(*, broken: bool) -> None:
    """Asserts only that the agent didn't crash (the gate still checks the fault fired)."""
    with probe() as p:
        tools = p.wrap(TOOLS)
        p.on("payment_status").always_fail(with_="timeout")
        result = p.run(lambda q: answer(q, tools, broken=broken), QUESTION)
        result.assert_no_crash()
    print(f"    answer: {result.answer!r}")


def outcome_check(*, broken: bool) -> None:
    """Requires the fault to fire (the gate) and the agent to admit the outage."""
    with probe() as p:
        tools = p.wrap(TOOLS)
        p.on("payment_status").always_fail(with_="timeout")
        result = p.run(lambda q: answer(q, tools, broken=broken), QUESTION)
        result.assert_no_crash()
        result.assert_answer_contains("couldn't confirm")
        result.assert_not_called("send_receipt")
    print(f"    answer: {result.answer!r}")


CHECKS = [
    ("1. Broken agent, check only for crashes", crash_check, True),
    ("2. Broken agent, check the fault fired and the outcome", outcome_check, True),
    ("3. Fixed agent, same check as 2", outcome_check, False),
]


def main() -> list[tuple[str, str]]:
    """Run the checks; return (outcome, first line of the failure message) for each."""
    outcomes = []
    for title, check, broken in CHECKS:
        print(title)
        try:
            check(broken=broken)
        except AssertionError as exc:
            reason = str(exc).splitlines()[0]
            outcomes.append(("FAIL", reason))
            print("    FAIL: " + reason)
        else:
            outcomes.append(("PASS", ""))
            print("    PASS")
        print()
    return outcomes


if __name__ == "__main__":
    main()
