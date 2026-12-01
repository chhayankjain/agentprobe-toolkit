"""Keep demo.py honest: the three checks must pass, fail and pass, and check 2
must fail for the right reason (the answer), not for any other assertion or the gate."""

from __future__ import annotations

import demo


def test_demo_outcomes(capsys):
    outcomes = demo.main()
    assert [outcome for outcome, _ in outcomes] == ["PASS", "FAIL", "PASS"]
    reason = outcomes[1][1]
    assert reason.startswith('answer contains "couldn\'t confirm": answer was'), reason
    assert "Order 42 is confirmed and paid" in reason
    out = capsys.readouterr().out
    assert "I couldn't confirm the payment for order 42" in out
