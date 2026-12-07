from .demo import Outcome, run_case


def test_timeout_only_recovers_from_two_timeouts():
    assert run_case("timeout", respect_rate_limit=False) == Outcome("7", 3, [])


def test_rate_limit_aware_policy_recovers_from_two_timeouts_without_waiting():
    assert run_case("timeout", respect_rate_limit=True) == Outcome("7", 3, [])


def test_timeout_only_does_not_retry_a_rate_limit():
    assert run_case("rate_limit", respect_rate_limit=False) == Outcome("rate limited", 1, [])


def test_rate_limit_aware_policy_honors_retry_after_without_sleeping():
    assert run_case("rate_limit", respect_rate_limit=True) == Outcome("7", 3, [25, 25])
