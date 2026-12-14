# Offline retry policy examples

The inventory demo compares timeout-only and rate-limit-aware policies
with a scripted model. The worker-status test adds a single elapsed
deadline on top of an attempt cap and uses no model or service.

The clock advances outside the probed call, because injected failures
return before the underlying tool runs. Each simulated call and any
permitted backoff consume the same 1,000 ms budget. If a retry would
start at or after the deadline, it is not attempted. A result of
`unknown` means that the worker's state was not observed.

Run the worker-status examples from the repository root:

```sh
python -m pytest examples/retry_policies/test_worker_status_deadline.py -v
```

The existing CI example step discovers this test automatically. The
scenario uses no live services, API keys, models, or real sleeps.
