---
description: Run LLM agent fault tests in GitHub Actions or any CI. AgentProbe tests are ordinary pytest tests and need no model or API key with scripted agents.
---

# Run fault tests in CI

Fault tests are ordinary pytest tests, so any CI runs them. With plain-Python or scripted agents they need no model and no API key.

Adding the failure sweep to a project you maintain? [Add AgentProbe to an existing project](adopt.md) covers what it installs, what it touches and a ready-to-copy job.

## GitHub Actions

Copy this to `.github/workflows/agent-fault-tests.yml`:

```yaml
name: Agent fault tests

on:
  push:
  pull_request:

jobs:
  fault-tests:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.12"
      - run: pip install "agentprobe-toolkit>=1.9.1" pytest
      # Point this at the folder with your fault tests. Tests marked `integration`
      # (real models) are left for the nightly run below.
      - run: pytest tests/ -m "not integration" --junitxml=agentprobe-results.xml
      - uses: actions/upload-artifact@v4
        if: always()
        with:
          name: agentprobe-results
          path: agentprobe-results.xml
```

The same file is in the repository as [`examples/your_agent/ci.yml`](https://github.com/chhayankjain/agentprobe-toolkit/blob/main/examples/your_agent/ci.yml).

## Real models in CI

Tests that call a real model are slower, cost money and can vary between runs. A common split:

- **Every push:** scripted or plain-Python agents, deterministic faults. Fast and free. The workflow above runs `-m "not integration"`; a marker on its own excludes nothing.
- **Nightly or on demand:** the tests that call a real model, marked `@pytest.mark.integration` and run with `-m integration`.

Register the marker so a typo in its name is an error, not a silently selected test:

```toml
# pyproject.toml
[tool.pytest.ini_options]
markers = ["integration: calls a real model"]
addopts = "--strict-markers"
```

A second workflow runs the integration tests on a schedule or by hand. Add your model provider's key as a repository secret:

```yaml
name: Agent fault tests (real model)

on:
  schedule:
    - cron: "0 3 * * *"  # nightly
  workflow_dispatch:

jobs:
  integration:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.12"
      - run: pip install "agentprobe-toolkit>=1.9.1" pytest
      - run: pytest tests/ -m integration --junitxml=agentprobe-integration.xml
        env:
          OPENAI_API_KEY: ${{ secrets.OPENAI_API_KEY }}  # or your provider's key
```

The [real-model example](https://github.com/chhayankjain/agentprobe-toolkit/blob/main/examples/real_model_agent/README.md) shows this split with a LangChain agent on a local Ollama model, and checks recovery on the call log rather than on wording.

## Keeping evidence

`result.to_dict()` returns versioned, JSON-safe output: the call log, scenario evidence, assertion results and the gate verdict. Write it to a file and upload it as an artifact to keep evidence of what each test exercised.

Tests that use the `probe` fixture (since 1.7) can write all of this in one file: `pytest --agentprobe-report=agentprobe.json`. Each entry has the test's id (redacted like the results, so a parametrized value such as a key is replaced by a marker, and the file and test name stay readable), its `outcome` (`passed`, `gate_failed`, `failed`, `error`, `skipped`, `xfailed` or `xpassed`), the gate verdict (`null` when the test failed before the gate ran) and the `to_dict()` report of each run. Each entry also has `phases`, pytest's outcome for setup, call and teardown, and the overall `outcome` follows them: a test whose setup failed after the probe was created, or whose teardown raised (even after the body was skipped), is `error`, unless the body or gate already failed; `xfailed` and `xpassed` are kept, and under an `xfail` marker pytest counts a teardown failure as xfailed too. A test whose `probe` fixture never ran (for example, a skip marker) isn't listed. With `pytest-xdist`, each worker writes its own file, suffixed with the worker id (`agentprobe.json.gw0`). The file is written atomically and is readable by its owner only (mode 0600 on Linux and macOS), so write it inside your workspace, not a shared directory, and widen access yourself if a later step needs it.

!!! warning "Review reports before uploading them"
    Since 1.7, reports redact recognized sensitive data by default. Filtering is pattern-based, so review artifacts before sharing them; raw evidence and external logs remain unredacted. See [Reports](../instrumentation.md#reports) for coverage and limitations.

    Versions **1.6.x do not redact reports**: tool arguments, return values and answers appear verbatim. On 1.6.x, keep secrets and customer data out of fault-test inputs, or don't upload the JSON.
