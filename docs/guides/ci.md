---
description: Run LLM agent fault tests in GitHub Actions or any CI. AgentProbe Toolkit tests are ordinary pytest tests and need no model or API key with scripted agents.
---

# Run fault tests in CI

Fault tests are ordinary pytest tests, so any CI runs them. With plain-Python or scripted agents they need no model and no API key.

Adding the failure sweep to a project you maintain? [Add AgentProbe Toolkit to an existing project](adopt.md) covers what it installs, what it touches and a ready-to-copy job.

## GitHub Actions

Copy this to `.github/workflows/agent-fault-tests.yml`:

```yaml
name: Agent fault tests

on:
  push:
  pull_request:

permissions:
  contents: read

jobs:
  fault-tests:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1 # v7.0.1
        with:
          persist-credentials: false
      - uses: actions/setup-python@6d4fd22b20465ccc0f7354476588e8df7c9ca0e0 # v7.1.0
        with:
          python-version: "3.12"
      - run: pip install "agentprobe-toolkit==1.11.0" pytest
      # Point this at the folder with your fault tests. Tests marked `integration`
      # (real models) are left for the nightly run below.
      - run: pytest tests/ -m "not integration" --junitxml=agentprobe-results.xml
      - uses: actions/upload-artifact@cf430e030ddbb5b0abf93d22962f4752f3646cd9 # v7.0.2
        if: always()
        with:
          name: agentprobe-results
          path: agentprobe-results.xml
```

The job can only read the repository, its actions are pinned to commits, the checkout doesn't
keep the job's Git credentials, and the AgentProbe Toolkit version is exact. To pin every test
dependency by hash as well, list them in a file such as `requirements-test.in` and lock it with
`pip-compile --generate-hashes requirements-test.in` (from pip-tools) or `uv pip compile
--generate-hashes`, then install with `pip install --require-hashes -r requirements-test.txt`.
Your dependency bot can keep the actions' commits and the lock up to date.

The same file is in the repository as [`examples/your_agent/ci.yml`](https://github.com/chhayankjain/agentprobe-toolkit/blob/main/examples/your_agent/ci.yml).

### Results on the job page

In GitHub Actions, the pytest plugin lists every test that used the `probe` fixture on the job's
summary page: failed tests first, each with its gate verdict, and what happened in each failed test
(the same narrative as the failure message). Reviewers see which failure scenario broke without
opening the log. Nothing is written outside GitHub Actions or when no test used the fixture, and
`pytest --agentprobe-summary=off` turns it off. Test IDs and narratives are redacted like reports,
the text is HTML-escaped, and the summary stays under about 60,000 characters. With `pytest-xdist`,
each worker adds its own section. *Since 1.11.*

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

A second workflow runs the integration tests on a schedule or by hand. Keep the provider key out of
reach of other branches: in **Settings → Environments**, create an environment (here
`integration`), allow only your default branch to deploy to it, and add the key as an
*environment* secret there, not a repository secret. Any branch's workflow can read a repository
secret; an environment secret reaches only jobs that run on a branch the environment allows.

```yaml
name: Agent fault tests (real model)

on:
  schedule:
    - cron: "0 3 * * *"  # nightly
  workflow_dispatch:

permissions:
  contents: read

jobs:
  integration:
    # Manual runs too: only from the default branch, which the environment also enforces.
    if: github.ref == format('refs/heads/{0}', github.event.repository.default_branch)
    runs-on: ubuntu-latest
    environment: integration  # holds the key; allows the default branch only
    steps:
      - uses: actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1 # v7.0.1
        with:
          persist-credentials: false
      - uses: actions/setup-python@6d4fd22b20465ccc0f7354476588e8df7c9ca0e0 # v7.1.0
        with:
          python-version: "3.12"
      - run: pip install "agentprobe-toolkit==1.11.0" pytest
      # With a real key present, load only the plugins you name: add -p for any
      # other plugin your tests need (for example -p anyio).
      - run: >-
          pytest tests/ -m integration -p agentprobe.pytest_plugin
          --junitxml=agentprobe-integration.xml
        env:
          PYTEST_DISABLE_PLUGIN_AUTOLOAD: "1"
          OPENAI_API_KEY: ${{ secrets.OPENAI_API_KEY }}  # or your provider's key
```

Loading only the named plugins narrows what runs next to the key, but your own test code and
`conftest.py` files still run: keep this job to code from the default branch, as above.

The [real-model example](https://github.com/chhayankjain/agentprobe-toolkit/blob/main/examples/real_model_agent/README.md) shows this split with a LangChain agent on a local Ollama model, and checks recovery on the call log rather than on wording.

## Keeping evidence

`result.to_dict()` returns versioned, JSON-safe output: the call log, scenario evidence, assertion results and the gate verdict. Write it to a file and upload it as an artifact to keep evidence of what each test exercised.

Tests that use the `probe` fixture (since 1.7) can write all of this in one file: `pytest --agentprobe-report=agentprobe.json`. Each entry has the test's id (redacted like the results, so a parametrized value such as a key is replaced by a marker, and the file and test name stay readable), its `outcome` (`passed`, `gate_failed`, `failed`, `error`, `skipped`, `xfailed` or `xpassed`), the gate verdict (`null` when the test failed before the gate ran) and the `to_dict()` report of each run. Each entry also has `phases`, pytest's outcome for setup, call and teardown, and the overall `outcome` follows them: a test whose setup failed after the probe was created, or whose teardown raised (even after the body was skipped), is `error`, unless the body or gate already failed; `xfailed` and `xpassed` are kept, and under an `xfail` marker pytest counts a teardown failure as xfailed too. A test whose `probe` fixture never ran (for example, a skip marker) isn't listed. With `pytest-xdist`, each worker writes its own file, suffixed with the worker id (`agentprobe.json.gw0`). The file is written atomically and is readable by its owner only (mode 0600 on Linux and macOS), so write it inside your workspace, not a shared directory, and widen access yourself if a later step needs it.

!!! warning "Review reports before uploading them"
    Since 1.7, reports redact recognized sensitive data by default. Filtering is pattern-based, so review artifacts before sharing them; raw evidence and external logs remain unredacted. See [Reports](../instrumentation.md#reports) for coverage and limitations.

    Versions **1.6.x do not redact reports**: tool arguments, return values and answers appear verbatim. On 1.6.x, keep secrets and customer data out of fault-test inputs, or don't upload the JSON.
