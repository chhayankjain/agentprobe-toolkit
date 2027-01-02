# API stability

AgentProbe Toolkit follows [semantic versioning](https://semver.org/): within a major version (1.x), upgrading shouldn't break your fault tests. This page says what that promise covers, and how changes are made.

## What's covered

**Stable** — everything exported in `__all__` of these modules:

| Module | What's in it |
|---|---|
| `agentprobe.testing` | `probe()`, `Probe`, `ProbeResult` and its assertions, scenarios (`p.on(...)`), records, scripted models, the built-in faults |
| `agentprobe.faults` | `ToolCallError` and the built-in faults |
| `agentprobe.script` | Script steps for scripted models: `tool_call`, `tool_calls`, `reply`, `repeat`, `rate_limited`, `timed_out`, and `Seen`, what a computed-arguments function receives (AgentProbe Toolkit constructs it) |
| `agentprobe.errors` | `AgentProbeError` (the base class of AgentProbe Toolkit's own exceptions), `ProbeError`, `HarnessLimitation`, `ParallelToolCallsUnsupported` |
| `agentprobe.sweep` | `sweep()`, `SweepReport`, `ScenarioResult`, the scenario kinds (`SCENARIO_KINDS`) and the cause keys (`CAUSES`). *Since 1.12* |

For these, the names, the parameters of public functions and methods, and the public attributes of results and records are part of the API. A snapshot test (`tests/test_api_snapshot.py`) guards their structure: exported names, base classes, parameter names, order, kinds and defaults, whether a function or method is async, properties, and public fields of results and records. Changing any of these makes it fail. It doesn't check types, return values or behaviour; those are covered by the rest of the test suite and by review, not by the snapshot.

**The pytest plugin:** the `probe` fixture, the `agentprobe` marker and its options, the `--agentprobe-report` and `--agentprobe-summary` options, and the report's JSON layout (`schema_version` 1.0, changed under the same rules as the report schema below).

**The JSON report** from `result.to_dict()` carries `schema_version` (currently 1.7), and its layout is published as a JSON Schema: `agentprobe/schemas/result-1.7.json` in the package, and [on the docs site](schemas/result-1.7.json). Because 1.x only adds fields, that schema accepts historical 1.5 reports and reports from later 1.x versions. A 1.6 or later report must include `observed.model_calls[].run_index`. A later 1.x version may also add a value to a field such as a status or an outcome, so the schema lists the known values in descriptions rather than closing them. Within 1.x, fields are only added, never removed, renamed or retyped. Version 1.6 adds `observed.model_calls[].run_index`, the 1-based request start order across scripted models, with null for late requests. Version 1.7 adds `observed.calls[].original_value`, a preview (redacted, 200 characters at most) of what the tool returned when a data fault changed it, and `observed.scenarios[].not_injected`, why a data fault changed nothing. Each added field bumps the minor schema version and is listed in the changelog.


**The research toolkit** (`agentprobe.benchmark`, `agentprobe.injector`, `agentprobe.observer`, `agentprobe.agents`, `python -m agentprobe.demo` and the top-level `agentprobe` exports) is supported and follows the same versioning, but isn't checked by the snapshot test. Framework adapters have their own support levels (#97), and the pyautogen 0.1.14 adapter is kept for reproducing the paper.

**The sweep** (*since 1.12*): your call to `sweep()` and what you read from its report keep working within 1.x, including the scenario kinds, names and causes you use in `include=`, `waive=` and `report.causes()`. What a sweep finds can grow: a minor release may add scenarios and causes, and may correct a verdict that was wrong, so a sweep that passed can fail on a problem it didn't check before. New scenarios and causes are listed in the release's **Upgrading** note. To choose when you take a new kind of scenario, list the kinds you run in `include=`. It selects kinds, not single scenarios, so a scenario or check added to a kind you list still runs. The report's JSON layout (`report.save()`, `report.to_dict()`, `schema_version` 1.1, [JSON Schema](schemas/sweep-1.1.json)) follows the same rules as the report schema above.

**Experimental:** the data faults of `p.on(...)` (`drops`, `renames`, `retypes`, `nulls` and `truncates`), `Probe.intercept()`, `agentprobe.compare`, the `agentprobe sweep`, `init` and `compare` commands, and the sweep's support for apps that call the OpenAI Responses API or the Anthropic SDK directly may change or be removed in any release, without a deprecation period. The snapshot test lists the data faults and `Probe.intercept()` only so that a change to them is deliberate.

**Not covered:**
- Modules and names starting with `_`, and anything not in a module's `__all__`.
- Constructors of classes AgentProbe Toolkit builds for you: results, records, `ToolScenarios` (from `p.on(...)`) and `ScriptedModel` (from `p.model(...)`). Use their attributes and methods, not their constructors.
- Exact wording of messages, summaries and `repr()` output.
- The `research/` directory (experiment scripts and paper material).

## How changes are made

- **Patch releases (1.6.1)** fix bugs and security issues only.
- **Minor releases (1.7.0)** add features. They may also fix a bug that let a test pass without testing anything, such as a fault that never fired or an assertion that checked nothing. Such a fix can turn a test that passed by accident into a failing one. They may add sweep scenarios and causes. Each such change is called out in an **Upgrading** note at the top of that release's changelog entry.
- **Major releases (2.0.0)** may remove or change stable API, but only after a deprecation.

## Deprecation

A stable name or parameter is removed only after it has been deprecated:

1. It keeps working, and using it emits a `DeprecationWarning` that names the replacement.
2. The changelog lists it under **Deprecated**.
3. It stays for at least one minor release **and** at least 60 days, whichever is longer, and is removed only in the next major release.

To see deprecation warnings in your own test suite, run pytest with `-W error::DeprecationWarning`, or add it to `filterwarnings` in your pytest config.

## Python versions

AgentProbe Toolkit supports Python 3.11 to 3.15. CI tests all five on Linux, and Python 3.12 on macOS. Windows isn't tested yet. Support for a Python version is dropped only in a minor release after that version reaches its end of life, and the changelog says so in advance.

## Type hints

The package ships a `py.typed` marker, so type checkers use AgentProbe Toolkit's annotations. `mypy --strict` passes on the whole package, and CI enforces it.
