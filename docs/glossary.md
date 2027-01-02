# Sweep report glossary

Every scenario in an AgentProbe sweep report has a status, and `report.assert_ok()` decides whether the sweep passes based on those statuses and any coverage gaps you have waived.

## Summary table

| Term | Status in `report.table()` / JSON | Effect on `report.assert_ok()` |
| --- | --- | --- |
| [Pass](#pass) | `PASS` / `"pass"` | Passes |
| [Fail](#fail) | `FAIL` / `"fail"` | Fails (cannot be waived) |
| [Warning](#warning) | `WARN` / `"warn"` | Passes (review recommended) |
| [Not tested](#not-tested) | `UNTESTED` / `"untested"` | Fails unless waived |
| [Not applicable](#not-applicable) | `N/A` / `"n/a"` | Passes |
| [Waived](#waived) | Still `"untested"` in the report | Passes for matching gaps only |

## Pass

The scenario ran as intended and the agent handled it cleanly — for example, catching a tool exception and asking the model again, or stopping a looping model within budget.

**Example:**

```text
PASS      lookup_order times out: model called again after TimeoutError [model calls 2, tool calls 1]
```

**Effect on `assert_ok()`:** Passes.

## Fail

The agent mishandled the scenario — for example, letting a tool failure crash the request, returning no reply, or crashing before the tool was even called. (When loading a saved report from a newer 1.x schema, any unrecognized status is also read as `"fail"`.)

**Example:**

```text
FAIL      lookup_order raises an error: the request ended with ToolCallAPIError: Tool API returned HTTP 503 [model calls 1, tool calls 1]
```

**Effect on `assert_ok()`:** Always fails. A failure cannot be silenced with `waive=`.

## Warning

The scenario completed without a hard failure, but the behavior warrants human review. Common cases are exceeding `max_model_calls` in the stuck-model scenario (unless `over_budget="fail"` is set), answering a tool failure directly without asking the model again (*recovery unverified*), or replying without waiting for a slow tool's result.

**Example:**

```text
WARN      lookup_order raises an error: the app replied itself without asking the model again [model calls 1, tool calls 1]
```

**Effect on `assert_ok()`:** Passes. Set `over_budget="fail"` if you want an over-budget stuck-model scenario to become a `fail` instead of a `warning`.

## Not tested

A scenario that applies to your agent could not be exercised, leaving a coverage gap (`report.gaps`). This happens when a tool has no stub, when a tool's normal call already failed (so its fault scenarios could not run), when the agent ignored a tool call or ended the turn on a finishing tool like `Done`, when the agent hit a refused API endpoint, or when a scenario explicitly requested via `include=` did not apply.

**Example:**

```text
UNTESTED  Done normal call: tool ended the turn instead of running [model calls 1, tool calls 0]
```

**Effect on `assert_ok()`:** Fails unless covered by `waive=`. Any `untested` scenario also makes `report.complete` `False`.

## Not applicable

In a full sweep, a scenario that does not apply to your agent's shape — for example, invalid-argument scenarios when none of your tools accept arguments. In a targeted sweep (`include=`), a requested scenario that does not apply is reported as [not tested](#not-tested) instead.

**Example:**

```text
N/A       invalid arguments: no tool takes arguments [model calls 0, tool calls 0]
```

**Effect on `assert_ok()`:** Passes.

## Waived

A [not tested](#not-tested) coverage gap you have explicitly accepted as expected by passing a tool name, scenario name, scenario kind, or `"refused:<endpoint>"` key to `waive=`. Waiving is an assertion filter (`report.unwaived_gaps(waive=...)`), not a scenario status — the scenario remains `"untested"` in the report, and `waive=` never hides a [fail](#fail).

**Example:**

```py
report.assert_ok(waive=["Done"])  # Done ends the turn by design
report.assert_ok(waive=["refused:POST /responses"])
```

**Effect on `assert_ok()`:** Matching `not tested` gaps do not fail `assert_ok()`. Any unwaived gap, any `fail`, or finding no tools (unless `allow_no_tools=True`) still fails `assert_ok()`.
