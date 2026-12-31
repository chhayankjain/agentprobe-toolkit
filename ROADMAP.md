# Roadmap

**Goal:** developers keep AgentProbe Toolkit tests in their CI because they catch failures they care about.

**Who it's for first:** Python developers building tool-using agents who already use pytest. Their question is concrete: *will my agent still complete the task when this tool fails?*

Everything below serves that one question. Research use (the paper's experiments) stays fully supported, but it is a separate track and does not set priorities.

Live tracking: [milestones](https://github.com/chhayankjain/agentprobe-toolkit/milestones) and the pinned [roadmap issue #38](https://github.com/chhayankjain/agentprobe-toolkit/issues/38).

---

## Principles

1. **Test the agent you already have.** No replacement agent architecture, special backend, or observability server required.
2. **Prove the fault happened.** A fault test that never reached its tool is reported as *not exercised* and fails, never silently passes. An agent that bypasses a tool must not look resilient.
3. **Deterministic by default.** Regression tests get the same failure every run. Probability-based injection remains for experiments.
4. **Separate what we saw from what we infer.** Results keep observed events (tool calls, injected faults, exceptions, elapsed time), your assertions (pass, fail or unassessed) and inferred labels (retry, fallback) apart. A deadline being exceeded is reported separately from execution actually stopping.
5. **Leave no trace.** Instrumentation is restored after every test, including after exceptions and cancellation. If an agent is still running when its test ends, its late tool calls are recorded against that test only, and overlapping probes on the same tool are rejected rather than interleaved.
6. **Gate on requirements that demonstrably passed.** CI succeeds only when every required scenario was exercised and every required assertion passed. Unassessed results, evaluation errors and missing evidence never satisfy a required gate. A weighted score can hide a correctness regression, so there isn't one yet.
7. **Honest support levels.** Every integration is labelled experimental, offline-tested, live-qualified or legacy, and a level is only raised with evidence.
8. **Stable and easy to contribute to.** Semantic versioning with a time-bound deprecation window ([API stability](docs/stability.md)), fast tests with no model, and small well-scoped issues.

## How we'll know it's working

| Signal | Target |
|---|---|
| Time from `pip install` to a passing fault test on your own agent | under 10 minutes, measured with design partners |
| Design partners who add a fault test to their own agent | 5 |
| **Retention:** design partners still running meaningful fault tests in CI four weeks later | at least 3 of 5 |
| Repositories outside the maintainers with AgentProbe Toolkit tests in CI | 25 within six months of v1.5 |

We also watch issues and PRs from people outside the maintainers as an **engagement indicator**, not a success requirement: a stable tool can keep users without generating many issues. CI retention is the measure that counts.

---

## Order of work

Scenario and evidence contract → minimal pytest workflow → design-partner usage → fix observed friction → richer reporting and silent-failure scenarios → one additional integration.

External usage decides what comes next. Releases go out when a meaningful set of changes is ready, not on a timer, and at most one planned minor release a month ([release cadence](RELEASE.md#cadence)). Patch releases fix confirmed bugs only; security fixes go out as soon as they're ready.

## Shipped

Details are in the [changelog](CHANGELOG.md).

| Release | What it added | Issues |
|---|---|---|
| 1.4.0 (2026-11-18) | Test your own agent: wrap its tools, deterministic fault scenarios, proof that every required fault fired, `ProbeResult`, a tutorial and CI recipe | #63, #65, #66, #67, #94, #95, #96 |
| 1.5.0 (2026-11-20) | No required dependencies; answer assertions for varied wording; tool-call assertions; injected timeouts catchable as `TimeoutError`; strict type checking; the docs site | #103, #114, #29 |
| 1.6.0 (2026-11-27) | Scripted models, to test what your agent does with bad model responses; fixes for ways a test could pass without testing anything | part of #71 |
| 1.6.1 (2026-11-29) | Security fix for the demo agents' calculator | |
| 1.7.0 (2026-11-30) | pytest plugin (`probe` fixture, marker, JSON report); reports redact secrets by default; each result holds only its own run's calls; bounded reports; API stability policy; governance and support docs; one base exception class; release provenance; CI on macOS with a coverage floor | #69, #102, #86, #87 |
| 1.7.1 (2026-12-01) | Security fix: report redaction could leave a credential visible after a scheme word (`secret: Basic …`) for sensitive keys other than `Authorization` | |
| 1.8.0 (2026-12-16) | Offline OpenAI and Anthropic rate-limit and timeout faults at the model call, checked against the real SDKs; experimental `sweep()` and `Probe.intercept()` to find failures without writing scenarios; wrapped LangChain tools intercept direct `func`/`coroutine` calls; two tools under one name are rejected; GenAI tool attributes on spans; fixes for ways a test could pass without testing anything | #106, #171, #182, #153, #177, #160, #174 |
| 1.9.0 (2026-12-17) | Keep sweep findings as regression tests: targeted sweeps (`include=`), model-call budgets that fail (`over_budget="fail"`) and the agent's answer for your own checks (`report.result()`); no sweep pass for a scenario that never ran (cached or routed replies, unverified recovery, batch evidence tied to the requested calls); `intercept()` checks every framework hook before patching; a nightly compatibility run against the newest LangChain, LangGraph and provider SDK releases and the oldest supported framework versions; the `[langchain]` extra declares floors that install; an adoption guide for maintainers | #192, #193, #194, #195, #196 |
| 1.9.1 (2026-12-18) | Sweep output redacted like reports; a scenario that ends with an empty reply fails; scripted replies stream as tokens, so streaming routes are tested; the two-call scenario identifies calls by tool-call ID, and reports an execution it can't attribute as not tested; Python 3.15 | #201, #202 |
| 1.9.2 (2026-12-20) | Bug fixes: failure output, reports, spans and redaction don't repeat values they shouldn't; sweep keeps `tools_from` stubbed until a timed-out run ends; private report files; release builds with locked tooling and a contents check; dependency minimums raised | #233–#237, #239, #240 |
| 1.9.3 (2026-12-20) | Sweep follow-up notes and no-model errors show binary answers by type and size | #243 |
| 1.10.0 (2026-12-22) | Sweep tools that return their own error messages (`tools_catch_errors=`) and an opt-in slow-tool scenario (`slow_tool=`); failure reports that say what happened (`narrative()`); a delivery check for each tool result; scripted tool-call arguments computed during the run; fewer false sweep results; a dev container and `nox` sessions | #213, #232, #72, #206, #205, #82, #83 |
| 1.10.1 (2026-12-23) | Bug fixes: inside a sweep or `p.intercept()`, model-reply requests to APIs it doesn't intercept are refused, never sent, and one refused endpoint can be waived on its own; tool calls are scripted only where the binding is tied to a stub; fewer false sweep results, and new `echoed_question` and `raw_error` causes | |
| 1.11.0 (2026-12-24) | Keep sweeps in CI: a GitHub Action that fails a PR only on new failures, sweep reports as JSON with `compare`, results on the job page, the sweep without LangChain and through LiteLLM, `output_tools=` for forced output schemas | |
| 1.12.0 (2026-12-31) | `sweep()` is stable; sweep an app from the command line, offline (`agentprobe sweep`), and keep it in CI (`agentprobe init`); apps that call the Anthropic SDK or the OpenAI Responses API directly; streamed answers; three more scenarios (narration, a repeated first answer, a tool call cut off at the token limit) and a check that every tool call keeps its result; MCP tools that fail as a real server does; checks on one model request or tool call | #284, #287, #249, #285, #286, #288, #210 |

## Now: real agents, real friction

Now: AgentProbe Toolkit on real agents. Developers trying it on their own agents (#68), and fixing whatever gets in the way before adding features. The focus is finding failures developers didn't know to test: a developer who already suspects a failure can usually reproduce it with their own fakes, so the sweep (since 1.8, stable since 1.12; targeted regression tests since 1.9), the gate's proof that a scenario ran, and call budgets are where AgentProbe Toolkit adds the most. `sweep()` and its report are stable since 1.12; minor releases may still add scenarios.

## Planned: 1.10 to 1.12, find agent failures you didn't think to test

Plan: [design/1.10-1.12-find-failures.md](design/1.10-1.12-find-failures.md). AgentProbe Toolkit runs your agent against tool failures, rate limits, malformed arguments and runaway model loops offline in pytest. You can keep a finding as a regression test by selecting that scenario in a targeted sweep. The next three releases focus on clearer findings, comparisons on pull requests and verified test generation, in that order.

**1.10: trust and discovery** (released as 1.10.0; delivery checks planned in [design/1.10-delivery-checks-and-mutations.md](design/1.10-delivery-checks-and-mutations.md))

| | Issue |
|---|---|
| Check that each tool result reached the call that asked for it | #206 |
| Scripted tool-call arguments computed from earlier tool results | #205 |
| Tools that return their own error messages: realistic error responses and retries | #213 |
| A README that leads with what `sweep()` finds | #227 |
| Failure reports that say what happened, from the call log | #72 |
| An opt-in slow-tool scenario: a slow tool's result must still reach the model | #232 |
| A dev container and one-command checks (`nox`) for contributors | #82, #83 |

**1.11: CI adoption** (released as 1.11.0)

| | Issue |
|---|---|
| Every pull request shows how behaviour under failure changed from main | #224 |
| Results on the GitHub Actions job page | #228 |
| Which tools were tested against which failures | #104 |
| A packaged GitHub Action that fails a pull request only on new failures | #73 |

**Later: automated regression engineering** (planned for 1.12, which went to the command line and more scenarios instead)

| | Issue |
|---|---|
| Generated regression tests, verified to catch the failure | #221 |
| HTTP-level faults that run the tool's real error handling | #220 |
| Fail when a retry repeats a charge, refund or notification | #222 |
| Mutation runs on your existing tests, experimental, once validated, moved from 1.11 | #207, #225 |

**Research alongside:** independent open-source agents (#216), whose results are published with replay scripts, and turning a recorded failing run into an offline test (#223).

## Planned: silent failures and the MCP fault proxy

Plan, with diagrams and design constraints: [design/1.8-1.9-silent-failures-and-mcp-proxy.md](design/1.8-1.9-silent-failures-and-mcp-proxy.md).

1. **Silent failures**, planned for 1.8 and not in it: data faults on the real tool output (#75, #76), observable recovery checks (#77) and `assert_answer_empty()` (#154). 1.8 shipped provider faults and the sweep instead; these moved to the backlog below, to be ordered by what design partners and sweep users run into.
2. **A later release:** an MCP fault proxy and `agentprobe check` (#80, #74), started once there is a real request for it. 1.9 went to keeping sweep findings as regression tests instead.

## Next: chosen by design partners

Design-partner feedback (#68) decides the order (milestone *Backlog: chosen by design partners*). Candidates:

**Testing workflow**

| | Issue |
|---|---|
| More outcome assertions, such as "admits failure" | #70 |
| Live mode for real models, cost guards, pass-rate thresholds (scripted mode shipped in 1.6) | #71 |
| Record and replay model responses (needed by #223) | #105 |
| More CI recipes (the GitHub Action shipped in 1.11.0, #73) | #96 |

**More fault types** (after the data faults, #75 and #76)

| | Issue |
|---|---|
| Corrupted-but-valid tool output | #28 |
| Schedules beyond per-call probability: bursts, intermittent, persistent | #27 |

**Integrations:** exactly one more at a time, chosen by demand (label `candidate integration`).

| | Issue |
|---|---|
| Graph support for documented LangGraph shapes with explicit tool selection | #64 |
| Adapter contract and conformance test suite | #78 |
| Integration support levels, and live qualification before raising one | #97, #92 |
| Modern AutoGen adapter; pyautogen 0.1.14 moves to `agentprobe.legacy` (kept for paper reproduction) | #79 |
| OpenAI Agents SDK adapter | #33 |
| CrewAI adapter | #32 |

### Contributor experience (ongoing)

| | Issue |
|---|---|
| CONTRIBUTING rewritten around first contributions | #81 |
| Dev container and Codespaces, no Ollama needed (done) | #82 |
| One-command dev tasks (`nox`) matching CI (done) | #83 |
| Issue templates: new fault scenario, new adapter, first-test feedback | #84 |
| Discussions categories and welcome post | #88 |
| Integration tests for the full pipeline | #36 |

### Research track (not on the adoption critical path)

| | Issue |
|---|---|
| Orchestration fault experiments | #24 |
| Context degradation experiments | #25 |
| Multi-seed experiments | #34 |
| JSON Schema for experiment outputs | #35 |

---

## Start contributing

New here? These are small, self-contained, and need no model or API key:

- #90 — Glossary of metrics and statuses
- #84 — New issue templates
- #81 — CONTRIBUTING rewritten around first contributions

Browse all [good first issues](https://github.com/chhayankjain/agentprobe-toolkit/labels/good%20first%20issue). Comment on an issue to claim it. Have a real agent? #68 is the most valuable contribution of all: try it and tell us where it hurt.

## What we're deliberately not doing yet

- **An aggregate resilience score.** CI gates on explicit requirements first (#74). An optional score can follow once users have comparable profiles.
- **Markdown and HTML reports.** Terminal and versioned JSON first (#72).
- **More than one new integration at a time.** Design partners choose (#79, #80, #32, #33).
- **A public leaderboard.** Expensive, easy to game, and it conflates adapter quality with model quality. Versioned reference results come first.
- **A general plugin registry.** Designed after several real integrations show what the interface needs (#78 comes first).
- **Security and prompt-injection fuzzing.** A different problem with different users. AgentProbe Toolkit stays focused on reliability.
- **Dashboards** (#31). Reports in CI come first.

These can change when users ask for them. Open a [Discussion](https://github.com/chhayankjain/agentprobe-toolkit/discussions) with your use case.

## Maintainer service targets

These are targets, not guarantees, and we publish when we miss them.

- **First reply** on issues and PRs within two working days.
- **Releases** when a meaningful set of changes is ready, at most one planned minor release a month, each with a changelog entry for every user-visible change. Security fixes are released as soon as they're ready.
- **Deprecations:** a deprecated public API keeps working, with a warning, for at least one minor release **and** at least 60 days, whichever is longer.
- **Absence policy:** if maintainers are unavailable for more than a week, a note goes in the pinned roadmap issue (#38) with the expected return date, and review targets pause. Security reports follow `SECURITY.md` regardless.
- **Credit:** every merged contribution is credited in the release notes.
