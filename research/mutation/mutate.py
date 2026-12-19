"""Research prototype (#207): which agent failures does an existing test suite miss?

Run from the root of the project under test, with a Python that has its dependencies:

    python /path/to/research/mutation/mutate.py --tools-isolated --python .venv/bin/python \\
        [--plan] [--sample N --seed S] [--out report.json] -- tests/test_agent.py

One operator so far, `drop-tool-result`: one tool result is removed from what one chat-model
request is sent. Only LangChain chat models are mutated (BaseChatModel), including the suite's
own fakes; the suite itself is not changed.

Verdicts per site:
  detected      fired, the test failed, failed the same way again, and passed without it
  survived      fired and the test still passed
  unexercised   the site was never reached
  inconclusive  the site's fingerprint changed, the failure didn't reproduce the same way,
                or the control run without the mutation didn't pass
  invalid       pytest itself didn't complete normally (crash, internal or usage error, timeout)

Every pytest run is checked twice: the test's recorded outcome and pytest's exit code must
agree. Output and the report name tests by label; a parametrized test's parameter values are
replaced with its position ("test_x[param 2]"), because they can hold test data.

Not part of the agentprobe package; it may change or disappear at any time.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any

PLUGIN_DIR = Path(__file__).resolve().parent
OP = "drop-tool-result"
EXIT_MEANING = {
    0: "all tests passed",
    1: "some tests failed",
    2: "interrupted",
    3: "internal error",
    4: "usage error",
    5: "no tests collected",
}


def exit_text(code: int | None) -> str:
    if code is None:
        return "timed out"
    return f"pytest exit code {code} ({EXIT_MEANING.get(code, 'unknown')})"


def run_pytest(
    python: str,
    args: list[str],
    mutate: dict[str, Any] | None,
    timeout: float,
    only: str | None = None,
) -> tuple[list[dict[str, Any]], int | None, float]:
    """Run pytest once with the plugin; returns (events, exit code or None on timeout, seconds)."""
    with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False) as fh:
        record = fh.name
    env = dict(
        os.environ,
        APM_RECORD=record,
        PYTHONPATH=os.pathsep.join(filter(None, [str(PLUGIN_DIR), os.environ.get("PYTHONPATH")])),
    )
    env.pop("APM_MUTATE", None)
    env.pop("APM_ONLY", None)
    if mutate:
        env["APM_MUTATE"] = json.dumps(mutate)
    if only is not None:
        # Selected by the plugin rather than on the command line, so the node ID never has to
        # be re-parsed by pytest (parameter IDs can contain "::" or brackets).
        env["APM_ONLY"] = only
    cmd = [
        python,
        "-m",
        "pytest",
        "-p",
        "agentprobe_mutation_plugin",
        "-p",
        "no:cacheprovider",
        "-q",
        "--no-header",
        "-o",
        "addopts=",
        *args,
    ]
    start = time.monotonic()
    try:
        code: int | None = subprocess.run(
            cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=timeout
        ).returncode
    except subprocess.TimeoutExpired:
        code = None
    elapsed = time.monotonic() - start
    lines = Path(record).read_text(encoding="utf-8").splitlines()
    os.unlink(record)
    return [json.loads(line) for line in lines], code, elapsed


def results(events: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {e["test"]: e for e in events if e["kind"] == "result"}


def sites_of(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for e in events:
        if e["kind"] == "request" and e["test"]:
            for s in e["sites"]:
                out.append(
                    {
                        "test": e["test"],
                        "request": e["request"],
                        "message": s["message"],
                        "fingerprint": s["fingerprint"],
                    }
                )
    return out


def labels(events: list[dict[str, Any]]) -> dict[str, str]:
    return {e["test"]: e["label"] for e in events if e["kind"] == "collected"}


def key(site: dict[str, Any]) -> str:
    return json.dumps(
        [site["test"], site["request"], site["message"], site["fingerprint"]], sort_keys=True
    )


def mutation_run(
    python: str, args: list[str], site: dict[str, Any], mutate: bool, timeout: float
) -> dict[str, Any]:
    spec = {"op": OP, **{k: site[k] for k in ("test", "request", "message", "fingerprint")}}
    events, code, _ = run_pytest(python, args, spec if mutate else None, timeout, only=site["test"])
    res = results(events).get(site["test"])
    outcome = res["outcome"] if res else None
    # The outcome and the exit code must agree; anything else means pytest didn't finish
    # normally (an internal error after the test, a hook crashing, a timeout).
    expected_code = {"passed": 0, "failed": 1}.get(outcome or "")
    return {
        "fired": any(e["kind"] == "fired" for e in events),
        "mismatch": any(e["kind"] == "mismatch" for e in events),
        "outcome": outcome,
        "failure": (res.get("failure"), res.get("failed_in")) if res else None,
        "code": code,
        "ok": res is not None and code == expected_code,
        "tools": Counter(e["name"] for e in events if e["kind"] == "tool"),
    }


def describe_failure(failure: tuple[str | None, str | None] | None) -> str:
    kind, when = failure or (None, None)
    where = "" if when in (None, "call") else f" during {when}"
    if kind == "assertion":
        return "an assertion failed" + where
    return f"the test broke with {kind or 'an error'}{where}, not an assertion"


def verdict(
    python: str, args: list[str], site: dict[str, Any], timeout: float, tools: Counter
) -> tuple[str, str]:
    first = mutation_run(python, args, site, True, timeout)
    tools.update(first["tools"])
    if not first["ok"]:
        return "invalid", f"the mutation run didn't complete normally: {exit_text(first['code'])}"
    if first["mismatch"]:
        return "inconclusive", "the site's fingerprint changed; nothing was mutated"
    if not first["fired"]:
        return "unexercised", "the site was never reached"
    if first["outcome"] == "passed":
        return "survived", "the mutation fired and the test still passed"
    if first["outcome"] != "failed":
        return "inconclusive", f"test outcome {first['outcome']}"
    again = mutation_run(python, args, site, True, timeout)
    tools.update(again["tools"])
    if not again["ok"]:
        why = f"the confirmation run didn't complete normally: {exit_text(again['code'])}"
        return "invalid", why
    if not (again["fired"] and again["outcome"] == "failed"):
        return "inconclusive", "the failure didn't reproduce with the mutation"
    if again["failure"] != first["failure"]:
        return "inconclusive", (
            f"the failure changed between runs: first {describe_failure(first['failure'])}, "
            f"then {describe_failure(again['failure'])}"
        )
    control = mutation_run(python, args, site, False, timeout)
    tools.update(control["tools"])
    if not control["ok"]:
        return "invalid", f"the control run didn't complete normally: {exit_text(control['code'])}"
    if control["outcome"] != "passed":
        return "inconclusive", "the control run without the mutation didn't pass"
    return "detected", (
        f"failed twice with the mutation, passed without it; {describe_failure(first['failure'])}"
    )


def positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1, not {value}")
    return value


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument(
        "--tools-isolated",
        action="store_true",
        help="declare that the suite's tools have no outside effects (not verified)",
    )
    ap.add_argument(
        "--plan", action="store_true", help="run the baselines and estimate; mutate nothing"
    )
    ap.add_argument("--sample", type=positive_int, help="mutate a random sample of N sites")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--timeout", type=float, default=300)
    ap.add_argument("--out", type=Path)
    ap.add_argument("pytest_args", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    args = [x for x in a.pytest_args if x != "--"]

    if not a.tools_isolated:
        print(
            "Refusing to run: each mutation reruns tests, and their tools run again each time.\n"
            "Pass --tools-isolated only if the suite's tools have no outside effects "
            "(stubs, a local test server, a temporary database). AgentProbe can't verify it.",
            file=sys.stderr,
        )
        return 2

    print("Running the suite twice unmutated (this runs the tests and their tools).")
    base1, code1, t1 = run_pytest(a.python, args, None, a.timeout * 10)
    base2, code2, t2 = run_pytest(a.python, args, None, a.timeout * 10)
    for n, (events, code) in enumerate(((base1, code1), (base2, code2)), 1):
        if not any(e["kind"] == "configured" for e in events):
            print(
                f"Baseline {n} failed before the plugin loaded ({exit_text(code)}). "
                "Check the --python environment and the pytest arguments.",
                file=sys.stderr,
            )
            return 1
        if code not in (0, 1):
            print(
                f"Baseline {n} didn't complete normally: {exit_text(code)}. "
                "Run the same pytest command by hand to see why.",
                file=sys.stderr,
            )
            return 1
    if any(e["kind"] == "no-langchain" for e in base1):
        print(
            "LangChain isn't importable in that environment; nothing can be mutated.",
            file=sys.stderr,
        )
        return 1
    r1, r2 = results(base1), results(base2)
    if not r1:
        print("The baseline ran no tests.", file=sys.stderr)
        return 1
    name = labels(base1)
    stable = [
        t for t in r1 if r1[t]["outcome"] == "passed" and r2.get(t, {}).get("outcome") == "passed"
    ]
    unstable = [
        t
        for t in dict.fromkeys([*r1, *r2])
        if t not in stable
        and (r1.get(t, {}).get("outcome"), r2.get(t, {}).get("outcome"))
        not in {("skipped", "skipped")}
    ]
    s1 = {key(s): s for s in sites_of(base1) if s["test"] in stable}
    s2 = {key(s) for s in sites_of(base2) if s["test"] in stable}
    sites = [s for k, s in s1.items() if k in s2]
    changed = len(s1) - len(sites)
    with_requests = {e["test"] for e in base1 if e["kind"] == "request" and e["test"]}
    sdk_calls: dict[str, set[str]] = {}
    for e in base1:
        if e["kind"] == "unsupported" and e["test"]:
            sdk_calls.setdefault(e["test"], set()).add(e["sdk"])
    unsupported = [t for t in stable if t not in with_requests and t in sdk_calls]
    no_model = [t for t in stable if t not in with_requests and t not in sdk_calls]

    durations = {t: r1[t]["duration"] for t in stable}
    if a.sample is not None and a.sample < len(sites):
        sites = random.Random(a.seed).sample(sites, a.sample)
    low = sum(durations[s["test"]] for s in sites)
    print(
        f"\nTests: {len(r1)} ran, {len(stable)} passed both baselines, "
        f"{len(unstable)} excluded (failed or flaky)"
    )
    if unsupported:
        print(
            f"  {len(unsupported)} call a model outside LangChain "
            f"({', '.join(sorted(set().union(*(sdk_calls[t] for t in unsupported))))}); "
            "seen, but this prototype can't mutate them"
        )
    if no_model:
        print(
            f"  {len(no_model)} made no model call that this prototype watches "
            "(LangChain chat models, the openai and anthropic SDKs)"
        )
    print(
        f"Sites ({OP}): {len(sites)}"
        + (f" (sample of {a.sample}, seed {a.seed})" if a.sample else "")
        + (f"; {changed} excluded because they differed between baselines" if changed else "")
    )
    print(
        f"Estimated test time: {low:.1f}s to {3 * low:.1f}s of test execution "
        f"(one run per site; a failing site adds a confirmation and a control run), "
        f"plus pytest start-up and collection per run. "
        f"Baselines took {t1:.1f}s and {t2:.1f}s."
    )

    report: dict[str, Any] = {
        "operator": OP,
        "tools_isolated": "declared by the user, not verified",
        "tests_are_named_by": "label; parameter values replaced with their position",
        "baseline": {
            "ran": len(r1),
            "stable": [name.get(t, "?") for t in stable],
            "excluded": [name.get(t, "?") for t in unstable],
            "model_calls_outside_langchain": {
                name.get(t, "?"): sorted(sdk_calls[t]) for t in unsupported
            },
            "no_watched_model_calls": [name.get(t, "?") for t in no_model],
            "sites_differing_between_baselines": changed,
        },
        "sample": {"n": a.sample, "seed": a.seed} if a.sample else None,
        "sites": [],
    }
    if not a.plan:
        tools: Counter = Counter()
        for i, site in enumerate(sites, 1):
            v, why = verdict(a.python, args, site, a.timeout, tools)
            label = name.get(site["test"], "?")
            report["sites"].append(
                {**{f: x for f, x in site.items() if f != "test"}, "test": label}
                | {"verdict": v, "why": why}
            )
            print(
                f"[{i}/{len(sites)}] {v:12} {label} request {site['request']} "
                f"(tool result from {site['fingerprint']['tool']}, batch position "
                f"{site['fingerprint']['batch_pos']})" + (f": {why}" if v != "survived" else "")
            )
        counts = Counter(s["verdict"] for s in report["sites"])
        report["summary"] = dict(counts)
        report["langchain_tools_run_during_mutation_runs"] = dict(tools)
        print(
            "\nSummary: "
            + ", ".join(
                f"{counts.get(k, 0)} {k}"
                for k in ("detected", "survived", "unexercised", "inconclusive", "invalid")
            )
        )
        print(
            "LangChain tools run during mutation runs: "
            + (", ".join(f"{n} x{c}" for n, c in tools.items()) or "none")
            + ". Only BaseTool calls are listed; other code the tests run isn't."
        )
        print(
            "This run relied on --tools-isolated, the user's declaration "
            "that tools have no outside effects."
        )
    if a.out:
        a.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Report: {a.out}")
    if a.plan:
        return 0
    return 1 if report["summary"].get("invalid") else 0


if __name__ == "__main__":
    raise SystemExit(main())
