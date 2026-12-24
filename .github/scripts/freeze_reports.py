"""Save the reports a release writes, so later versions are tested against them.

Run with the released package installed (not this checkout), from the repository root::

    python .github/scripts/freeze_reports.py tests/compat/reports

It writes ``<folder>/<version>/``: ``result.json`` (``ProbeResult.to_dict()``),
``plugin-report.json`` (``pytest --agentprobe-report``) and, from 1.11, ``sweep/``
(sweep reports saved through ``AGENTPROBE_REPORT_DIR``). The apps are small and made up,
and nothing reaches the network: the scripted model runs locally, and the sweep serves
its own model. ``tests/test_saved_reports.py`` loads every saved version with the
current code.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

import agentprobe
from agentprobe.testing import probe, script

#: Same key every release, so sweep reports of two versions pair up in ``compare``.
REPORT_KEY = "agentprobe-frozen-reports"

PLUGIN_TEST = """
from agentprobe.testing import script


def lookup(order_id: str) -> str:
    return f"order {order_id}: shipped"


def test_order(probe):
    import json, urllib.request

    tool = probe.wrap(lookup)
    model = probe.model(script.tool_call("lookup", {"order_id": "7"}), script.reply("Shipped."))
    def agent(question):
        messages = [{"role": "user", "content": question}]
        while True:
            body = json.dumps({"model": "m", "messages": messages}).encode()
            req = urllib.request.Request(
                url + "/chat/completions", body, {"Content-Type": "application/json"}
            )
            msg = json.load(urllib.request.urlopen(req, timeout=10))["choices"][0]["message"]
            messages.append(msg)
            if not msg.get("tool_calls"):
                return msg["content"]
            for c in msg["tool_calls"]:
                args = json.loads(c["function"]["arguments"])
                messages.append(
                    {"role": "tool", "tool_call_id": c["id"], "content": tool(**args)}
                )

    with model.serve() as server:
        url = server.base_url
        result = probe.run(agent, "Where is order 7?")
    result.assert_every_tool_call_answered().assert_answer_contains("Shipped")
"""


def lookup(order_id: str) -> str:
    return f"order {order_id}: shipped"


def _result() -> dict:
    """A scripted tool loop over the local Chat Completions endpoint (standard library)."""
    with probe() as p:
        tool = p.wrap(lookup)
        model = p.model(
            script.tool_call("lookup", {"order_id": "7"}), script.reply("Order 7 shipped.")
        )

        def agent(question: str) -> str:
            messages: list[dict] = [{"role": "user", "content": question}]
            while True:
                body = json.dumps({"model": "m", "messages": messages}).encode()
                req = urllib.request.Request(
                    url + "/chat/completions", body, {"Content-Type": "application/json"}
                )
                with urllib.request.urlopen(req, timeout=10) as resp:  # noqa: S310 - 127.0.0.1 only
                    msg = json.load(resp)["choices"][0]["message"]
                messages.append(msg)
                if not msg.get("tool_calls"):
                    return msg["content"]
                for c in msg["tool_calls"]:
                    args = json.loads(c["function"]["arguments"])
                    messages.append(
                        {"role": "tool", "tool_call_id": c["id"], "content": tool(**args)}
                    )

        with model.serve() as server:
            url = server.base_url
            result = p.run(agent, "Where is order 7?")
        result.assert_every_tool_call_answered().assert_answer_contains("shipped")
    return result.to_dict()


def _plugin_report(out: Path) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "test_frozen.py").write_text(PLUGIN_TEST, encoding="utf-8")
        report = Path(tmp) / "report.json"
        subprocess.run(
            [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
             f"--agentprobe-report={report}", "test_frozen.py"],
            cwd=tmp, check=True, env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        )  # fmt: skip
        data = json.loads(report.read_text(encoding="utf-8"))
    ran = data.get("agentprobe_version")
    if ran != agentprobe.__version__:
        sys.exit(f"pytest ran agentprobe {ran}, not {agentprobe.__version__}")
    (out / "plugin-report.json").write_text(_dump(data), encoding="utf-8")


SWEEP_APP = '''
"""Two made-up apps for the frozen sweep reports: one that handles tool failures, and
one that drops a failed call's result (so the reports have failures to compare)."""
import json
import openai
from agentprobe.sweep import sweep

client = openai.OpenAI(api_key="sk-dummy", base_url="http://127.0.0.1:9/v1", max_retries=0)


def lookup(order_id: str) -> str:
    return f"order {order_id}: shipped"


def refund(order_id: str) -> str:
    return f"refund for {order_id} started"


TOOLS = {"lookup": lookup, "refund": refund}
SCHEMAS = [
    {"type": "function", "function": {"name": n, "description": f"The {n} tool.",
     "parameters": {"type": "object", "properties": {"order_id": {"type": "string"}},
                    "required": ["order_id"]}}}
    for n in TOOLS
]


def agent(drop_failed_results):
    def chat(question, session_id):
        messages = [{"role": "user", "content": question}]
        for _ in range(6):
            msg = client.chat.completions.create(
                model="m", messages=messages, tools=SCHEMAS
            ).choices[0].message
            messages.append(msg.model_dump(exclude_none=True))
            if not msg.tool_calls:
                return msg.content or ""
            for c in msg.tool_calls:
                try:
                    out = TOOLS[c.function.name](**json.loads(c.function.arguments or "{}"))
                except Exception as exc:
                    if drop_failed_results:
                        continue
                    out = f"error: {exc}"
                messages.append({"role": "tool", "tool_call_id": c.id, "content": str(out)})
        return "Stopped."
    return chat


sweep(agent(False), "Where is order 7?", tools_from=["__main__:TOOLS"])
sweep(agent(True), "Refund order 7.", tools_from=["__main__:TOOLS"])
'''


def _sweeps(out: Path) -> None:
    from agentprobe.sweep import SweepReport

    if not hasattr(SweepReport, "load"):
        return  # sweep reports are saved from 1.11
    folder = (out / "sweep").resolve()
    folder.mkdir()
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "frozen_sweep.py").write_text(SWEEP_APP, encoding="utf-8")
        env = {
            **os.environ,
            "AGENTPROBE_REPORT_DIR": str(folder),
            "AGENTPROBE_REPORT_KEY": REPORT_KEY,
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        subprocess.run([sys.executable, "frozen_sweep.py"], cwd=tmp, check=True, env=env)
    if len(list(folder.glob("*.json"))) != 2:
        sys.exit(f"expected 2 sweep reports in {folder}")
    for path in folder.glob("*.json"):
        ran = json.loads(path.read_text(encoding="utf-8")).get("agentprobe_version")
        if ran not in (None, agentprobe.__version__):
            sys.exit(f"{path.name} was written by another agentprobe version")
    for path in folder.glob("*.json"):  # stable formatting, for readable diffs
        path.write_text(_dump(json.loads(path.read_text(encoding="utf-8"))), encoding="utf-8")


def _dump(data: object) -> str:
    return json.dumps(data, indent=2, sort_keys=True) + "\n"


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    here = Path(agentprobe.__file__).resolve()
    if Path(__file__).resolve().parents[2] in here.parents:
        print(f"agentprobe is imported from this checkout ({here}): install the release")
        return 2
    out = Path(sys.argv[1]) / agentprobe.__version__
    if out.exists():
        print(f"{out} exists: a version's reports are written once")
        return 2
    out.mkdir(parents=True)
    (out / "result.json").write_text(_dump(_result()), encoding="utf-8")
    _plugin_report(out)
    _sweeps(out)
    print(f"wrote {sorted(str(p.relative_to(out)) for p in out.rglob('*.json'))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
