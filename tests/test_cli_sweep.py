"""``agentprobe sweep TARGET QUESTION`` (#284): the app runs in a child process, offline."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("langchain_core")

ROOT = Path(__file__).resolve().parents[1]
Q = "Where is order 42?"


def cli(*args: str, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    full = {**os.environ, "PYTHONPATH": str(ROOT), **(env or {})}
    return subprocess.run(
        [sys.executable, "-m", "agentprobe", "sweep", *args],
        capture_output=True,
        text=True,
        cwd=ROOT,
        env=full,
        timeout=300,
        check=False,
    )


def _blocked_hosts(output: str) -> set[str]:
    """Read the host entries from the guard's report, excluding ports and counts."""
    _, _, note = output.partition("the network guard blocked ")
    entries = note.partition("connection attempt(s): ")[2].partition(". Loopback stays open")[0]
    return {entry.split(" ", 1)[0].split(":", 1)[0] for entry in entries.split(", ")}


def test_a_clean_app_exits_0() -> None:
    out = cli("tests._cli_app:careful", Q)
    assert out.returncode == 0, out.stdout + out.stderr
    assert "12 scenarios (12 passed)" in out.stdout
    assert "Every scenario: add --table" in out.stdout
    assert "print(report.table())" not in out.stdout
    assert "REAL TOOL RAN" not in out.stderr


def test_failures_exit_1_and_are_explained() -> None:
    out = cli("tests._cli_app:naive", Q)
    assert out.returncode == 1
    assert "If a tool raises, the request ends" in out.stdout


def test_an_object_with_run_is_called_through_it() -> None:
    assert cli("tests._cli_app:agent", Q).returncode == 0


def test_setup_runs_before_the_app() -> None:
    assert cli("tests._cli_app:needs_setup", Q, "--setup", "tests._cli_app:setup").returncode == 0
    without = cli("tests._cli_app:needs_setup", Q)
    assert without.returncode == 2  # the app raised before any model call: nothing ran
    assert "setup didn't run" in without.stderr


def test_blocked_connections_are_reported_even_when_the_app_catches_them() -> None:
    out = cli("tests._cli_app:phones_home", Q)
    assert out.returncode == 0
    assert "the network guard blocked" in out.stdout
    assert _blocked_hosts(out.stdout) == {"telemetry.example.com"}


def test_provider_keys_are_replaced_with_dummies() -> None:
    out = cli("tests._cli_app:checks_key", Q, env={"OPENAI_API_KEY": "sk-real-looking-key"})
    assert out.returncode == 0, out.stdout


def test_include_table_and_json(tmp_path: Path) -> None:
    path = tmp_path / "report.json"
    out = cli("tests._cli_app:naive", Q, "--include", "stuck", "--table", "--json", str(path))
    assert out.returncode == 0, out.stdout  # the naive app stops a looping model
    assert "AgentProbe sweep, per scenario." in out.stdout
    data = json.loads(path.read_text())
    assert {r["kind"] for r in data["results"]} == {"baseline", "stuck"}


@pytest.mark.parametrize(
    ("target", "message"),
    [
        ("tests._cli_app", "must look like module:name"),
        ("tests._cli_app:missing", "has no attribute 'missing'"),
        ("tests._no_such_module:chat", "No module named"),
        ("tests._cli_app:REAL_RUNS", "isn't callable"),
    ],
)
def test_bad_targets_exit_2(target: str, message: str) -> None:
    out = cli(target, Q)
    assert out.returncode == 2
    assert message in out.stderr


def test_help_and_usage() -> None:
    out = subprocess.run(
        [sys.executable, "-m", "agentprobe", "sweep", "-h"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert out.returncode == 0 and "--tools-from" in out.stdout
    top = subprocess.run(
        [sys.executable, "-m", "agentprobe"], capture_output=True, text=True, check=False
    )
    assert "sweep TARGET QUESTION" in top.stdout


GUARD = """
import socket, sys, threading
from agentprobe import _netguard
_netguard.install()
srv = socket.socket(); srv.bind(("127.0.0.1", 0)); srv.listen(1)
socket.create_connection(srv.getsockname(), timeout=2).close()   # loopback: open
for target in (("example.com", 80), ("93.184.216.34", 80)):
    try:
        socket.create_connection(target, timeout=2)
    except OSError as e:
        print(type(e).__name__)
try:  # a raw connect to an address, with no lookup first
    socket.socket().connect(("93.184.216.35", 80))
except OSError as e:
    print(type(e).__name__)
print(sorted(_netguard.blocked()))
"""


def test_the_guard_blocks_everything_but_loopback() -> None:
    out = subprocess.run(
        [sys.executable, "-c", GUARD],
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": str(ROOT)},
        check=True,
        timeout=60,
    )
    lines = out.stdout.split("\n")
    assert lines[:3] == ["gaierror", "gaierror", "NetworkBlocked"], out.stdout
    assert lines[3] == "['93.184.216.34', '93.184.216.35:80', 'example.com']", out.stdout


# ---- the child's steps, in this process (the guard stays off here) ---------------------


def _payload(target: str, **kw: object) -> str:
    from agentprobe._cli import parser

    args = vars(parser().parse_args([target, Q]))
    return json.dumps({**args, "allow_network": True, **kw})


def test_child_in_process(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    from agentprobe._cli import child

    assert child(_payload("tests._cli_app:careful", json=str(tmp_path / "r.json"))) == 0
    assert "12 passed" in capsys.readouterr().out
    assert (tmp_path / "r.json").exists()
    assert child(_payload("tests._cli_app:naive", table=True)) == 1
    out = capsys.readouterr().out
    assert "AgentProbe sweep, per scenario." in out and "Every scenario" not in out
    assert child(_payload("tests._cli_app:nothing_here")) == 2
    assert child(_payload("tests._cli_app:careful", include=["stuk"])) == 2


def test_agent_resolution() -> None:
    from agentprobe._cli import _agent
    from tests import _cli_app

    assert _agent(_cli_app.careful, "x") is _cli_app.careful
    assert _agent(_cli_app.agent, "x") == _cli_app.agent.run

    class WithInvoke:
        def invoke(self, q: str) -> str:
            return q

    obj = WithInvoke()
    assert _agent(obj, "x") is obj  # the probe calls invoke() itself
    with pytest.raises(LookupError, match="isn't callable"):
        _agent(42, "x")


def test_next_steps() -> None:
    from types import SimpleNamespace

    from agentprobe._cli import _next_steps

    class Report:
        def __str__(self) -> str:
            return "Pass tools_from=['my_app.tools:TOOLS'] ... declare it: output_tools=['x']"

    tips = _next_steps(Report(), SimpleNamespace(tools_from=[], output_tools=[]))
    assert any("--tools-from" in t for t in tips) and any("--output-tools" in t for t in tips)
    assert _next_steps(Report(), SimpleNamespace(tools_from=["a:b"], output_tools=["x"])) == []


# ---- an app that ends the process itself can't pass ------------------------------------


@pytest.mark.parametrize("how", ["sys", "os"])
def test_an_app_that_exits_at_import_is_not_a_pass(how: str) -> None:
    out = cli("tests._cli_exits_at_import:chat", Q, env={"CLI_EXIT_HOW": how})
    assert out.returncode == 2, out.stdout + out.stderr
    assert "isn't a pass" in out.stderr or "exited the process" in out.stderr


def test_an_agent_that_exits_during_the_sweep_is_not_a_pass() -> None:
    out = cli("tests._cli_app:exits", Q)
    assert out.returncode != 0, out.stdout + out.stderr


UDP = """
import socket
from agentprobe import _netguard
_netguard.install()
s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
for send in (lambda: s.sendto(b"x", ("93.184.216.34", 8125)),
             lambda: s.sendto(b"x", 0, ("93.184.216.34", 8126)),
             lambda: s.sendmsg([b"x"], [], 0, ("93.184.216.34", 8127))):
    try:
        send()
        print("sent")
    except OSError as e:
        print(type(e).__name__)
local = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
local.bind(("127.0.0.1", 0))
print(s.sendto(b"x", local.getsockname()))
print(sorted(_netguard.blocked()))
"""


def test_the_guard_blocks_datagrams_but_loopback() -> None:
    out = subprocess.run(
        [sys.executable, "-c", UDP],
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": str(ROOT)},
        check=True,
        timeout=60,
    )
    lines = out.stdout.split("\n")
    assert lines[:4] == ["NetworkBlocked", "NetworkBlocked", "NetworkBlocked", "1"], out.stdout
    assert lines[4] == ("['93.184.216.34:8125', '93.184.216.34:8126', '93.184.216.34:8127']"), (
        out.stdout
    )


# ---- a proxy on this machine can't carry the app's requests out --------------------------


def test_proxy_settings_are_cleared_so_a_local_proxy_sees_nothing() -> None:
    import http.server
    import threading

    seen: list[str] = []

    class Proxy(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # a forward proxy gets the full URL
            seen.append(self.path)
            self.send_response(200)
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"ok")

        def log_message(self, *args: object) -> None:
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Proxy)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        out = cli(
            "tests._cli_app:through_proxy",
            Q,
            env={"HTTP_PROXY": url, "https_proxy": url, "ALL_PROXY": url},
        )
    finally:
        server.shutdown()
    assert seen == [], f"the app's request reached the local proxy: {seen}"
    assert out.returncode == 0, out.stdout + out.stderr
    assert _blocked_hosts(out.stdout) == {"api.example.com"}
    assert "proxy settings (ALL_PROXY, HTTP_PROXY, https_proxy) were cleared" in out.stdout


def test_no_model_found_still_lists_the_blocked_connections() -> None:
    out = cli("tests._cli_app:no_model", Q)
    assert out.returncode == 2, out.stdout + out.stderr
    assert "never called a chat model" in out.stderr
    assert _blocked_hosts(out.stderr) == {"telemetry.example.com"}


def test_extra_tool_args_flag_and_hint() -> None:
    target, registry = "tests._extra_args_app:chat", "tests._extra_args_app:TOOLS"
    without = cli(target, Q, "--tools-from", registry)
    assert without.returncode == 1
    assert "add --extra-tool-args thought." in without.stdout
    with_flag = cli(target, Q, "--tools-from", registry, "--extra-tool-args", "thought")
    assert with_flag.returncode == 0, with_flag.stdout
    assert "--extra-tool-args thought" in with_flag.stdout  # kept in the init line


def test_an_odd_field_name_never_stops_the_report(tmp_path) -> None:
    # The tip is advice: a field name with a bracket or a leading dash is named correctly,
    # and the JSON report is written whatever the tip parser makes of it.
    out_path = tmp_path / "report.json"
    out = cli(
        "tests._extra_args_app:chat_bracket",
        Q,
        "--tools-from",
        "tests._extra_args_app:TOOLS",
        "--json",
        str(out_path),
    )
    assert out.returncode == 1, out.stdout + out.stderr
    assert out_path.is_file()
    assert "add --extra-tool-args 'thought]'." in out.stdout
