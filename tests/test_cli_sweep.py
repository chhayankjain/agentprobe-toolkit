"""``agentprobe sweep TARGET QUESTION`` (#284): the app runs in a child process, offline."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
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
    assert "14 scenarios (13 passed, 1 not applicable)" in out.stdout
    assert "Every scenario: add --table" in out.stdout
    assert "print(report.table())" not in out.stdout
    assert "REAL TOOL RAN" not in out.stderr


@pytest.mark.skipif(not os.path.isdir("/dev/fd"), reason="needs /dev/fd")
@pytest.mark.parametrize("to_a_file", [False, True])
def test_json_on_stdout_is_only_the_json(tmp_path: Path, to_a_file: bool) -> None:
    """``--json /dev/stdout | jq`` and ``--json /dev/stdout > report.json``."""
    path = tmp_path / "report.json"
    argv = [sys.executable, "-m", "agentprobe", "sweep", "tests._cli_app:careful", Q]
    with path.open("w") as file:
        out = subprocess.run(
            [*argv, "--json", "/dev/fd/1"],
            stdout=file if to_a_file else subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            cwd=ROOT,
            env={**os.environ, "PYTHONPATH": str(ROOT)},
            timeout=300,
            check=False,
        )
    assert out.returncode == 0, out.stderr
    assert json.loads(path.read_text() if to_a_file else out.stdout)["results"]
    assert "AgentProbe sweep: " in out.stderr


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
    # A proxy or service on loopback can still pass requests on: don't claim nothing left.
    assert "a proxy or service on this machine can still pass requests on" in out.stdout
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
    assert "13 passed" in capsys.readouterr().out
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
    # Called through invoke(), as the help says: the sweep calls what it gets.
    assert _agent(obj, "x") == obj.invoke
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
    assert "libraries that read them didn't use that proxy" in out.stdout
    assert "proxy settings (ALL_PROXY, HTTP_PROXY, https_proxy) were cleared" in out.stdout


def test_a_proxy_named_in_the_apps_code_receives_nothing() -> None:
    import socketserver
    import threading

    from tests._cli_app import ask_a_proxy

    received: list[bytes] = []

    class Proxy(socketserver.BaseRequestHandler):
        def handle(self) -> None:
            data = self.request.recv(65536)
            if data:
                received.append(data)

    with socketserver.ThreadingTCPServer(("127.0.0.1", 0), Proxy) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        address = f"127.0.0.1:{server.server_address[1]}"
        try:
            ask_a_proxy(address)  # without the guard, the proxy gets both requests
            unguarded = [request.split(b"\r\n")[0] for request in received]
            received.clear()
            out = cli("tests._cli_app:through_its_own_proxy", Q, env={"CLI_APP_PROXY": address})
        finally:
            server.shutdown()
    assert [line.rsplit(b" ", 1)[0] for line in unguarded] == [
        b"GET http://api.example.com/v1/chat",
        b"CONNECT tls.example.com:443",
    ]
    assert received == [], f"the app's request reached the local proxy: {received}"
    assert out.returncode == 0, out.stdout + out.stderr
    assert _blocked_hosts(out.stdout) == {"api.example.com", "tls.example.com"}


PROXY_REQUESTS = """
import asyncio, socket
from agentprobe import _netguard
_netguard.install()

def attempt(call):
    \"\"\"What *call* does with a connected pair: the error it gets, and what the peer receives.\"\"\"
    srv = socket.create_server(("127.0.0.1", 0))
    client = socket.create_connection(srv.getsockname(), timeout=5)
    peer, _ = srv.accept()
    try:
        call(client)
        error = None
    except OSError as e:
        error = type(e).__name__
        assert client.recv(1) == b"", "a client that reads the reply anyway doesn't wait"
    client.close()
    received = b""
    while data := peer.recv(65536):
        received += data
    return error, received

GET = b"GET http://user:pw@a.example/v1?q=1 HTTP/1.1\\r\\nHost: a.example\\r\\n\\r\\n"
for call in (
    lambda s: s.send(GET),
    lambda s: s.sendall(bytearray(GET)),
    lambda s: s.sendall(memoryview(GET)),
    lambda s: s.sendmsg(iter([b"", GET[:3], GET[3:40], GET[40:]])),
    lambda s: s.sendall(b"CONNECT a.example:443 HTTP/1.1\\r\\n\\r\\n"),
    lambda s: s.sendall(b"CONNECT [2001:db8::1]:443 HTTP/1.0\\r\\n\\r\\n"),
    lambda s: s.sendall(b"POST HTTPS://a.example HTTP/1.1\\n\\n"),
    lambda s: s.sendall(b"VERSION-CONTROL http://a.example/ HTTP/1.1\\r\\n\\r\\n"),
    lambda s: s.sendall(b"x_1.y http://a.example/ HTTP/1.1\\r\\n\\r\\n"),  # any token is a method
    lambda s: s.sendall(b"GET http://127.0.0.1%2ea.example/ HTTP/1.1\\r\\n\\r\\n"),  # %2e is a dot
    # A proxy may split the line at any blank, and skip empty lines before it (RFC 9112).
    *(
        lambda s, line=line: s.sendall(line + b"\\r\\n\\r\\n")
        for line in (
            b"GET\\thttp://a.example/\\tHTTP/1.1",
            b"CONNECT\\ta.example:443 \\x0b\\x0cHTTP/1.1 ",
            b"\\r\\n\\nGET  http://a.example/  HTTP/1.1",
        )
    ),
    lambda s: s.sendall(b"GET http://a.example/" + b"x" * 100_000 + b" HTTP/1.1\\r\\n\\r\\n"),
    lambda s: s.sendall(b"GET http://user:" + b"s" * 5000 + b"@a.example/ HTTP/1.1\\r\\n\\r\\n"),
    lambda s: s.sendall(b"GET http://user:" + b"s" * 10_000 + b"@a.example/ HTTP/1.1\\r\\n\\r\\n"),
    # Not valid, since a password has these three encoded: it is cut off where the host would end.
    *(
        lambda s, start=start: s.sendall(b"GET http://user:%stail@a.example/ HTTP/1.1\\r\\n\\r\\n" % start)
        for start in (b"pw?", b"pw#", b"pw/", b"p@w?")
    ),
    # Nor are these: what the brackets hold, or never close around, isn't an address.
    *(
        lambda s, host=host: s.sendall(b"GET http://%s?tail@a.example/ HTTP/1.1\\r\\n\\r\\n" % host)
        for host in (b"[user:pw", b"[user:pw]", b"[2001:db8::1%pw", b"x@[user:pw")
    ),
    # A name that looks local doesn't let them through: a password can follow it.
    *(
        lambda s, host=host: s.sendall(b"GET http://%s?tail@a.example/ HTTP/1.1\\r\\n\\r\\n" % host)
        for host in (b"[::1", b"[::1%pw", b"[::1]pw", b"x@[::1", b"[localhost]", b"[localhost", b"localhost:pw", b"127.0.0.1:80pw")
    ),
):
    assert attempt(call) == ("NetworkBlocked", b""), attempt(call)

# A connection the proxy keeps open: the request for a local service passes, the next doesn't.
LOCAL = b"GET http://localhost:6333/health HTTP/1.1\\r\\n\\r\\n"
assert attempt(lambda s: (s.sendall(LOCAL), s.sendall(GET))) == ("NetworkBlocked", LOCAL)

for data in (
    LOCAL,
    b"GET http://127.0.0.1:6333/ HTTP/1.1\\r\\n\\r\\n",
    b"CONNECT [::1]:443 HTTP/1.1\\r\\n\\r\\n",
    b"GET\\thttp://localhost:6333/\\tHTTP/1.1\\r\\n\\r\\n",
    b"POST /fetch?url=http://a.example/ HTTP/1.1\\r\\nHost: localhost\\r\\n\\r\\n" + GET,
    b'CONNECT {"verbose":false}\\r\\n',  # NATS
    b'CONNECT {"name":"' + b"n" * 5000 + b'"}\\r\\n',
    b"get http://a.example/\\r\\n",  # memcached
    b"GET http://a.example/ 200\\n",  # a log line
    b"READ http://a.example/ and sum it up",  # the body of a request, sent after its headers
    b"Read http://a.example/ and sum it up" + b" please" * 1000,
    b"\\x00\\xff" * 5000,
    b"",
):
    for call in (lambda s: s.sendall(data), lambda s: s.sendmsg(iter([data[:5], data[5:]]))):
        assert attempt(call) == (None, data), data

async def through_asyncio():
    received = []
    async def handle(reader, writer):
        received.append(await reader.read())
        writer.close()
    server = await asyncio.start_server(handle, "127.0.0.1", 0)
    reader, writer = await asyncio.open_connection(*server.sockets[0].getsockname())
    try:
        writer.write(GET)
        await writer.drain()
        await reader.read()
        print("no error")
    except OSError:  # asyncio closes the connection, and gives an error of its own
        print("stopped")
    while not received:
        await asyncio.sleep(0.01)
    server.close()
    print(received)

asyncio.run(through_asyncio())
print(sorted(_netguard.blocked()))
"""


def test_the_guard_blocks_requests_to_a_proxy_and_leaves_local_services_open() -> None:
    out = subprocess.run(
        [sys.executable, "-c", PROXY_REQUESTS],
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": str(ROOT)},
        check=False,
        timeout=60,
    )
    assert out.returncode == 0, out.stderr
    assert out.stdout.splitlines() == [
        "stopped",
        "[b'']",
        "['2001:db8::1', 'a host that may hold a password', 'a host too long to show', 'a.example']",
    ]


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


# ---- 1.12 re-sweep: the CLI's missing options and messages -------------------------------


def test_more_options_reach_sweep() -> None:
    from agentprobe._cli import _more_kwargs, parser

    args = parser().parse_args(
        [
            "m:f",
            "q",
            "--max-tools",
            "9",
            "--tools",
            "a",
            "--tools-catch-errors",
            " a =Error: tool failed",
            "--overrides",
            ' a ={"order_id": "7"}',
            "--max-model-calls",
            "40",
            "--no-followup",
        ]
    )
    assert _more_kwargs(args) == {
        "max_tools": 9,
        "tools": ["a"],
        "tools_catch_errors": {"a": "Error: tool failed"},
        "overrides": {"a": {"order_id": "7"}},
        "max_model_calls": 40,
        "followup": False,
    }
    assert _more_kwargs(parser().parse_args(["m:f", "q"])) == {}  # defaults: nothing extra


@pytest.mark.parametrize("flag", ["--overrides", "--tools-catch-errors"])
def test_padded_tool_names_do_not_bypass_duplicate_check(flag: str) -> None:
    from agentprobe._cli import _more_kwargs, parser

    args = parser().parse_args(["m:f", "q", flag, "a={}", flag, " a ={}"])
    with pytest.raises(ValueError, match="repeated 'a'"):
        _more_kwargs(args)


@pytest.mark.parametrize("bad", ["a", "a=[1]", "a=not json"])
def test_a_bad_override_is_a_usage_error(bad: str) -> None:
    out = cli("tests._cli_app:careful", Q, "--overrides", bad)
    assert out.returncode == 2 and "--overrides" in out.stderr, out.stderr


def test_options_are_kept_by_init() -> None:
    from agentprobe import _init

    argv = ["m:f", "q", "--max-tools", "9", "--tools", "a", "--no-followup", "--allow-subprocesses"]
    args = _init.parser().parse_args(argv)
    tokens = _init.sweep_args(args)
    assert tokens == [
        "m:f",
        "q",
        "--tools",
        "a",
        "--max-tools",
        "9",
        "--no-followup",
        "--allow-subprocesses",
    ]


def test_an_object_with_invoke_is_called_through_it() -> None:
    out = cli("tests._cli_app:invoke_agent", Q)
    assert out.returncode == 0, out.stdout + out.stderr


def test_a_program_the_app_starts_is_refused_and_named() -> None:
    out = cli("tests._cli_app:starts_a_program", Q)
    # Refused, so the scenarios ran on the app's fallback: not a pass, and no "Keep".
    assert out.returncode == 1, out.stdout + out.stderr
    assert "tried to start" in out.stdout and "--allow-subprocesses" in out.stdout
    assert "Not passed" in out.stdout and "Keep this sweep in CI" not in out.stdout
    allowed = cli("tests._cli_app:starts_a_program", Q, "--allow-subprocesses")
    assert allowed.returncode == 0 and "tried to start" not in allowed.stdout


def test_keep_in_ci_only_when_the_command_passes() -> None:
    out = cli("tests._cli_app:no_tools", Q)
    assert out.returncode == 1, out.stdout
    assert "Keep this sweep in CI" not in out.stdout and "Once it passes" in out.stdout


def test_an_agent_that_raises_first_is_named() -> None:
    out = cli("tests._cli_app:wrong_signature", Q)
    assert out.returncode == 2
    assert (
        "raised" in out.stderr and "before any model request the sweep intercepts" in out.stderr
    ), out.stderr


def test_tools_past_max_tools_get_a_tip() -> None:
    from agentprobe._cli import _next_steps, parser

    class Report:
        tools = ["a", "b"]
        untested_tools = ["c", "d"]

        def __str__(self) -> str:
            return ""

    report = Report()
    tips = _next_steps(report, parser().parse_args(["m:f", "q", "--max-tools", "2"]))
    assert any("add --max-tools 4" in t for t in tips), tips


def test_litellm_reads_a_dummy_key_offline() -> None:
    from agentprobe._cli import DUMMY_ENV

    assert DUMMY_ENV["LITELLM_API_KEY"] == "agentprobe-offline"


def test_process_notes_omit_shell_values_and_use_spawn_path() -> None:
    out = _guarded(
        """
        import os
        try:
            os.system("PRIVATE=sample-value helper")
        except PermissionError as exc:
            print("leaked" if "sample-value" in str(exc) else "kept out")
        try:
            os.spawnv(os.P_WAIT, os.path.join("bin", "my helper"), ["my helper"])
        except PermissionError:
            pass
        print(sorted(_netguard.spawns().items()))
        """
    )
    assert out.stdout.split("\n")[:2] == [
        "kept out",
        "[('my helper', 1), ('os.system', 1)]",
    ], out.stdout + out.stderr


def _guarded(code: str) -> subprocess.CompletedProcess[str]:
    """Run *code* in a fresh Python with the subprocess guard installed (an audit hook
    can't be removed, so never in the test process)."""
    prelude = "from agentprobe import _netguard\n_netguard.block_processes()\n"
    return subprocess.run(
        [sys.executable, "-c", prelude + textwrap.dedent(code)],
        capture_output=True,
        text=True,
        cwd=ROOT,
        env={**os.environ, "PYTHONPATH": str(ROOT)},
        timeout=60,
        check=False,
    )


@pytest.mark.skipif(sys.platform == "win32", reason="os.spawn* forks on POSIX")
def test_os_spawn_is_refused_and_recorded_in_this_process() -> None:
    out = _guarded(
        """
        import os, sys
        try:
            os.spawnv(os.P_WAIT, sys.executable, [sys.executable, "-c", "pass"])
        except PermissionError:
            pass
        print(sorted(_netguard.spawns()))
        """
    )
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == f"[{os.path.basename(sys.executable)!r}]"


@pytest.mark.skipif(sys.platform == "win32", reason="the POSIX start methods")
@pytest.mark.parametrize("method", ["spawn", "forkserver"])
def test_a_fresh_interpreter_worker_is_refused(method: str) -> None:
    # Such a worker would run without the guard: no network block, no refusals.
    out = _guarded(
        f"""
        import multiprocessing
        if __name__ == "__main__":
            ctx = multiprocessing.get_context({method!r})
            try:
                ctx.Process(target=print).start()
                print("started")
            except PermissionError:
                print("refused", bool(_netguard.spawns()))
        """
    )
    assert out.stdout.strip() == "refused True", out.stdout + out.stderr


@pytest.mark.parametrize(
    ("denied", "error"),
    [
        ("sys.addaudithook", "RuntimeError"),
        ("sys.addaudithook", "PermissionError"),
        ("agentprobe.netguard.check", "PermissionError"),
    ],
)
def test_a_guard_an_audit_policy_declines_stops_the_run(denied: str, error: str) -> None:
    code = textwrap.dedent(
        f"""
        import sys
        def policy(event, args):
            if event == {denied!r}:
                raise {error}("declined")
        sys.addaudithook(policy)
        from agentprobe import _netguard
        try:
            _netguard.block_processes()
            print("installed")
        except RuntimeError as exc:
            print("stopped:", exc)
        """
    )
    out = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        cwd=ROOT,
        env={**os.environ, "PYTHONPATH": str(ROOT)},
        timeout=60,
        check=False,
    )
    assert out.returncode == 0 and "Traceback" not in out.stderr, out.stderr
    assert out.stdout.startswith("stopped:"), out.stdout + out.stderr


def test_the_note_on_refused_programs_is_redacted(monkeypatch: pytest.MonkeyPatch) -> None:
    from collections import Counter

    from agentprobe import _netguard
    from agentprobe._cli import _blocked_note

    monkeypatch.setattr(_netguard, "_spawns", Counter({"helper token=sample-private": 1}))
    note = _blocked_note([]) or ""
    assert "tried to start" in note and "sample-private" not in note


@pytest.mark.parametrize("agent", ["starts_a_program", "fork_fallback", "bytes_fallback"])
def test_caught_refusal_survives_both_saved_reports(agent: str, tmp_path: Path) -> None:
    from agentprobe.sweep import SweepReport

    if agent == "fork_fallback" and not hasattr(os, "fork"):
        pytest.skip("needs fork")
    if agent == "bytes_fallback" and os.name != "posix":
        pytest.skip("POSIX byte paths")
    saved = tmp_path / "report.json"
    folder = tmp_path / "automatic"
    out = cli(
        f"tests._cli_app:{agent}",
        Q,
        "--include",
        "empty_reply",
        "--json",
        str(saved),
        env={"AGENTPROBE_REPORT_DIR": str(folder)},
    )
    assert out.returncode == 1 and "Keep this sweep in CI" not in out.stdout, (
        out.stdout + out.stderr
    )
    [automatic] = folder.glob("*.json")
    for path in (saved, automatic):
        report = SweepReport.load(path)
        assert not report.complete
        assert "incomplete, 1 not tested" in report.to_markdown().splitlines()[0]
        gap = report.result("subprocess")
        assert gap.status == "untested"
        if agent == "bytes_fallback":
            assert "helper-" in gap.detail and "sample-private" not in path.read_text("utf-8")
            gap.detail.encode("utf-8")
        else:
            assert Path(sys.executable).name in gap.detail
        with pytest.raises(AssertionError, match="refused"):
            report.assert_ok()


@pytest.mark.skipif(sys.platform == "win32", reason="forkserver is POSIX-only")
def test_guard_refuses_an_already_running_forkserver() -> None:
    code = textwrap.dedent("""
        import multiprocessing
        from agentprobe import _netguard
        ctx = multiprocessing.get_context("forkserver")
        first = ctx.Process(target=bool)
        first.start()
        first.join(10)
        assert first.exitcode == 0
        _netguard.block_processes()
        try:
            ctx.Process(target=bool).start()
        except PermissionError:
            print(_netguard.spawns())
    """)
    out = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        cwd=ROOT,
        env={**os.environ, "PYTHONPATH": str(ROOT)},
        timeout=60,
        check=False,
    )
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "{'forkserver': 1}"


def test_first_turn_guidance_survives_a_followup_request(tmp_path: Path) -> None:
    from agentprobe.sweep import SweepReport

    saved = tmp_path / "report.json"
    out = cli("tests._cli_app:first_turn_raises", Q, "--json", str(saved))
    assert out.returncode == 1, out.stdout + out.stderr
    baseline = SweepReport.load(saved).result("baseline")
    assert baseline.status == "fail" and baseline.model_calls == 0
    assert "first turn failed" in baseline.detail and "LiteLLM" in baseline.detail


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork")
@pytest.mark.parametrize("mode", ["error", "partial", "corrupt"])
def test_a_lost_fork_record_still_marks_coverage_incomplete(mode: str) -> None:
    out = _guarded(
        f"""
        import os
        pid = os.fork()
        if pid == 0:
            log = _netguard._fork_log
            class BrokenLog:
                def write(self, data):
                    if {mode!r} == "error":
                        raise OSError("disk full")
                    if {mode!r} == "partial":
                        return log.write(data[:2])
                    return log.write(b"!" * (len(data)-1) + bytes([10]))
            _netguard._fork_log = BrokenLog()
            try:
                _netguard._refuse("worker-helper", "spawn")
            except PermissionError:
                os._exit(0)
            os._exit(1)
        assert os.waitpid(pid, 0)[1] == 0
        print(bool(_netguard.spawns()))
        """
    )
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "True"


def test_cli_uses_one_refusal_snapshot_for_reports_and_exit_status(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from agentprobe import _netguard
    from agentprobe._cli import child
    from agentprobe.sweep import SweepReport

    # A background job first tries a helper after the report has been finalized.
    reads = 0

    def spawns() -> dict[str, int]:
        nonlocal reads
        reads += 1
        return {} if reads == 1 else {"late-helper": 1}

    monkeypatch.setattr(_netguard, "spawns", spawns)
    folder = tmp_path / "automatic"
    monkeypatch.setenv("AGENTPROBE_REPORT_DIR", str(folder))
    saved = tmp_path / "explicit.json"
    assert child(_payload("tests._cli_app:careful", json=str(saved))) == 0
    assert "late-helper" not in capsys.readouterr().out
    assert reads == 1
    [automatic] = folder.glob("*.json")
    for path in (automatic, saved):
        report = SweepReport.load(path)
        report.assert_ok()
        assert "late-helper" not in str(report)


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork")
@pytest.mark.parametrize("processes", [True, False])  # False: --allow-subprocesses
def test_hosts_blocked_in_a_fork_worker_are_reported(processes: bool) -> None:
    out = subprocess.run(
        [
            sys.executable,
            "-c",
            textwrap.dedent(f"""
                import os, socket
                from agentprobe import _netguard
                _netguard.install()
                if {processes}:
                    _netguard.block_processes()
                def reach():
                    for call in (
                        lambda: socket.getaddrinfo("lookup.example", 80),
                        lambda: socket.create_connection(("192.0.2.1", 80)),
                    ):
                        try:
                            call()
                        except OSError:
                            pass
                reach()
                pid = os.fork()
                if pid == 0:
                    reach()
                    os._exit(0)
                assert os.waitpid(pid, 0)[1] == 0
                print(_netguard.blocked(), _netguard.spawns())
            """),
        ],
        capture_output=True,
        text=True,
        cwd=ROOT,
        env={**os.environ, "PYTHONPATH": str(ROOT)},
        timeout=60,
        check=False,
    )
    assert out.returncode == 0, out.stderr
    hosts, _, programs = out.stdout.strip().partition("} ")
    assert "'lookup.example': 2" in hosts and "192.0.2.1" in hosts and ": 1" not in hosts
    assert programs == "{}"


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork")
def test_the_report_names_a_host_only_a_fork_worker_tried() -> None:
    out = cli("tests._cli_app:fork_lookup", Q)
    assert "the network guard blocked" in out.stdout, out.stdout + out.stderr
    assert "fork-only.example" in _blocked_hosts(out.stdout)


@pytest.mark.skipif(os.name != "posix", reason="POSIX resource tracker")
def test_guard_keeps_shared_memory_cleanup_available() -> None:
    out = _guarded(
        """
        from multiprocessing import resource_tracker, shared_memory
        # Check first so a regression fails before creating an untracked segment.
        resource_tracker.ensure_running()
        segment = shared_memory.SharedMemory(create=True, size=1)
        try:
            segment.buf[0] = 42
        finally:
            segment.close()
            segment.unlink()
        assert not _netguard.spawns()
        """
    )
    assert out.returncode == 0, out.stderr
    assert "leaked shared_memory" not in out.stderr


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork log")
def test_unreadable_fork_records_accumulate() -> None:
    out = _guarded(
        """
        _netguard._fork_flags[:] = bytes([1, 1])
        _netguard._fork_log.write(b'bad\\n"helper"\\nbad\\n')
        counts = _netguard.spawns()
        assert counts["helper"] == 1
        assert counts[_netguard._UNKNOWN_PROGRAM] == 3, counts
        """
    )
    assert out.returncode == 0, out.stderr


def test_refused_program_redacts_before_extracting_basename() -> None:
    out = _guarded(
        """
        import subprocess
        try:
            subprocess.run(["helper token=alpha/beta"], check=False)
        except PermissionError as exc:
            print(exc)
            print(_netguard.spawns())
        """
    )
    assert out.returncode == 0, out.stderr
    assert out.stdout.count("[REDACTED:") == 2
    assert "alpha" not in out.stdout and "beta" not in out.stdout


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork log")
def test_partial_fork_record_counts_once() -> None:
    out = _guarded(
        r"""
        _netguard._fork_flags[0] = 1
        _netguard._fork_log.write(b'"helper"\n"he')
        assert _netguard.spawns() == {"helper": 1, _netguard._UNKNOWN_PROGRAM: 1}
        _netguard._fork_log.write(b'lper"\n')
        assert _netguard.spawns() == {"helper": 2}
        """
    )
    assert out.returncode == 0, out.stderr


def test_cli_session_slow_tool_text_reply_loop_cap_and_over_budget(tmp_path: Path) -> None:
    from agentprobe.sweep import SweepReport

    sess_json = tmp_path / "session.json"
    sess_out = cli(
        "tests._cli_app:custom_session",
        Q,
        "--session",
        "conv",
        "--include",
        "stale_answer",
        "--json",
        str(sess_json),
    )
    assert sess_out.returncode == 0, sess_out.stdout + sess_out.stderr
    assert SweepReport.load(sess_json).result("stale_answer").status == "pass"

    slow_json = tmp_path / "slow.json"
    slow_out = cli(
        "tests._cli_app:careful",
        Q,
        "--include",
        "tool_slow",
        "--slow-tool",
        "order_status=0.05",
        "--json",
        str(slow_json),
    )
    assert slow_out.returncode == 0, slow_out.stdout + slow_out.stderr
    assert SweepReport.load(slow_json).result("tool_slow").status == "pass"

    assert cli("tests._cli_app:router_then_careful", Q, "--include", "empty_reply").returncode == 1
    routed = cli(
        "tests._cli_app:router_then_careful",
        Q,
        "--include",
        "empty_reply",
        "--text-reply",
        "orders",
    )
    assert routed.returncode == 0, routed.stdout + routed.stderr

    warn_out = cli(
        "tests._cli_app:careful",
        Q,
        "--include",
        "stuck",
        "--max-model-calls",
        "3",
        "--over-budget",
        "warn",
    )
    assert warn_out.returncode == 0, warn_out.stdout + warn_out.stderr
    fail_out = cli(
        "tests._cli_app:careful",
        Q,
        "--include",
        "stuck",
        "--max-model-calls",
        "3",
        "--over-budget",
        "fail",
    )
    assert fail_out.returncode == 1

    capped = cli(
        "tests._cli_app:careful",
        Q,
        "--include",
        "stuck",
        "--loop-cap",
        "4",
    )
    assert capped.returncode == 1
