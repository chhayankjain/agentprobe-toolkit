"""The network guard ``agentprobe sweep`` installs before it imports the app.

Loopback stays open (local services the app talks to, AgentProbe's own scripted server);
everything else fails closed: a name lookup for another host raises ``socket.gaierror``, and
a connection or a datagram (``sendto``/``sendmsg``) to a non-loopback address raises
:class:`NetworkBlocked`. Every blocked
attempt is recorded, so the report can list it even when the app caught the exception.
"""

from __future__ import annotations

import ipaddress
import json
import mmap
import os
import socket
import threading
from collections import Counter
from typing import Any, BinaryIO, NoReturn

from agentprobe._redaction import Redactor

_LOCAL_NAMES = frozenset({"localhost", "localhost.localdomain", "ip6-localhost", "ip6-loopback"})


class NetworkBlocked(ConnectionRefusedError):
    """A connection ``agentprobe sweep`` blocked: the sweep runs offline."""


_lock = threading.Lock()
_blocked: Counter[str] = Counter()
_program_redactor = Redactor()
_spawns: Counter[str] = Counter()
# Fork workers inherit this anonymous append-only file. Each refusal is one write,
# so workers never need to acquire a lock held by a thread in the parent.
_fork_log: BinaryIO | None = None
# Shared, monotonic flags: a worker saw a refusal, and a log write failed.
# Recording the coverage gap must not depend on disk space or a complete write.
_fork_flags: mmap.mmap | None = None
_UNKNOWN_PROGRAM = "fork worker (program name unavailable)"
_in_worker = False
_installed = False
_processes_installed = False

#: Audit events that start another program: it would run outside this guard.
_SPAWN_EVENTS = frozenset(
    {
        "subprocess.Popen",
        "os.system",
        "os.posix_spawn",
        "os.spawn",
        "os.exec",
        "os.startfile",
        "_winapi.CreateProcess",
    }
)


def blocked() -> dict[str, int]:
    """Each blocked host (or address) and how many times it was tried, in first-seen order."""
    with _lock:
        return dict(_blocked)


def spawns() -> dict[str, int]:
    """Each program the app tried to start (refused), and how many times."""
    with _lock:
        counts = _spawns.copy()
        if _fork_flags is not None and _fork_flags[0]:
            assert _fork_log is not None
            try:
                # Never move the write offset shared with active workers.
                fd = _fork_log.fileno()
                size = os.fstat(fd).st_size
                data = os.pread(fd, size, 0)
                if _fork_flags[1] or len(data) != size or not data.endswith(b"\n"):
                    counts[_UNKNOWN_PROGRAM] += 1
            except (OSError, ValueError):
                counts[_UNKNOWN_PROGRAM] += 1
            else:
                # The count above already covers an unfinished final record.
                # Only decode complete lines, even if the tail looks like valid JSON.
                complete = data[: data.rfind(b"\n") + 1]
                for line in complete.splitlines():
                    try:
                        name = json.loads(line)
                    except ValueError:
                        name = None
                    if isinstance(name, str) and name:
                        counts[name] += 1
                    else:
                        counts[_UNKNOWN_PROGRAM] += 1
        return dict(counts)


def program_names(counts: dict[str, int]) -> str:
    """Summarize recorded names. The report and CLI redact the resulting text."""
    return ", ".join(f"{h} ({n}x)" if n > 1 else h for h, n in list(counts.items())[:10])


def _after_fork() -> None:
    global _lock, _in_worker, _program_redactor
    # The parent may have held the redactor lock at fork.
    _program_redactor = Redactor()
    _lock = threading.Lock()
    _in_worker = True


def _refuse(program: Any, event: str) -> NoReturn:
    """Record a refused launch of *program* (shown by its file name only) and raise."""

    if isinstance(program, (list, tuple)) and program:
        program = program[0]
    if isinstance(program, (bytes, os.PathLike)):
        program = os.fsdecode(program)
    # A slash inside a credential can leave an unrecognizable suffix after basename.
    shown = (
        os.path.basename(_program_redactor.text(str(program)))
        if isinstance(program, str)
        else event
    )
    shown = (shown or event).encode("utf-8", "backslashreplace").decode("utf-8")
    if _in_worker and _fork_log is not None:
        assert _fork_flags is not None
        _fork_flags[0] = 1
        record = (json.dumps(shown) + "\n").encode("ascii")
        try:
            if _fork_log.write(record) != len(record):
                _fork_flags[1] = 1
        except (OSError, ValueError):
            _fork_flags[1] = 1
    else:
        with _lock:
            _spawns[shown] += 1
    raise PermissionError(
        f"agentprobe sweep runs offline: starting another program ({shown}) is blocked; "
        "pass --allow-subprocesses to allow it"
    )


def block_processes() -> None:
    """Refuse to start other programs in this process (idempotent): a program the app
    starts (a shell command, ``npx``, a stdio tool server, a ``multiprocessing`` worker
    started with "spawn") runs outside the guard, so it could reach the network. Each
    refusal is recorded here, in this process, for the report. Raises RuntimeError if the
    guard can't be installed (an audit policy already in place declined it)."""
    global _processes_installed, _fork_log, _fork_flags
    if _processes_installed:
        return
    import sys

    if os.name == "posix":
        # SharedMemory creates the segment before registering it. If the guard
        # blocks the tracker's first launch there, the segment can be orphaned.
        from multiprocessing import resource_tracker

        try:
            resource_tracker.ensure_running()
        except OSError as exc:
            raise RuntimeError("couldn't start the shared-memory resource tracker") from exc

    seen = threading.Event()

    def hook(event: str, args: tuple[Any, ...]) -> None:
        if event == "agentprobe.netguard.check":
            seen.set()
            return
        if event not in _SPAWN_EVENTS:
            return
        # os.system receives a shell string, which can begin with private environment
        # assignments. Never include that string in exceptions or reports.
        if event == "os.system":
            program: Any = event
        elif event == "os.spawn" and len(args) > 1:
            program = args[1]  # the first argument is the spawn mode
        else:
            program = args[0] if args else event
        _refuse(program, event)

    try:
        sys.addaudithook(hook)
        sys.audit("agentprobe.netguard.check")
    except Exception as exc:
        # Existing audit policies may reject either event with an arbitrary exception.
        raise RuntimeError("the subprocess guard couldn't be installed (audit policy)") from exc
    if not seen.is_set():
        # An audit hook already in place can decline new ones: then nothing here would
        # refuse a launch, so the offline run must not go on as if it did.
        raise RuntimeError("the subprocess guard couldn't be installed (an audit hook declined it)")

    if hasattr(os, "register_at_fork"):
        import tempfile
        from multiprocessing import forkserver

        try:
            _fork_flags = mmap.mmap(-1, 2)
            _fork_log = tempfile.TemporaryFile(mode="w+b", buffering=0)
        except OSError as exc:
            raise RuntimeError("couldn't record subprocess refusals in fork workers") from exc
        os.register_at_fork(after_in_child=_after_fork)

        # An existing server can start a worker without calling fork_exec here.
        def refuse_worker(fds: Any) -> NoReturn:
            _refuse("forkserver", "forkserver")

        setattr(forkserver, "connect_to_new_process", refuse_worker)

    # os.spawn*() on POSIX forks before its os.exec event, so the hook would refuse in the
    # child and the record would be lost: refuse before the fork, here.
    for name in (
        "spawnv",
        "spawnve",
        "spawnvp",
        "spawnvpe",
        "spawnl",
        "spawnle",
        "spawnlp",
        "spawnlpe",
    ):
        if hasattr(os, name):

            def refuse(mode: Any, file: Any, *args: Any, _name: str = name) -> Any:
                _refuse(file, f"os.{_name}")

            setattr(os, name, refuse)
    # multiprocessing's "spawn" and "forkserver" start a fresh interpreter, without this
    # guard, through _posixsubprocess.fork_exec (no audit event). subprocess reaches it
    # only after its own refused event.
    try:
        import _posixsubprocess
    except ImportError:  # pragma: no cover - Windows: _winapi.CreateProcess is audited
        pass
    else:

        def fork_exec(args: Any, *rest: Any, **kwargs: Any) -> Any:
            _refuse(args, "fork_exec")

        _posixsubprocess.fork_exec = fork_exec
    _processes_installed = True


def _record(target: str) -> None:
    with _lock:
        _blocked[target] += 1


def _is_local_host(host: Any) -> bool:
    if host is None:
        return True  # a passive (wildcard) lookup, as for bind()
    if isinstance(host, bytes):
        host = host.decode("ascii", "replace")
    if not isinstance(host, str):
        return False
    name = host.strip("[]").rstrip(".").lower()
    if name in _LOCAL_NAMES or name.endswith(".localhost"):
        return True
    try:
        return ipaddress.ip_address(name.split("%", 1)[0]).is_loopback
    except ValueError:
        return False


def _is_local_address(address: Any) -> bool:
    if isinstance(address, (str, bytes)):
        return True  # AF_UNIX path
    if isinstance(address, tuple) and address:
        return _is_local_host(address[0])
    return False


def install() -> None:
    """Install the guard in this process (idempotent)."""
    global _installed
    if _installed:
        return
    _installed = True
    real_getaddrinfo = socket.getaddrinfo
    real_connect = socket.socket.connect
    real_connect_ex = socket.socket.connect_ex
    real_sendto = socket.socket.sendto
    real_sendmsg = getattr(socket.socket, "sendmsg", None)

    def getaddrinfo(host: Any, *args: Any, **kwargs: Any) -> Any:
        if not _is_local_host(host):
            shown = host.decode("ascii", "replace") if isinstance(host, bytes) else str(host)
            _record(shown)
            raise socket.gaierror(
                socket.EAI_NONAME, f"agentprobe sweep runs offline: lookup of {shown} blocked"
            )
        return real_getaddrinfo(host, *args, **kwargs)

    def _check(sock: socket.socket, address: Any) -> None:
        if sock.family in (socket.AF_INET, socket.AF_INET6) and not _is_local_address(address):
            shown = f"{address[0]}:{address[1]}" if isinstance(address, tuple) else str(address)
            _record(shown)
            raise NetworkBlocked(f"agentprobe sweep runs offline: connection to {shown} blocked")

    def connect(self: socket.socket, address: Any) -> None:
        _check(self, address)
        real_connect(self, address)

    def connect_ex(self: socket.socket, address: Any) -> int:
        _check(self, address)
        return real_connect_ex(self, address)

    def sendto(self: socket.socket, data: Any, *args: Any) -> int:
        # sendto(data, address) or sendto(data, flags, address)
        if args:
            _check(self, args[-1])
        return real_sendto(self, data, *args)

    def sendmsg(self: socket.socket, buffers: Any, *args: Any, **kwargs: Any) -> int:
        # sendmsg(buffers[, ancdata[, flags[, address]]])
        address = kwargs.get("address", args[2] if len(args) > 2 else None)
        if address is not None:
            _check(self, address)
        assert real_sendmsg is not None
        return real_sendmsg(self, buffers, *args, **kwargs)  # type: ignore[no-any-return]

    socket.getaddrinfo = getaddrinfo
    # No proxy, from the environment or (macOS, Windows) the system settings urllib and
    # requests read: a local proxy is loopback, so it would carry requests out unseen.
    import urllib.request

    urllib.request.getproxies = lambda: {}
    socket.socket.connect = connect  # type: ignore[assignment,method-assign]
    socket.socket.connect_ex = connect_ex  # type: ignore[assignment,method-assign]
    socket.socket.sendto = sendto  # type: ignore[assignment,method-assign]
    if real_sendmsg is not None:
        socket.socket.sendmsg = sendmsg  # type: ignore[assignment,method-assign]
