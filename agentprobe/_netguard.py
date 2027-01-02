"""The network guard ``agentprobe sweep`` installs before it imports the app.

Loopback stays open (local services the app talks to, AgentProbe's own scripted server);
everything else fails closed: a name lookup for another host raises ``socket.gaierror``, and
a connection, a datagram (``sendto``/``sendmsg``), or a ``grpc`` / ``grpc.aio`` channel to a
non-loopback (or unreadable) target raises :class:`NetworkBlocked`, and so does an HTTP request
that asks a proxy on loopback for another host. Every blocked attempt is recorded, so the report
can list it even when the app caught the exception.
"""

from __future__ import annotations

import contextlib
import ipaddress
import json
import mmap
import os
import re
import socket
import sys
import threading
from collections import Counter
from types import ModuleType
from typing import Any, BinaryIO, NoReturn

from agentprobe._redaction import Redactor

_LOCAL_NAMES = frozenset({"localhost", "localhost.localdomain", "ip6-localhost", "ip6-loopback"})

#: A request only a proxy gets: ``CONNECT host:port`` or ``GET http://host/``. The group is
#: the host it asks for. A method is any token (RFC 9110), such as ``VERSION-CONTROL``. The line
#: has to end with the HTTP version, since other text sent to a local service can start alike
#: (NATS has a CONNECT too). A URL, unlike a CONNECT, can also be too long to see its end. A
#: proxy may take any blank for a space, and skip empty lines before the request (RFC 9112).
_PROXY_REQUEST = re.compile(
    rb"[\r\n]*(?:CONNECT[ \t\v\f]++(?=[^\r\n]*?[ \t\v\f]HTTP/1\.[01][ \t\v\f]*\r?\n)"
    rb"|[!#$%&'*+.^_`|~0-9A-Za-z-]+[ \t\v\f]++[A-Za-z][A-Za-z0-9+.-]*://"
    rb"(?=[^\r\n]*?[ \t\v\f]HTTP/1\.[01][ \t\v\f]*\r?\n|\S{4096}))"
    rb"([^\s/?#]*)"
)
_REQUEST_HEAD = 8192
#: The host and port of such a request: an address in brackets (its zone left out), or a name
#: without a percent sign, since a proxy may decode it to another host than the one read here.
_AUTHORITY = re.compile(r"(?:\[([^\]%]*)(?:%[^\]]*)?\]|([^:%\[\]]*))(?::[0-9]*)?")
_MAYBE_PASSWORD = "a host that may hold a password"
_UNREADABLE_GRPC_TARGET = "an unreadable gRPC target"
_GRPC_MODULES = frozenset({"grpc", "grpc.aio"})
_GRPC_CHANNEL_FUNCS = ("insecure_channel", "secure_channel")
_GRPC_BRACKETED_HOST = re.compile(r"^\[([^\]]+)\](?::([0-9]+))?$")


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
# The same pair for the hosts blocked in fork workers.
_host_log: BinaryIO | None = None
_host_flags: mmap.mmap | None = None
_UNKNOWN_HOST = "fork worker (host unavailable)"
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
    """Each blocked host (or address) and how many times it was tried, in first-seen order
    (those tried in fork workers last)."""
    with _lock:
        return _with_workers(_blocked, _host_log, _host_flags, _UNKNOWN_HOST)


def spawns() -> dict[str, int]:
    """Each program the app tried to start (refused), and how many times."""
    with _lock:
        return _with_workers(_spawns, _fork_log, _fork_flags, _UNKNOWN_PROGRAM)


def _with_workers(
    own: Counter[str], log: BinaryIO | None, flags: mmap.mmap | None, unknown: str
) -> dict[str, int]:
    """This process's counts plus the records in its fork workers' *log*. A record that
    can't be read counts as *unknown*, so a gap always shows."""
    counts = own.copy()
    if flags is not None and flags[0]:
        assert log is not None
        try:
            # Never move the write offset shared with active workers.
            fd = log.fileno()
            size = os.fstat(fd).st_size
            data = os.pread(fd, size, 0)
            if flags[1] or len(data) != size or not data.endswith(b"\n"):
                counts[unknown] += 1
        except (OSError, ValueError):
            counts[unknown] += 1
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
                    counts[unknown] += 1
    return dict(counts)


def _append(log: BinaryIO, flags: mmap.mmap, name: str) -> None:
    """Add one record from a fork worker, in one write."""
    flags[0] = 1
    record = (json.dumps(name) + "\n").encode("ascii")
    try:
        if log.write(record) != len(record):
            flags[1] = 1
    except (OSError, ValueError):
        flags[1] = 1


def _shared_log() -> tuple[BinaryIO, mmap.mmap]:
    """An anonymous file and two flags that fork workers share with this process."""
    import tempfile

    flags = mmap.mmap(-1, 2)
    return tempfile.TemporaryFile(mode="w+b", buffering=0), flags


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
        _append(_fork_log, _fork_flags, shown)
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
        from multiprocessing import forkserver

        try:
            _fork_log, _fork_flags = _shared_log()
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
    if _in_worker and _host_log is not None:
        assert _host_flags is not None
        _append(_host_log, _host_flags, target)
        return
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


def _valid_port(port: str | None) -> bool:
    if port is None:
        return True
    return port.isascii() and port.isdigit() and len(port) <= 5 and int(port) <= 65535


def _parse_grpc_host_port(value: str) -> str | None:
    """Parse ``host``, ``host:port``, ``[ipv6]``, ``[ipv6]:port``, or bare ``ipv6``.

    Returns the host/IP string, or ``None`` if *value* cannot be parsed safely.
    """
    if not value:
        return None
    if value.startswith("["):
        match = _GRPC_BRACKETED_HOST.fullmatch(value)
        if match is None or not _valid_port(match[2]):
            return None
        addr_part = match[1].split("%", 1)[0]
        try:
            return str(ipaddress.IPv6Address(addr_part))
        except ValueError:
            return None
    if value.count(":") > 1:
        addr_part = value.split("%", 1)[0]
        try:
            return str(ipaddress.IPv6Address(addr_part))
        except ValueError:
            return None
    host, sep, port = value.partition(":")
    if sep and not _valid_port(port):
        return None
    if not host or any(ch.isspace() or ch in "/@%?#[]" for ch in host):
        return None
    return host


def _grpc_blocked_target(target: Any) -> str | None:
    """Return ``None`` if gRPC *target* is local/loopback, or the blocked label to record."""
    if isinstance(target, bytes):
        target = target.decode("utf-8", "replace")
    if not isinstance(target, str) or not target:
        return _UNREADABLE_GRPC_TARGET

    lower = target.lower()
    if lower.startswith("unix-abstract:"):
        rest = target[len("unix-abstract:") :]
        return None if rest else _UNREADABLE_GRPC_TARGET
    if lower.startswith("unix:"):
        rest = target[len("unix:") :]
        if rest.startswith("///"):
            return None if len(rest) > 3 else _UNREADABLE_GRPC_TARGET
        if rest.startswith("//"):
            return _UNREADABLE_GRPC_TARGET
        return None if rest else _UNREADABLE_GRPC_TARGET

    if lower.startswith("dns:"):
        rest = target[len("dns:") :]
        if rest.startswith("//"):
            authority, sep, endpoint = rest[2:].partition("/")
            if not sep or not endpoint:
                return _UNREADABLE_GRPC_TARGET
            if authority:
                auth_host = _parse_grpc_host_port(authority)
                if auth_host is None:
                    return _UNREADABLE_GRPC_TARGET
                if not _is_local_host(auth_host):
                    return auth_host
            target_part = endpoint
        else:
            target_part = rest
        host = _parse_grpc_host_port(target_part)
        if host is None:
            return _UNREADABLE_GRPC_TARGET
        return None if _is_local_host(host) else host

    if lower.startswith("ipv4:"):
        rest = target[len("ipv4:") :]
        if rest.startswith("///"):
            rest = rest[3:]
        elif rest.startswith("//"):
            return _UNREADABLE_GRPC_TARGET
        if not rest:
            return _UNREADABLE_GRPC_TARGET
        for entry in rest.split(","):
            host = _parse_grpc_host_port(entry)
            if host is None:
                return _UNREADABLE_GRPC_TARGET
            try:
                addr4 = ipaddress.IPv4Address(host)
            except ValueError:
                return _UNREADABLE_GRPC_TARGET
            if not addr4.is_loopback:
                return str(addr4)
        return None

    if lower.startswith("ipv6:"):
        rest = target[len("ipv6:") :]
        if "%" in rest:
            return _UNREADABLE_GRPC_TARGET
        if rest.startswith("///"):
            rest = rest[3:]
        elif rest.startswith("//"):
            return _UNREADABLE_GRPC_TARGET
        if not rest:
            return _UNREADABLE_GRPC_TARGET
        for entry in rest.split(","):
            host = _parse_grpc_host_port(entry)
            if host is None:
                return _UNREADABLE_GRPC_TARGET
            try:
                addr6 = ipaddress.IPv6Address(host)
            except ValueError:
                return _UNREADABLE_GRPC_TARGET
            if not addr6.is_loopback:
                return str(addr6)
        return None

    if "://" in target:
        return _UNREADABLE_GRPC_TARGET

    host = _parse_grpc_host_port(target)
    if host is None:
        return _UNREADABLE_GRPC_TARGET
    return None if _is_local_host(host) else host


_GRPC_DISABLE_PROXY_OPTION = ("grpc.enable_http_proxy", 0)


def _merge_grpc_options(existing: Any) -> list[Any]:
    if existing is None:
        return [_GRPC_DISABLE_PROXY_OPTION]
    filtered = [
        opt
        for opt in existing
        if not (
            isinstance(opt, (tuple, list)) and len(opt) >= 1 and opt[0] == "grpc.enable_http_proxy"
        )
    ]
    filtered.append(_GRPC_DISABLE_PROXY_OPTION)
    return filtered


def _patch_grpc_module(module: ModuleType) -> None:
    for name in _GRPC_CHANNEL_FUNCS:
        fn = getattr(module, name, None)
        if not callable(fn) or getattr(fn, "_agentprobe_netguard", False):
            continue
        options_index = 2 if name == "secure_channel" else 1

        def wrapped(
            *args: Any,
            _real: Any = fn,
            _options_index: int = options_index,
            **kwargs: Any,
        ) -> Any:
            if args or "target" in kwargs:
                target = args[0] if args else kwargs["target"]
                blocked_target = _grpc_blocked_target(target)
                if blocked_target is not None:
                    _record(blocked_target)
                    raise NetworkBlocked(
                        f"agentprobe sweep runs offline: gRPC channel to {blocked_target} blocked"
                    )
            if len(args) > _options_index:
                args_list = list(args)
                args_list[_options_index] = _merge_grpc_options(args_list[_options_index])
                args = tuple(args_list)
            else:
                kwargs = dict(kwargs)
                kwargs["options"] = _merge_grpc_options(kwargs.get("options"))
            return _real(*args, **kwargs)

        wrapped._agentprobe_netguard = True  # type: ignore[attr-defined]
        setattr(module, name, wrapped)


class _GrpcLoaderProxy:
    def __init__(self, loader: Any) -> None:
        self._loader = loader

    def create_module(self, spec: Any) -> Any:
        create = getattr(self._loader, "create_module", None)
        return create(spec) if create is not None else None

    def exec_module(self, module: ModuleType) -> None:
        self._loader.exec_module(module)
        _patch_grpc_module(module)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._loader, name)


class _GrpcMetaPathFinder:
    def find_spec(self, fullname: str, path: Any, target: Any = None) -> Any:
        if fullname not in _GRPC_MODULES:
            return None
        found_self = False
        for finder in list(sys.meta_path):
            if finder is self:
                found_self = True
                continue
            if not found_self:
                continue
            find_spec = getattr(finder, "find_spec", None)
            if find_spec is None:
                continue
            spec = find_spec(fullname, path, target)
            if spec is not None:
                if spec.loader is not None and hasattr(spec.loader, "exec_module"):
                    spec.loader = _GrpcLoaderProxy(spec.loader)
                return spec
        return None


def _proxy_target(buffers: list[Any]) -> str | None:
    """The host that *buffers* ask a proxy for, if they start such a request for another host."""
    head = b""
    try:
        for buffer in buffers:
            view = memoryview(buffer)
            if view.nbytes:  # an empty view can't be cast
                head += view.cast("B")[: _REQUEST_HEAD - len(head)]
    except TypeError:
        return None  # not bytes, or not contiguous: the socket itself refuses it
    request = _PROXY_REQUEST.match(head)
    if request is None:
        return None
    if request.end() == len(head):
        return "a host too long to show"  # cut off, maybe inside a password
    # A URL can carry a user name and password: never keep them. A password that isn't encoded
    # can end the host early (``user:pw?tail@host``), so what doesn't read as a host and a
    # port is neither shown nor taken for loopback.
    user, _, target = request[1].decode("ascii", "replace").rpartition("@")
    authority = _AUTHORITY.fullmatch(target)
    if authority is None:
        return _MAYBE_PASSWORD
    bracketed, host = authority.groups()
    if bracketed is not None:
        try:
            host = str(ipaddress.IPv6Address(bracketed))
        except ValueError:
            return _MAYBE_PASSWORD
    if _is_local_host(host):
        return None
    if user and re.match(rb"\S*@", head[request.end() :]):
        return _MAYBE_PASSWORD  # ``user:p@ss?tail@host``
    return host


def install() -> None:
    """Install the guard in this process (idempotent). Fork workers inherit it, and what it
    blocks there is recorded for this process's report. Raises RuntimeError if those records
    can't be shared."""
    global _installed, _host_log, _host_flags
    if _installed:
        return
    if hasattr(os, "register_at_fork"):
        try:
            _host_log, _host_flags = _shared_log()
        except OSError as exc:
            raise RuntimeError("couldn't record blocked connections in fork workers") from exc
        os.register_at_fork(after_in_child=_after_fork)
    _installed = True
    real_getaddrinfo = socket.getaddrinfo
    real_connect = socket.socket.connect
    real_connect_ex = socket.socket.connect_ex
    real_send = socket.socket.send
    real_sendall = socket.socket.sendall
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

    def _check_data(sock: socket.socket, buffers: list[Any]) -> None:
        # Every send is checked, not only a connection's first: a client keeps a connection
        # to a proxy open, and asks it for another host later.
        if sock.type != socket.SOCK_STREAM:
            return
        target = _proxy_target(buffers)
        if target is not None:
            _record(target)
            # httpcore reads the reply even after a failed send: end that wait too.
            with contextlib.suppress(OSError):
                sock.shutdown(socket.SHUT_RDWR)
            raise NetworkBlocked(
                f"agentprobe sweep runs offline: request to {target} through a proxy blocked"
            )

    def connect(self: socket.socket, address: Any) -> None:
        _check(self, address)
        real_connect(self, address)

    def connect_ex(self: socket.socket, address: Any) -> int:
        _check(self, address)
        return real_connect_ex(self, address)

    def send(self: socket.socket, data: Any, *args: Any) -> int:
        _check_data(self, [data])
        return real_send(self, data, *args)

    def sendall(self: socket.socket, data: Any, *args: Any) -> None:
        _check_data(self, [data])
        real_sendall(self, data, *args)

    def sendto(self: socket.socket, data: Any, *args: Any) -> int:
        # sendto(data, address) or sendto(data, flags, address)
        if args:
            _check(self, args[-1])
        _check_data(self, [data])
        return real_sendto(self, data, *args)

    def sendmsg(self: socket.socket, buffers: Any, *args: Any, **kwargs: Any) -> int:
        # sendmsg(buffers[, ancdata[, flags[, address]]])
        address = kwargs.get("address", args[2] if len(args) > 2 else None)
        if address is not None:
            _check(self, address)
        buffers = list(buffers)  # asyncio passes an iterator
        _check_data(self, buffers)
        assert real_sendmsg is not None
        return real_sendmsg(self, buffers, *args, **kwargs)  # type: ignore[no-any-return]

    socket.getaddrinfo = getaddrinfo
    # No proxy, from the environment or (macOS, Windows) the system settings urllib and
    # requests read: a local proxy is loopback, so it would carry requests out unseen.
    import urllib.request

    urllib.request.getproxies = lambda: {}
    socket.socket.connect = connect  # type: ignore[assignment,method-assign]
    socket.socket.connect_ex = connect_ex  # type: ignore[assignment,method-assign]
    socket.socket.send = send  # type: ignore[assignment,method-assign]
    socket.socket.sendall = sendall  # type: ignore[assignment,method-assign]
    socket.socket.sendto = sendto  # type: ignore[assignment,method-assign]
    if real_sendmsg is not None:
        socket.socket.sendmsg = sendmsg  # type: ignore[assignment,method-assign]
    for mod_name in ("grpc", "grpc.aio"):
        mod = sys.modules.get(mod_name)
        if mod is not None:
            _patch_grpc_module(mod)
    sys.meta_path.insert(0, _GrpcMetaPathFinder())
