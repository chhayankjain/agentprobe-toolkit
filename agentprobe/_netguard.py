"""The network guard ``agentprobe sweep`` installs before it imports the app.

Loopback stays open (local services the app talks to, AgentProbe's own scripted server);
everything else fails closed: a name lookup for another host raises ``socket.gaierror``, and
a connection or a datagram (``sendto``/``sendmsg``) to a non-loopback address raises
:class:`NetworkBlocked`. Every blocked
attempt is recorded, so the report can list it even when the app caught the exception.
"""

from __future__ import annotations

import ipaddress
import socket
import threading
from collections import Counter
from typing import Any

_LOCAL_NAMES = frozenset({"localhost", "localhost.localdomain", "ip6-localhost", "ip6-loopback"})


class NetworkBlocked(ConnectionRefusedError):
    """A connection ``agentprobe sweep`` blocked: the sweep runs offline."""


_lock = threading.Lock()
_blocked: Counter[str] = Counter()
_installed = False


def blocked() -> dict[str, int]:
    """Each blocked host (or address) and how many times it was tried, in first-seen order."""
    with _lock:
        return dict(_blocked)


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
