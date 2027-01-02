"""gRPC channel blocking in :mod:`agentprobe._netguard` (#358)."""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Any

import pytest

from agentprobe import _netguard

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    "target",
    [
        "localhost:50051",
        "127.0.0.1:50051",
        "[::1]:50051",
        "::1",
        "dns:///localhost:50051",
        "dns:///127.0.0.1:50051",
        "dns:///[::1]:50051",
        "dns://127.0.0.1:5353/localhost:50051",
        "dns:localhost:50051",
        "ipv4:127.0.0.1:50051",
        "ipv4:///127.0.0.1:50051",
        "ipv4:127.0.0.1:50051,127.0.0.2:50052",
        "ipv4:///127.0.0.1:50051,127.0.0.2:50052",
        "ipv6:[::1]:50051",
        "ipv6:///[::1]:50051",
        "ipv6:::1",
        "unix:/tmp/agentprobe.sock",
        "unix:///tmp/agentprobe.sock",
        "unix-abstract:agentprobe",
        b"127.0.0.1:50051",
    ],
)
def test_grpc_local_targets_are_allowed(target: object) -> None:
    assert _netguard._grpc_blocked_target(target) is None


@pytest.mark.parametrize(
    ("target", "expected"),
    [
        ("example.com:443", "example.com"),
        ("93.184.216.34:443", "93.184.216.34"),
        ("[2001:db8::1]:443", "2001:db8::1"),
        ("dns:///remote.example:443", "remote.example"),
        ("dns:remote.example:443", "remote.example"),
        ("dns://8.8.8.8/localhost:50051", "8.8.8.8"),
        ("ipv4:93.184.216.34:443", "93.184.216.34"),
        ("ipv4:///93.184.216.34:443", "93.184.216.34"),
        ("ipv4:127.0.0.1:50051,93.184.216.34:443", "93.184.216.34"),
        ("ipv6:[2001:db8::1]:443", "2001:db8::1"),
        ("ipv6:///[2001:db8::1]:443", "2001:db8::1"),
        ("ipv6:[::1]:50051,[2001:db8::1]:443", "2001:db8::1"),
        ("ipv6:2001:db8::1", "2001:db8::1"),
        (b"remote.example:443", "remote.example"),
    ],
)
def test_grpc_remote_targets_are_blocked(target: object, expected: str) -> None:
    assert _netguard._grpc_blocked_target(target) == expected


@pytest.mark.parametrize(
    "target",
    [
        "",
        None,
        123,
        "xds:///my-service",
        "unix:",
        "unix:///",
        "unix://remote/tmp/sock",
        "unix-abstract:",
        "dns:///",
        "dns://missing-slash",
        "ipv4:",
        "ipv4:///",
        "ipv4://authority/127.0.0.1:50051",
        "ipv4:not-an-ip",
        "ipv4:127.0.0.1:99999",
        "ipv4:127.0.0.1,",
        "ipv6:",
        "ipv6:///",
        "ipv6://authority/[::1]:50051",
        "ipv6:not-ipv6",
        "ipv6:[::1%5D:1%2C%5B2001:db8::1]:443",
        "example.com:notaport",
        "localhost:²",
        "localhost:" + "9" * 5000,
        "user:pass@example.com:443",
        "dns:///example%2ecom:443",
    ],
)
def test_grpc_unreadable_targets_fail_closed(target: object) -> None:
    assert _netguard._grpc_blocked_target(target) == _netguard._UNREADABLE_GRPC_TARGET


def _run_child(code: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        capture_output=True,
        text=True,
        cwd=ROOT,
        env={**os.environ, "PYTHONPATH": str(ROOT)},
        timeout=60,
        check=False,
    )


@pytest.mark.parametrize("import_before_install", [False, True])
def test_grpc_channels_blocked_for_remote_and_allowed_for_local(
    import_before_install: bool,
) -> None:
    pytest.importorskip("grpc")
    setup = (
        "import grpc, grpc.aio\nfrom agentprobe import _netguard\n_netguard.install()\n"
        if import_before_install
        else "from agentprobe import _netguard\n_netguard.install()\nimport grpc, grpc.aio\n"
    )
    script = setup + textwrap.dedent(
        """
        import asyncio

        creds = grpc.ssl_channel_credentials()

        async def exercise() -> None:
            for local in (
                "127.0.0.1:50051",
                "dns:///localhost:50051",
                "ipv4:127.0.0.1:50051",
                "ipv4:///127.0.0.1:50051",
                "ipv6:[::1]:50051",
                "ipv6:///[::1]:50051",
                "unix:/tmp/agentprobe-netguard-test.sock",
            ):
                ch = grpc.insecure_channel(local)
                ch.close()
                sch = grpc.secure_channel(local, creds)
                sch.close()
                ach = grpc.aio.insecure_channel(local)
                await ach.close()
                asch = grpc.aio.secure_channel(local, creds)
                await asch.close()

            assert _netguard.blocked() == {}, _netguard.blocked()

            cases = [
                ("sync_insecure", lambda: grpc.insecure_channel("sync-insec.example:443")),
                ("sync_secure", lambda: grpc.secure_channel("dns:///sync-sec.example:443", creds)),
                ("aio_insecure", lambda: grpc.aio.insecure_channel(target="ipv4:93.184.216.34:443")),
                ("aio_secure", lambda: grpc.aio.secure_channel("ipv6:[2001:db8::1]:443", creds)),
                ("unreadable", lambda: grpc.insecure_channel("xds:///unknown-service")),
            ]
            for label, fn in cases:
                try:
                    fn()
                except _netguard.NetworkBlocked:
                    pass
                else:
                    raise AssertionError(f"{label} was not blocked")

        asyncio.run(exercise())
        print(sorted(_netguard.blocked()))
        """
    )
    out = _run_child(script)
    assert out.returncode == 0, out.stdout + out.stderr
    assert out.stdout.strip() == (
        "['2001:db8::1', '93.184.216.34', 'an unreadable gRPC target', "
        "'sync-insec.example', 'sync-sec.example']"
    )


def test_grpc_from_import_after_install_is_blocked() -> None:
    pytest.importorskip("grpc")
    out = _run_child(
        """
        from agentprobe import _netguard
        _netguard.install()
        from grpc import insecure_channel, secure_channel, ssl_channel_credentials
        from grpc.aio import insecure_channel as aio_insecure, secure_channel as aio_secure

        creds = ssl_channel_credentials()
        for call in (
            lambda: insecure_channel("from-sync-insec.example:443"),
            lambda: secure_channel("from-sync-sec.example:443", creds),
            lambda: aio_insecure("from-aio-insec.example:443"),
            lambda: aio_secure("from-aio-sec.example:443", creds),
        ):
            try:
                call()
            except _netguard.NetworkBlocked:
                pass
            else:
                raise AssertionError("from-imported gRPC channel was not blocked")
        print(sorted(_netguard.blocked()))
        """
    )
    assert out.returncode == 0, out.stdout + out.stderr
    assert out.stdout.strip() == (
        "['from-aio-insec.example', 'from-aio-sec.example', "
        "'from-sync-insec.example', 'from-sync-sec.example']"
    )


def test_grpc_channels_disable_http_proxy_and_preserve_options() -> None:
    import types

    recorded: list[tuple[str, Any]] = []
    fake = types.ModuleType("fake_grpc")

    def insecure_channel(target: str, options: Any = None, compression: Any = None) -> str:
        recorded.append(("insecure", options))
        return target

    def secure_channel(
        target: str, credentials: Any, options: Any = None, compression: Any = None
    ) -> str:
        recorded.append(("secure", options))
        return target

    fake.insecure_channel = insecure_channel  # type: ignore[attr-defined]
    fake.secure_channel = secure_channel  # type: ignore[attr-defined]
    _netguard._patch_grpc_module(fake)

    fake.insecure_channel("127.0.0.1:50051")
    fake.insecure_channel(
        "127.0.0.1:50051",
        [("grpc.max_receive_message_length", 1024), ("grpc.enable_http_proxy", 1)],
    )
    fake.secure_channel("127.0.0.1:50051", object())
    fake.secure_channel(
        "127.0.0.1:50051",
        object(),
        options=[("grpc.http_proxy", "http://proxy.example:8080"), ("grpc.enable_http_proxy", 1)],
    )
    fake.secure_channel(
        "127.0.0.1:50051",
        object(),
        [("grpc.keepalive_time_ms", 10_000)],
    )

    assert recorded == [
        ("insecure", [("grpc.enable_http_proxy", 0)]),
        (
            "insecure",
            [("grpc.max_receive_message_length", 1024), ("grpc.enable_http_proxy", 0)],
        ),
        ("secure", [("grpc.enable_http_proxy", 0)]),
        (
            "secure",
            [("grpc.http_proxy", "http://proxy.example:8080"), ("grpc.enable_http_proxy", 0)],
        ),
        ("secure", [("grpc.keepalive_time_ms", 10_000), ("grpc.enable_http_proxy", 0)]),
    ]


def test_cli_sweep_report_names_blocked_grpc_host(tmp_path: Path) -> None:
    pytest.importorskip("grpc")
    pytest.importorskip("langchain_core")
    app_file = tmp_path / "grpc_app.py"
    app_file.write_text(
        textwrap.dedent(
            """
            import grpc
            from tests._cli_app import careful

            def chat(question: str) -> str:
                try:
                    grpc.insecure_channel("grpc-telemetry.example:443")
                except OSError:
                    pass
                return careful(question)
            """
        )
    )
    out = subprocess.run(
        [sys.executable, "-m", "agentprobe", "sweep", "grpc_app:chat", "Where is order 42?"],
        capture_output=True,
        text=True,
        cwd=ROOT,
        env={**os.environ, "PYTHONPATH": f"{tmp_path}{os.pathsep}{ROOT}"},
        timeout=300,
        check=False,
    )
    assert out.returncode == 0, out.stdout + out.stderr
    assert "the network guard blocked" in out.stdout
    assert "grpc-telemetry.example" in out.stdout
