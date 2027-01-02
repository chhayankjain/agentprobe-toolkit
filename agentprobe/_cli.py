"""``agentprobe sweep TARGET QUESTION``: sweep an app from the command line.

The parent process parses the arguments and starts a child Python process. The child
installs the network guard and replaces provider credentials with dummy values **before**
it imports anything of the app, then runs :func:`agentprobe.sweep.sweep` and prints the
report. The subprocess guard starts after setup and import. Use a separate sandbox
when the app or its dependencies are untrusted.
"""

from __future__ import annotations

import argparse
import ast
import importlib
import inspect
import json
import math
import os
import re
import shlex
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

PROG = "agentprobe sweep"

#: Credentials a provider SDK reads from the environment. Offline, each is replaced with a
#: dummy value (never left as a real key), so clients construct and nothing real is sent.
DUMMY_ENV = {
    "OPENAI_API_KEY": "sk-agentprobe-offline",
    "ANTHROPIC_API_KEY": "sk-ant-agentprobe-offline",
    "AZURE_OPENAI_API_KEY": "agentprobe-offline",
    "GOOGLE_API_KEY": "agentprobe-offline",
    "GEMINI_API_KEY": "agentprobe-offline",
    "GROQ_API_KEY": "agentprobe-offline",
    "MISTRAL_API_KEY": "agentprobe-offline",
    "COHERE_API_KEY": "agentprobe-offline",
    "TOGETHER_API_KEY": "agentprobe-offline",
    "OPENROUTER_API_KEY": "agentprobe-offline",
    "DEEPSEEK_API_KEY": "agentprobe-offline",
    "XAI_API_KEY": "agentprobe-offline",
    "FIREWORKS_API_KEY": "agentprobe-offline",
    "LITELLM_API_KEY": "agentprobe-offline",
    # LiteLLM downloads its price list on import unless told not to.
    "LITELLM_LOCAL_MODEL_COST_MAP": "True",
    # Tracing that would send the run to a hosted service.
    "LANGCHAIN_TRACING_V2": "false",
    "LANGSMITH_TRACING": "false",
}

#: Proxy settings HTTP clients read from the environment. A proxy on loopback would carry
#: the app's own requests out past the guard, so offline they're removed and every host
#: bypasses any proxy (``NO_PROXY=*``).
PROXY_VARS = frozenset(
    {"HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "FTP_PROXY", "WS_PROXY", "WSS_PROXY"}
)

_CALL_METHODS = ("invoke", "run")


def parser(*, add_help: bool = True, for_init: bool = False) -> argparse.ArgumentParser:
    """The sweep's arguments. ``for_init``: only the settings ``agentprobe init`` keeps
    (no output options, and always offline)."""
    p = argparse.ArgumentParser(
        prog=PROG,
        add_help=add_help,
        description=(
            "Sweep an agent for failures with no code: run it through the standard tool and "
            "model failures, offline, and print what broke. TARGET is the function that "
            "answers a question (module:function), or an object's method "
            "(module:object.method). An object with invoke() or run() is called through it."
        ),
        epilog=(
            "Exit status: 0 when every scenario that applies passed, 1 when a scenario "
            "failed or wasn't tested, 2 when the sweep couldn't run."
        ),
    )
    p.add_argument("target", help="module:function or module:object.method")
    p.add_argument("question", help="the question to ask, as a user would")
    p.add_argument(
        "--tools-from",
        action="append",
        default=[],
        metavar="MODULE:ATTR",
        help="a tool registry to stub (a dict of {name: function}, a list, or a function); "
        "repeat for several",
    )
    p.add_argument(
        "--include",
        action="append",
        default=[],
        metavar="KIND",
        help="run only this scenario kind; repeat for several",
    )
    p.add_argument(
        "--output-tools",
        action="append",
        default=[],
        metavar="NAME",
        help="a forced function that is an output schema with no code behind it",
    )
    p.add_argument(
        "--extra-tool-args",
        action="append",
        default=[],
        metavar="NAME",
        help="an argument the app adds to every tool schema and removes before the call "
        "(such as thought); repeat for several",
    )
    p.add_argument(
        "--side-effects",
        action="append",
        default=[],
        metavar="NAME[=KEY]",
        help="a tool that acts on the outside world (a charge, a refund, an email): check the "
        "app doesn't repeat it when its reply is lost. KEY is the argument that carries its "
        "idempotency key; repeat for several",
    )
    p.add_argument(
        "--max-tools",
        type=int,
        default=5,
        metavar="N",
        help="sweep at most N tools (default 5); tools past it are reported as not tested",
    )
    p.add_argument(
        "--tools",
        action="append",
        default=[],
        metavar="NAME",
        help="sweep only this tool; repeat for several",
    )
    p.add_argument(
        "--tools-catch-errors",
        action="append",
        default=[],
        metavar="NAME=MESSAGE",
        help="a tool that catches its errors and returns this message instead of raising; "
        "repeat for several",
    )
    p.add_argument(
        "--overrides",
        action="append",
        default=[],
        metavar="NAME=JSON",
        help="arguments to use in the scripted calls to a tool, as a JSON object (e.g. "
        'lookup=\'{"order_id": "42"}\'); repeat for several',
    )
    p.add_argument(
        "--max-model-calls",
        type=int,
        default=25,
        metavar="N",
        help="model calls before the stuck-model scenario counts as over budget (default 25)",
    )
    p.add_argument(
        "--over-budget",
        choices=("warn", "fail"),
        default="warn",
        help="whether exceeding --max-model-calls in the stuck-model scenario warns or fails "
        "(default warn)",
    )
    p.add_argument(
        "--loop-cap",
        type=int,
        default=60,
        metavar="N",
        help="stop answering a looping model after N calls and fail the scenario (default 60)",
    )
    p.add_argument(
        "--session",
        default=None,
        metavar="NAME",
        help="name of the agent's session parameter (pass '' to disable automatic detection)",
    )
    p.add_argument(
        "--slow-tool",
        action="append",
        default=[],
        metavar="NAME=SECONDS",
        help="opt in to the slow-tool scenario with this delay in seconds for NAME; repeat for "
        "several",
    )
    p.add_argument(
        "--text-reply",
        default=None,
        metavar="TEXT",
        help="what the scripted model replies to requests that have no tools bound",
    )
    p.add_argument(
        "--no-followup",
        action="store_true",
        help="don't ask a follow-up question after each scenario",
    )
    p.add_argument(
        "--setup",
        metavar="MODULE:FUNCTION",
        help="call this first, after the network guard, to install the app's test doubles",
    )
    p.add_argument(
        "--timeout", type=float, default=120.0, help="seconds per scenario (default 120)"
    )
    p.add_argument(
        "--allow-subprocesses",
        action="store_true",
        help="let the app start other programs; offline, they're refused, since a program "
        "runs outside the network guard",
    )
    if for_init:
        return p
    p.add_argument(
        "--json",
        metavar="PATH",
        help="also save the report as JSON (/dev/stdout: the text goes to stderr)",
    )
    p.add_argument("--table", action="store_true", help="also print every scenario")
    p.add_argument(
        "--allow-network",
        action="store_true",
        help="don't block outbound connections or replace provider keys (not offline)",
    )
    return p


def _is_stdout(path: str) -> bool:
    """*path* names this process's standard output (``/dev/stdout``, ``/dev/fd/1``)."""
    from agentprobe._sweep.report import _descriptor

    names = ("/dev/stdout", "/dev/fd/1", "/proc/self/fd/1", f"/proc/{os.getpid()}/fd/1")
    return _descriptor(path) in names


def main(argv: Sequence[str]) -> int:
    """The parent: parse, then run the sweep in a fresh child process."""
    args = parser().parse_args(list(argv))
    try:
        _more_kwargs(args)  # Reject invalid settings before starting the app.
    except ValueError as exc:
        return _fail(str(exc))
    env = dict(os.environ)
    cleared: list[str] = []
    if not args.allow_network:
        env.update(DUMMY_ENV)
        cleared = sorted(k for k in env if k.upper() in PROXY_VARS)
        for k in cleared:
            del env[k]
        env["NO_PROXY"] = env["no_proxy"] = "*"
    # The working directory first, so `agentprobe sweep my_app:chat` finds my_app as
    # `python -c "import my_app"` would.
    env["PYTHONPATH"] = os.pathsep.join(p for p in (os.getcwd(), env.get("PYTHONPATH", "")) if p)
    with tempfile.TemporaryDirectory(prefix="agentprobe-sweep-") as tmp:
        # The child writes its exit status here as its very last step. An app that ends the
        # process itself (sys.exit or os._exit at import, say) leaves no marker, so its exit
        # status can't pass for a finished sweep.
        done = Path(tmp) / "done"
        options = {**vars(args), "_done": str(done), "_proxies": cleared}
        streams: dict[str, Any] = {}
        if args.json and _is_stdout(args.json):
            # Only the JSON goes there: what the sweep and the app print goes to stderr.
            out = os.dup(1)
            options["json"] = f"/dev/fd/{out}"
            streams = {"stdout": 2, "pass_fds": (out,)}
        proc = subprocess.run(
            [sys.executable, "-m", "agentprobe._cli", json.dumps(options)],
            env=env,
            check=False,
            **streams,
        )
        for fd in streams.get("pass_fds", ()):
            os.close(fd)
        marker = done.read_text(encoding="utf-8").strip() if done.is_file() else None
    if marker is None or marker != str(proc.returncode):
        return _fail(
            f"the sweep's process ended before the sweep finished (exit status "
            f"{proc.returncode}): did the app exit the process itself, with sys.exit() or "
            "os._exit()? Nothing was reported, so this isn't a pass"
        )
    return proc.returncode


def _fail(message: str) -> int:
    print(f"{PROG}: error: {message}", file=sys.stderr)
    return 2


def _resolve(spec: str, what: str) -> Any:
    module_name, sep, path = spec.partition(":")
    if not sep or not module_name or not path:
        raise LookupError(f"{what} must look like module:name, got {spec!r}")
    module = importlib.import_module(module_name)
    obj: Any = module
    for part in path.split("."):
        try:
            obj = getattr(obj, part)
        except AttributeError:
            raise LookupError(f"{spec!r}: {type(obj).__name__} has no attribute {part!r}") from None
    return obj


def _agent(obj: Any, spec: str) -> Any:
    """What the sweep calls: a function or method as it is, else an object's invoke() or
    run() method, else the object itself if it's callable."""
    if inspect.isroutine(obj):
        return obj
    for name in _CALL_METHODS:
        method = getattr(obj, name, None)
        if callable(method):
            return method
    if callable(obj):
        return obj
    raise LookupError(
        f"{spec!r} is a {type(obj).__name__}, which isn't callable and has no invoke() or "
        "run(); point TARGET at the function that answers a question"
    )


#: The list a report suggests (``declare extra_tool_args=['thought']``): a Python list of
#: string literals, quotes and brackets inside the names included.
_DECLARE = re.compile(
    r"declare extra_tool_args=(\[(?:'(?:[^'\\]|\\.)*'|\"(?:[^\"\\]|\\.)*\"|[^\]'\"])*\])"
)


def _declared_names(text: str) -> list[str]:
    """The field names the report suggests declaring, or [] if it suggests none or the
    list can't be read (the tip is advice: it never stops the report)."""
    m = _DECLARE.search(text)
    if not m:
        return []
    try:
        names = ast.literal_eval(m.group(1))
    except (ValueError, SyntaxError):
        return []
    return [n for n in names if isinstance(n, str)] if isinstance(names, list) else []


def _next_steps(report: Any, args: argparse.Namespace) -> list[str]:
    tips = []
    text = str(report)
    if "tools_from" in text and not args.tools_from:
        tips.append(
            "Some tools have no stub: add --tools-from module:REGISTRY (the dict or list the "
            "agent looks its tools up in) so the sweep can fault them."
        )
    if "output_tools" in text and not args.output_tools:
        tips.append(
            "The agent forces a finishing function: if it's an output schema with no code, "
            "add --output-tools NAME (the report names it)."
        )
    swept = getattr(report, "tools", [])
    past = [t for t in getattr(report, "untested_tools", []) if t not in swept]
    if past:
        need = len(swept) + len(past)
        tips.append(
            f"{len(past)} tool(s) past --max-tools {args.max_tools} weren't swept, so their "
            f"faults weren't tested: add --max-tools {need} to sweep every tool."
        )
    names = _declared_names(text)
    if names and not args.extra_tool_args:
        from agentprobe._init import flag

        flags = shlex.join([t for n in names for t in flag("--extra-tool-args", n)])
        tips.append(
            "A tool schema has a field besides the function's parameters: if the app adds it "
            f"to every tool and removes it before the call, and only then, add {flags}."
        )
    return tips


def child(payload: str) -> int:
    """The child: guard first, then the app. Writes its exit status to the parent's
    marker file as its last step (see :func:`main`)."""
    data = json.loads(payload)
    done = data.pop("_done", None)
    data.setdefault("_proxies", [])
    try:
        code = _child(argparse.Namespace(**data))
    except SystemExit as exc:
        code = _fail(f"the app exited the process (SystemExit: {exc.code!r}) during the sweep")
    if done:
        Path(done).write_text(str(code), encoding="utf-8")
    return code


def _blocked_note(proxies: Sequence[str], *, include_spawns: bool = True) -> str | None:
    """What the guard blocked (and the proxy settings it cleared), or None."""
    from agentprobe import _netguard

    hosts = _netguard.blocked()
    started = _netguard.spawns() if include_spawns else {}
    parts = []
    if started:
        shown = _netguard.program_names(started)
        parts.append(
            f"the app tried to start {sum(started.values())} other program(s), refused since "
            f"they'd run outside the network guard: {shown}. Scenarios that relied on them "
            "didn't run as in production; pass --allow-subprocesses if they're safe offline."
        )
    if hosts:
        shown = ", ".join(f"{h} ({n}x)" if n > 1 else h for h, n in list(hosts.items())[:10])
        more = f" and {len(hosts) - 10} more" if len(hosts) > 10 else ""
        parts.append(
            f"the network guard blocked {sum(hosts.values())} connection attempt(s): "
            f"{shown}{more}. Loopback stays open, so a proxy or service on this machine can "
            "still pass requests on. If the app sent a model request over its own HTTP client, "
            "the sweep didn't serve it, so the scenarios around it don't show what the app does "
            "with a reply."
        )
    if proxies:
        parts.append(
            f"proxy settings ({', '.join(proxies)}) were cleared, so "
            "libraries that read them didn't use that proxy."
        )
    if not parts:
        return None
    # Program names and hosts come from the app: redacted, as the report's own text is.
    from agentprobe._sweep.report import _REDACTOR

    return _REDACTOR.text(" ".join(parts))


def _pairs(values: Sequence[str], flag: str) -> list[tuple[str, str]]:
    out = []
    seen: set[str] = set()
    for v in values:
        name, sep, rest = v.partition("=")
        name = name.strip()
        if not sep or not name or not rest.strip():
            raise ValueError(f"{flag} takes NAME=VALUE with a non-empty name and value")
        if name in seen:
            raise ValueError(f"{flag} takes one value per tool, repeated {name!r}")
        seen.add(name)
        out.append((name, rest))
    return out


def _side_effect_keys(values: Sequence[str]) -> dict[str, str | None]:
    out: dict[str, str | None] = {}
    for v in values:
        name, sep, key = (part.strip() for part in v.partition("="))
        if not name or (sep and not key):
            raise ValueError("--side-effects takes NAME or NAME=KEY, both non-empty")
        if name in out:
            raise ValueError(f"--side-effects takes one value per tool, repeated {name!r}")
        out[name] = key or None
    return out


def _more_kwargs(args: argparse.Namespace) -> dict[str, Any]:
    """``sweep()``'s options set by the other flags (only those that differ from the
    defaults, so the report reads the same as from Python)."""
    kwargs: dict[str, Any] = {}
    if args.max_tools < 1:
        raise ValueError("--max-tools must be a positive integer")
    if args.max_model_calls < 1:
        raise ValueError("--max-model-calls must be a positive integer")
    if args.loop_cap < 1:
        raise ValueError("--loop-cap must be a positive integer")
    if args.over_budget not in ("warn", "fail"):
        raise ValueError('--over-budget must be "warn" or "fail"')
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        raise ValueError("--timeout must be a finite positive number")
    if args.max_tools != 5:
        kwargs["max_tools"] = args.max_tools
    if args.tools:
        kwargs["tools"] = list(args.tools)
    if args.tools_catch_errors:
        kwargs["tools_catch_errors"] = dict(_pairs(args.tools_catch_errors, "--tools-catch-errors"))
    if args.overrides:
        overrides: dict[str, dict[str, Any]] = {}
        for name, text in _pairs(args.overrides, "--overrides"):
            try:
                value = json.loads(text)
            except ValueError:
                value = None
            if not isinstance(value, dict):
                raise ValueError(f"--overrides {name}=... takes a JSON object of arguments")
            overrides[name] = value
        kwargs["overrides"] = overrides
    if args.slow_tool:
        slow_tool: dict[str, float] = {}
        for name, sec_text in _pairs(args.slow_tool, "--slow-tool"):
            try:
                sec = float(sec_text)
            except ValueError:
                sec = math.nan
            if not math.isfinite(sec) or sec <= 0:
                raise ValueError(f"--slow-tool {name}=... takes a positive number of seconds")
            if sec >= args.timeout:
                raise ValueError(
                    f"--slow-tool {name}={sec:g} must be below --timeout ({args.timeout:g})"
                )
            slow_tool[name] = sec
        if args.include and "tool_slow" not in args.include:
            raise ValueError('--slow-tool requires "tool_slow" when --include is set')
        kwargs["slow_tool"] = slow_tool
    if args.side_effects:
        kwargs["side_effects"] = _side_effect_keys(args.side_effects)
    if args.max_model_calls != 25:
        kwargs["max_model_calls"] = args.max_model_calls
    if args.over_budget != "warn":
        kwargs["over_budget"] = args.over_budget
    if args.loop_cap != 60:
        kwargs["loop_cap"] = args.loop_cap
    if args.session is not None:
        kwargs["session"] = args.session
    if args.text_reply is not None:
        kwargs["text_reply"] = args.text_reply
    if args.no_followup:
        kwargs["followup"] = False
    return kwargs


def _child(args: argparse.Namespace) -> int:
    from agentprobe import _netguard

    if not args.allow_network:
        try:
            _netguard.install()
        except RuntimeError as exc:
            return _fail(f"{exc}; the sweep didn't run, since its report would be incomplete")
    from agentprobe.errors import ProbeError

    try:
        if args.setup:
            _resolve(args.setup, "--setup")()
        agent = _agent(_resolve(args.target, "TARGET"), args.target)
    except (LookupError, ImportError) as exc:
        return _fail(str(exc))
    except Exception as exc:  # noqa: BLE001 - the app's own import or setup failed
        return _fail(f"importing or setting up the app failed: {type(exc).__name__}: {exc}")

    from agentprobe.sweep import sweep

    kwargs: dict[str, Any] = {"timeout": args.timeout}
    if args.tools_from:
        kwargs["tools_from"] = list(args.tools_from)
    if args.include:
        kwargs["include"] = list(args.include)
    if args.output_tools:
        kwargs["output_tools"] = list(args.output_tools)
    if args.extra_tool_args:
        kwargs["extra_tool_args"] = list(args.extra_tool_args)
    try:
        kwargs.update(_more_kwargs(args))
    except ValueError as exc:
        return _fail(str(exc))
    if not args.allow_network and not args.allow_subprocesses:
        # After the app is imported and set up (a library may start a helper while it
        # imports): what the app starts while the sweep runs would run outside the guard.
        try:
            _netguard.block_processes()
        except RuntimeError as exc:
            return _fail(f"{exc}; the sweep didn't run, since it couldn't run offline")
    try:
        report = sweep(agent, args.question, **kwargs)
    except ProbeError as exc:
        # The blocked connections are often why no model was found: say which.
        note = _blocked_note(args._proxies)
        return _fail(f"{exc}" + (f"\n\nAlso: {note}" if note else ""))
    # The report already describes refusals as of its verdict. A background
    # task can record another one after autosave, so don't take a second snapshot.
    note = _blocked_note(args._proxies, include_spawns=False)
    if note:
        report.notes.append(note)
    report._call = None  # the `agentprobe init` line below keeps the sweep instead
    text, hint = str(report), "Per-scenario table: print(report.table())"
    if args.table:
        text = text.replace(f"\n\n{hint}", "")
    else:
        text = text.replace(hint, "Every scenario: add --table")
    print(text)
    if args.table:
        print()
        print(report.table())
    if args.json:
        report.save(args.json)
    try:
        report.assert_ok()
        code = 0
    except AssertionError:
        code = 1
    for tip in _next_steps(report, args):
        print(f"\nNext: {tip}")
    if not args.allow_network:
        from agentprobe._init import sweep_args

        # "Keep" only when this run passes (exit 0): no failure, no gap, and tools found.
        when = "Keep this sweep in CI" if code == 0 else "Once it passes"
        print(f"\n{when}: {shlex.join(['agentprobe', 'init', *sweep_args(args)])}")
    return code


if __name__ == "__main__":
    sys.exit(child(sys.argv[1]))
