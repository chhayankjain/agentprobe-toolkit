"""``agentprobe init TARGET QUESTION``: keep a sweep in CI.

Writes two files from the same settings ``agentprobe sweep`` took:

- a pytest file that runs exactly that command, so a local ``pytest`` and CI see the same
  result as the command line;
- a GitHub Actions workflow of its own, apart from the project's main CI, with read-only
  permissions and actions pinned by commit SHA. It runs that test with AgentProbe's Action,
  which fails a pull request only on failures its base branch doesn't have. With
  ``--no-action`` it runs the command itself, with AgentProbe installed as one hash-pinned
  wheel with no dependencies.
"""

from __future__ import annotations

import argparse
import errno
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from collections.abc import Sequence
from pathlib import Path

PROG = "agentprobe init"

#: The actions the workflow uses, pinned by commit SHA (the same pins as AgentProbe's own CI).
CHECKOUT = "actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1  # v7.0.1"
SETUP_PYTHON = "actions/setup-python@6d4fd22b20465ccc0f7354476588e8df7c9ca0e0  # v7.1.0"

#: AgentProbe's own Action (action.yml in this repository).
ACTION = "chhayankjain/agentprobe-toolkit"

TEST_PATH = "tests/test_agentprobe_sweep.py"
WORKFLOW_PATH = ".github/workflows/agentprobe.yml"


def parser() -> argparse.ArgumentParser:
    from agentprobe._cli import parser as sweep_parser

    p = argparse.ArgumentParser(
        prog=PROG,
        parents=[sweep_parser(add_help=False, for_init=True)],
        description=(
            "Keep a sweep in CI: write a pytest file that runs `agentprobe sweep` with these "
            "settings, and a separate read-only GitHub Actions workflow that runs it. Run "
            "`agentprobe sweep` with the same arguments first, to see what it reports."
        ),
    )
    p.add_argument(
        "--install",
        metavar="COMMAND",
        help="the workflow's command to install the project (default: from requirements.txt "
        "or pyproject.toml)",
    )
    p.add_argument("--python", default="3.12", help="the workflow's Python version")
    p.add_argument(
        "--branch",
        help="the branch whose pushes run the workflow (default: the repository's default "
        "branch, from git; main if git doesn't say)",
    )
    p.add_argument(
        "--no-action",
        action="store_true",
        help="write a workflow without AgentProbe's GitHub Action (where only approved actions "
        "may run, say): it installs AgentProbe's wheel by its hash and fails on any failure, "
        "also one the base branch already has",
    )
    p.add_argument("--test-path", default=TEST_PATH, help=f"default: {TEST_PATH}")
    p.add_argument("--workflow-path", default=WORKFLOW_PATH, help=f"default: {WORKFLOW_PATH}")
    p.add_argument("--force", action="store_true", help="overwrite files that exist")
    return p


#: The first release with ``agentprobe sweep`` and each of its options: a workflow that
#: pins an older release can't run the command.
SINCE = {
    "sweep": (1, 12, 0),
    "--extra-tool-args": (1, 12, 0),
    "--side-effects": (1, 13, 0),
    "--session": (1, 13, 0),
    "--slow-tool": (1, 13, 0),
    "--text-reply": (1, 13, 0),
    "--loop-cap": (1, 13, 0),
    "--over-budget": (1, 13, 0),
}


def flag(name: str, value: str) -> list[str]:
    """*name* and *value* as command-line tokens. A value that starts with ``-`` is joined
    with ``=``, or the parser would read it as another option."""
    return [f"{name}={value}"] if value.startswith("-") else [name, value]


def sweep_args(args: argparse.Namespace) -> list[str]:
    """The ``agentprobe sweep`` arguments these settings stand for. If the target or the
    question starts with ``-``, they come last, after ``--``, so neither reads as an option."""
    options: list[str] = []
    for name, values in (
        ("--tools-from", args.tools_from),
        ("--include", args.include),
        ("--output-tools", args.output_tools),
        ("--extra-tool-args", args.extra_tool_args),
    ):
        for v in values:
            options += flag(name, v)
    for name, values in (
        ("--tools", args.tools),
        ("--tools-catch-errors", args.tools_catch_errors),
        ("--overrides", args.overrides),
        ("--slow-tool", args.slow_tool),
        ("--side-effects", args.side_effects),
    ):
        for v in values:
            options += flag(name, v)
    if args.max_tools != 5:
        options += ["--max-tools", str(args.max_tools)]
    if args.max_model_calls != 25:
        options += ["--max-model-calls", str(args.max_model_calls)]
    if args.over_budget != "warn":
        options += ["--over-budget", args.over_budget]
    if args.loop_cap != 60:
        options += ["--loop-cap", str(args.loop_cap)]
    if args.session is not None:
        options += flag("--session", args.session)
    if args.text_reply is not None:
        options += flag("--text-reply", args.text_reply)
    if args.no_followup:
        options.append("--no-followup")
    if args.allow_subprocesses:
        options.append("--allow-subprocesses")
    if args.setup:
        options += flag("--setup", args.setup)
    if args.timeout != 120.0:
        options += ["--timeout", str(args.timeout).removesuffix(".0")]
    positional = [args.target, args.question]
    if any(v.startswith("-") for v in positional):
        return [*options, "--", *positional]
    return [*positional, *options]


def _release(version: str) -> tuple[int, int, int] | None:
    m = re.match(r"(\d+)\.(\d+)\.(\d+)", version)
    return (int(m[1]), int(m[2]), int(m[3])) if m else None


def too_old(version: str, args: argparse.Namespace) -> str | None:
    """What the pinned *version* can't run of this command, or None."""
    have = _release(version)
    need = [SINCE["sweep"]] + ([SINCE["--extra-tool-args"]] if args.extra_tool_args else [])
    need += [SINCE["--side-effects"]] if args.side_effects else []
    if args.session is not None:
        need.append(SINCE["--session"])
    if args.slow_tool:
        need.append(SINCE["--slow-tool"])
    if args.text_reply is not None:
        need.append(SINCE["--text-reply"])
    if args.loop_cap != 60:
        need.append(SINCE["--loop-cap"])
    if args.over_budget != "warn":
        need.append(SINCE["--over-budget"])
    first = max(need)
    if have is None or have >= first:
        return None
    return (
        f"agentprobe-toolkit {version} (this install) is older than "
        f"{'.'.join(map(str, first))}, the first release whose `agentprobe sweep` takes "
        "these settings, so the workflow, which installs this version, can't run the "
        "command. Run init again with that release or later installed"
    )


def default_branch(root: Path) -> str:
    """The repository's default branch: what origin/HEAD points at, else the branch checked
    out, else ``main``."""
    for cmd in (
        ["git", "symbolic-ref", "--quiet", "--short", "refs/remotes/origin/HEAD"],
        ["git", "symbolic-ref", "--quiet", "--short", "HEAD"],
    ):
        try:
            out = subprocess.run(
                cmd, cwd=root, capture_output=True, text=True, timeout=10, check=False
            )
        except (OSError, subprocess.SubprocessError):
            continue
        name = out.stdout.strip().removeprefix("origin/")
        if out.returncode == 0 and name:
            return name
    return "main"


def _default_install(root: Path) -> str:
    if (root / "requirements.txt").is_file():
        return "pip install -r requirements.txt"
    if (root / "pyproject.toml").is_file():
        return "pip install ."
    return "pip install -r requirements.txt  # edit: how this project installs"


def wheel_hash(version: str) -> str | None:
    """The sha256 of AgentProbe's wheel for *version*, from PyPI; None if unavailable."""
    url = f"https://pypi.org/pypi/agentprobe-toolkit/{version}/json"
    try:
        with urllib.request.urlopen(url, timeout=10) as resp:  # noqa: S310 - fixed https URL
            data = json.load(resp)
    except (OSError, ValueError):
        return None
    for f in data.get("urls") or []:
        if f.get("packagetype") == "bdist_wheel":
            digest = (f.get("digests") or {}).get("sha256")
            if isinstance(digest, str) and len(digest) == 64:
                return digest
    return None


def action_commit(version: str) -> str | None:
    """The commit of *version*'s release tag, from GitHub; None if unavailable."""
    request = urllib.request.Request(
        f"https://api.github.com/repos/{ACTION}/commits/v{version}",
        headers={"Accept": "application/vnd.github.sha"},
    )
    try:
        with urllib.request.urlopen(request, timeout=10) as resp:  # noqa: S310 - fixed https URL
            sha = resp.read(100).decode("ascii").strip()
    except (OSError, ValueError):
        return None
    return sha if re.fullmatch(r"[0-9a-f]{40}", sha) else None


def _literal(text: str) -> str:
    """*text* as Python source. JSON's escapes are Python's for ASCII only: JSON writes an
    emoji as two surrogates, which Python reads as two broken characters."""
    return json.dumps(text) if text.isascii() else repr(text)


def test_file(args: argparse.Namespace) -> str:
    argv = "".join(
        f"\n            {_literal(a)}," for a in ["-m", "agentprobe", "sweep", *sweep_args(args)]
    )
    return f'''"""Written by `agentprobe init`: the app's failure sweep, kept as a test.

It runs `agentprobe sweep` with the settings below, in its own process and offline (dummy
provider keys, no network but loopback), so it reports here exactly what the command
reports. The command, to see the full report, is in the comment below.
"""

# {shlex.join(["agentprobe", "sweep", *sweep_args(args)])}

import os
import subprocess
import sys
from importlib.metadata import PackageNotFoundError, version

import pytest

try:
    version("agentprobe-toolkit")
except PackageNotFoundError:
    # The project's own CI may not install AgentProbe; its workflow
    # (.github/workflows/agentprobe.yml) runs this sweep with AgentProbe installed.
    pytest.skip("agentprobe-toolkit isn't installed here", allow_module_level=True)


def test_agentprobe_sweep():
    out = subprocess.run(
        [
            sys.executable,{argv}
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    # The report is the end of stdout; app logs can run to thousands of lines.
    output = out.stdout[-8000:] + out.stderr[-2000:]
    ran = out.returncode in (0, 1) and "AgentProbe sweep: " in out.stdout
    if not ran and os.environ.get("AGENTPROBE_REPORT_DIR"):
        # In AgentProbe's Action, a test that also fails on the base branch doesn't fail a pull
        # request. A sweep that couldn't run checked nothing, so it always does.
        pytest.exit("the sweep could not run:\\n" + output, returncode=3)
    assert ran and out.returncode == 0, output
'''


def _workflow_head(branch: str) -> str:
    return f"""name: Agent fault sweep

# Written by `agentprobe init`. Offline: AgentProbe stands in for every model and tool, with
# dummy provider keys and no network but loopback, so no key or service is used. Kept apart
# from the project's main CI so the test tool never runs with that workflow's tokens.
on:
  push:
    branches: [{json.dumps(branch)}]
  pull_request:
  workflow_dispatch:

# Read-only: this job can't push, comment or publish anything.
permissions:
  contents: read
"""


def _yaml_string(text: str) -> str:
    """*text* as a double-quoted YAML string. JSON's ``\\u`` escapes write an emoji as two
    surrogates, which YAML doesn't join, so characters stay as they are."""
    return json.dumps(text, ensure_ascii=False)


def action_workflow(
    args: argparse.Namespace,
    version: str,
    commit: str | None,
    install: str,
    test: str,
    branch: str = "main",
) -> str:
    """The workflow that runs the test file *test* with AgentProbe's Action."""
    if commit:
        pin = f"      - uses: {ACTION}@{commit}  # v{version}"
    else:
        pin = (
            "      # The release's commit couldn't be looked up: replace the tag with it before\n"
            "      # relying on this.\n"
            f"      - uses: {ACTION}@v{version}"
        )
    # The test starts the sweep in its own process and needs nothing else from the project's
    # test setup, whose plugins the install command may not install.
    tests = f"-c /dev/null --rootdir . --noconftest {shlex.quote(test)}"
    return f"""{_workflow_head(branch)}
jobs:
  sweep:
    runs-on: ubuntu-latest
    timeout-minutes: 30
    steps:
      # Actions pinned by commit SHA, so a moved tag can't change what runs.
      - uses: {CHECKOUT}
        with:
          persist-credentials: false
          # The base commit, for the comparison: in a private repository the Action can't fetch
          # it later, since the credentials aren't kept.
          fetch-depth: 0
      # On a pull request this runs the base branch's copy of the test too, and fails only on
      # scenarios that newly fail. Any failure fails on a push, in the pull request that adds
      # the test (the base branch has none yet), and in one that changes the sweep's settings
      # (it counts as a new sweep).
{pin}
        with:
          # pytest arguments: this one test, without the project's own pytest settings.
          tests: {_yaml_string(tests)}
          install: {_yaml_string(install)}
          python-version: {json.dumps(args.python)}
"""


def workflow(
    args: argparse.Namespace, version: str, digest: str | None, install: str, branch: str = "main"
) -> str:
    """The workflow without the Action (``--no-action``)."""
    command = shlex.join(sweep_args(args))
    if digest:
        pin = (
            "          # AgentProbe's core has no dependencies: one wheel, pinned by its hash.\n"
            f'          echo "agentprobe-toolkit=={version} --hash=sha256:{digest}" '
            '> "$RUNNER_TEMP/agentprobe.txt"\n'
            "          pip install --no-deps --only-binary=:all: --require-hashes "
            '-r "$RUNNER_TEMP/agentprobe.txt"'
        )
    else:
        pin = (
            "          # No hash was found on PyPI for this version: pin a released version by\n"
            "          # its hash (see the release's files on pypi.org) before relying on this.\n"
            f"          pip install --no-deps agentprobe-toolkit=={version}"
        )
    return f"""{_workflow_head(branch)}
jobs:
  sweep:
    runs-on: ubuntu-latest
    timeout-minutes: 15
    steps:
      # Actions pinned by commit SHA, so a moved tag can't change what runs.
      - uses: {CHECKOUT}
        with:
          persist-credentials: false
      - uses: {SETUP_PYTHON}
        with:
          python-version: {json.dumps(args.python)}
      - name: Install
        run: |
          {install}
{pin}
      - name: Sweep
        run: |
          python -m agentprobe sweep --json "$RUNNER_TEMP/agentprobe-sweep.json" {command}
      - name: Report on the job page
        if: always()
        run: python -m agentprobe summary "$RUNNER_TEMP/agentprobe-sweep.json" || true
"""


#: Line breaks (YAML also ends a line at U+0085, U+2028 and U+2029) and the characters a YAML
#: file can't hold: most control characters, lone surrogates, U+FFFE and U+FFFF.
_NOT_IN_YAML = re.compile(r"[\x00-\x08\n-\x1f\x7f-\x9f\u2028\u2029\ud800-\udfff\ufffe\uffff]")


def _unsafe(values: Sequence[str]) -> str | None:
    """Why these values can't go into the workflow's ``run:`` block, or None. A line break
    ends the YAML block early, and ``${{`` starts a GitHub Actions expression, which the
    runner evaluates before the shell runs (``${{ secrets.X }}`` would put a secret into
    the command line of a workflow meant to use none)."""
    for v in values:
        if "${{" in v:
            return f"{v!r} contains '${{{{', which GitHub Actions would evaluate as an expression"
        if _NOT_IN_YAML.search(v):
            return (
                f"{v!r} contains a line break or control character, which the workflow can't hold"
            )
    return None


def _shown(path: Path, root: Path) -> str:
    """*path* relative to *root* when it's inside it, else as given."""
    try:
        return str(path.relative_to(root))
    except ValueError:
        return str(path)


#: What os.link raises where the file system has no hard links (exFAT, some shares).
#: Windows gives EINVAL.
_NO_LINKS = (errno.EPERM, errno.ENOTSUP, errno.EOPNOTSUPP, errno.ENOSYS, errno.EINVAL)


def _write_pair(test: Path, source: str, workflow: Path, yaml: str, existing: set[Path]) -> None:
    """Stage both files before publishing. Roll back the first if the second fails."""
    for path in (test, workflow):
        path.parent.mkdir(parents=True, exist_ok=True)

    def publish(staged: Path, dest: Path) -> None:
        if dest in existing:
            staged.chmod(dest.stat().st_mode)
            staged.replace(dest)
        else:
            # Exclusive even if two missing names alias on a case-insensitive volume.
            try:
                os.link(staged, dest)
            except OSError as exc:
                if exc.errno not in _NO_LINKS:
                    raise
                content = staged.read_bytes()
                f = dest.open("xb")  # an existing file raises here, and is left alone
                try:
                    with f:
                        f.write(content)
                except BaseException:
                    dest.unlink()  # half-written, and it would make the next run refuse
                    raise

    with (
        tempfile.TemporaryDirectory(dir=test.parent) as first,
        tempfile.TemporaryDirectory(dir=workflow.parent) as second,
    ):
        one, two = Path(first) / "test", Path(second) / "workflow"
        one.write_text(source, encoding="utf-8")
        two.write_text(yaml, encoding="utf-8")
        backup = Path(first) / "previous"
        if test in existing:
            shutil.copy2(test, backup)
        publish(one, test)
        try:
            publish(two, workflow)
        except OSError:
            if test in existing:
                backup.replace(test)
            else:
                test.unlink()  # this run created it: publish() never replaces a new name
            raise


def main(argv: Sequence[str]) -> int:
    from agentprobe import __version__
    from agentprobe._cli import _more_kwargs

    args = parser().parse_args(list(argv))
    try:
        _more_kwargs(args)
    except ValueError as exc:
        print(f"{PROG}: error: {exc}", file=sys.stderr)
        return 2
    problem = _unsafe(
        [
            *sweep_args(args),
            args.python,
            args.test_path,
            *(v for v in (args.install, args.branch) if v),
        ]
    )
    if problem:
        print(f"{PROG}: error: {problem}; change it and run init again", file=sys.stderr)
        return 2
    root = Path.cwd()
    test_path, workflow_path = root / args.test_path, root / args.workflow_path

    def reject_collision() -> int:
        print(
            f"{PROG}: error: --test-path and --workflow-path must name different files",
            file=sys.stderr,
        )
        return 2

    # resolve() catches aliases even before the files exist. samefile() also
    # catches hard links, which --force must never turn into a double write.
    try:
        target = test_path.resolve()
        destination = workflow_path.resolve()
        collision = target == destination or (
            test_path.exists() and workflow_path.exists() and test_path.samefile(workflow_path)
        )
    except (OSError, RuntimeError) as exc:
        print(f"{PROG}: error: cannot resolve output paths: {exc}", file=sys.stderr)
        return 2
    if collision or target in destination.parents or destination in target.parents:
        return reject_collision()
    for path in (target, destination):
        if path.exists() and not path.is_file():
            print(f"{PROG}: error: {path} is not a regular file", file=sys.stderr)
            return 2
    existing = [p for p in (test_path, workflow_path) if p.exists()]
    if existing and not args.force:
        names = ", ".join(_shown(p, root) for p in existing)
        print(f"{PROG}: error: {names} already exists; pass --force to overwrite", file=sys.stderr)
        return 2
    install = args.install or _default_install(root)
    branch = args.branch or default_branch(root)
    digest = commit = None
    if args.no_action:
        digest = wheel_hash(__version__)
        yaml = workflow(args, __version__, digest, install, branch)
    else:
        commit = action_commit(__version__)
        in_repo = Path(_shown(test_path, root)).as_posix()
        yaml = action_workflow(args, __version__, commit, install, in_repo, branch)
    try:
        _write_pair(
            target,
            test_file(args),
            destination,
            yaml,
            {p.resolve() for p in existing},
        )
    except OSError as exc:
        print(f"{PROG}: error: cannot write generated files: {exc}", file=sys.stderr)
        return 2
    print(f"Wrote {_shown(test_path, root)} and {_shown(workflow_path, root)}.")
    old = too_old(__version__, args)
    if old:
        print(f"Warning: {old}.", file=sys.stderr)
    if not args.no_action and not commit:
        print(
            f"Warning: the commit of agentprobe-toolkit {__version__} could not be looked up on "
            "GitHub (no network here, or no release with that version); the workflow names the "
            "Action by its tag. Replace the tag with the release's commit before relying on it.",
            file=sys.stderr,
        )
    if args.no_action and not digest:
        print(
            f"Warning: no wheel hash for agentprobe-toolkit {__version__} could be looked up on "
            "PyPI (no network here, or no wheel published for it); the workflow "
            "installs it without one. Pin a released version by its hash before relying on it.",
            file=sys.stderr,
        )
    print(f"Check the install step ({install!r}), then commit both files.")
    return 0
