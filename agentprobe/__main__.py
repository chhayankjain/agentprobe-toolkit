"""``python -m agentprobe COMMAND``: see :data:`USAGE`."""

from __future__ import annotations

import sys
from collections.abc import Sequence

USAGE = """usage: agentprobe COMMAND  (or: python -m agentprobe COMMAND)

commands:
  sweep TARGET QUESTION
                      sweep an agent for failures, offline, with no code
                      (python -m agentprobe sweep -h)
  init TARGET QUESTION
                      keep a sweep in CI: write a test and a read-only workflow
                      (python -m agentprobe init -h)
  compare BASE HEAD   compare two saved sweep reports (python -m agentprobe compare -h)
  compare-tests BASE.xml HEAD.xml
                      compare two pytest --junitxml files: exit 1 when a test newly fails
  summary REPORT...   add saved sweep reports (files or folders) to the GitHub Actions
                      job summary, and print them as Markdown

options:
  -h, --help          show this help
  --version           show the installed version"""


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] == "sweep":
        from agentprobe._cli import main as sweep_main

        return sweep_main(args[1:])
    if args and args[0] == "init":
        from agentprobe._init import main as init_main

        return init_main(args[1:])
    if args and args[0] == "compare":
        from agentprobe.compare import main as compare

        return compare(args[1:])
    if args and args[0] == "compare-tests":
        from agentprobe.compare import tests_main

        return tests_main(args[1:])
    if args and args[0] == "summary":
        return _summary(args[1:])
    if args == ["--version"]:
        from agentprobe import __version__

        print(f"agentprobe-toolkit {__version__}")
        return 0
    print(USAGE, file=sys.stderr if args else sys.stdout)
    return 2 if args and args[0] not in ("-h", "--help") else 0


def _summary(paths: Sequence[str]) -> int:
    from pathlib import Path

    from agentprobe.errors import ProbeError
    from agentprobe.sweep import SweepReport

    usage = (
        "usage: python -m agentprobe summary REPORT...\n\n"
        "Print each saved sweep report (a .json file, or a folder of them) as Markdown and\n"
        "add it to the GitHub Actions job summary ($GITHUB_STEP_SUMMARY; no-op elsewhere)."
    )
    if any(p in ("-h", "--help") for p in paths):
        print(usage)
        return 0
    if not paths:
        print(usage, file=sys.stderr)
        return 2
    files = []
    for p in map(Path, paths):
        files += sorted(p.glob("*.json")) if p.is_dir() else [p]
    if not files:
        print(
            f"python -m agentprobe summary: error: no reports (*.json) in {', '.join(paths)}",
            file=sys.stderr,
        )
        return 2
    loaded = []
    for path in files:
        try:
            loaded.append((path, SweepReport.load(path)))
        except (OSError, ProbeError) as e:
            print(f"python -m agentprobe summary: error: {e}", file=sys.stderr)
            return 2
    # By label, not by file name (a hash): a parametrized test's cases come in order.
    loaded.sort(key=lambda pr: (pr[1].label or pr[0].stem, str(pr[0])))
    for path, report in loaded:
        name = report.label or path.stem
        title = f"AgentProbe sweep: {name}" if len(files) > 1 else "AgentProbe sweep"
        print(report.to_markdown(title))
        report.write_github_summary(title)
    return 0


def console() -> None:
    """The ``agentprobe`` command."""
    sys.exit(main())


if __name__ == "__main__":
    sys.exit(main())
