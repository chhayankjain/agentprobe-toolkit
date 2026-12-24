"""``python -m agentprobe COMMAND``: see :data:`USAGE`."""

from __future__ import annotations

import sys
from collections.abc import Sequence

USAGE = """usage: python -m agentprobe COMMAND

commands:
  compare BASE HEAD   compare two saved sweep reports (python -m agentprobe compare -h)"""


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] == "compare":
        from agentprobe.compare import main as compare

        return compare(args[1:])
    print(USAGE, file=sys.stderr if args else sys.stdout)
    return 2 if args and args[0] not in ("-h", "--help") else 0


if __name__ == "__main__":
    sys.exit(main())
