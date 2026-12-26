"""An app module that ends the process when it's imported (``agentprobe sweep`` tests)."""

import os
import sys

if os.environ.get("CLI_EXIT_HOW") == "sys":
    sys.exit(0)
os._exit(0)


def chat(question: str) -> str:  # never reached
    return "ok"
