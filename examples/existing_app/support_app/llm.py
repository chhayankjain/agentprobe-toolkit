"""Model configuration. In a real app this builds a provider client."""

from __future__ import annotations

from typing import Any


def get_model() -> Any:
    """Return the chat model the agent uses."""
    raise RuntimeError("get_model() builds the real model; tests must replace it")
