"""Wording the sweep's modules share: lists, counts and fixed phrases."""

from __future__ import annotations

from collections.abc import Sequence


def _some(items: Sequence[str], limit: int = 5) -> list[str]:
    """At most *limit* items, the rest counted: a note that lists 20 names reads as noise."""
    items = list(items)
    if len(items) <= limit:
        return items
    return [*items[:limit], f"{len(items) - limit} more"]


def _count(n: int, noun: str) -> str:
    """``1 scenario``, ``2 scenarios``."""
    return f"{n} {noun}{'' if n == 1 else 's'}"


def _and(items: Sequence[str]) -> str:
    items = list(items)
    if len(items) <= 1:
        return "".join(items)
    return f"{', '.join(items[:-1])} and {items[-1]}"


_LEFT_BEHIND = "; with the next question, "

_UNVERIFIED = (
    "recovery unverified: the app replied without asking the model again after the tool "
    "failed, so the model never saw this failure"
)
