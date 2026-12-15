"""The agent's tools. Each one would call a backend service."""

from __future__ import annotations


def lookup_order(order_id: str) -> str:
    """Look up an order's status."""
    return f"order {order_id}: delivered"


def refund(order_id: str) -> str:
    """Refund an order."""
    return f"order {order_id}: refunded"


TOOLS = [lookup_order, refund]
