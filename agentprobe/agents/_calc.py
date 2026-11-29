"""A bounded arithmetic evaluator for the demo agents' calculator tool.

The calculator's input comes from a model, and so can come from anything the model
read. ``eval`` on it (even with no builtins and a character allowlist) let an
expression such as ``9**9**9**9`` run for hours. This evaluates the same
arithmetic without ``eval`` and refuses work that would be unreasonably large.
"""

from __future__ import annotations

import ast
import math
import operator
from collections.abc import Callable
from typing import Any

#: Characters the calculator has always accepted.
ALLOWED_CHARACTERS = frozenset("0123456789+-*/()., ")
MAX_EXPRESSION_LENGTH = 500
#: Integers are kept below this many bits (about 1,200 decimal digits).
MAX_INT_BITS = 4_000

_BINARY: dict[type[ast.operator], Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Pow: operator.pow,
}
_UNARY: dict[type[ast.unaryop], Callable[[Any], Any]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def evaluate(expression: str) -> Any:
    """Evaluate +, -, *, /, //, ** and parentheses on int and float literals.
    Comma-separated values give a tuple, as ``eval`` did, but tuples can't be
    operands. Raises ValueError for anything else, and for results or
    intermediate values that are too large."""
    if len(expression) > MAX_EXPRESSION_LENGTH:
        raise ValueError(f"expression longer than {MAX_EXPRESSION_LENGTH} characters")
    try:
        tree = ast.parse(expression.strip(), mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"invalid expression: {exc.msg}") from None
    return _eval(tree.body)


def _check(value: Any) -> Any:
    if isinstance(value, int) and value.bit_length() > MAX_INT_BITS:
        raise ValueError("result too large")
    return value


def _eval(node: ast.AST) -> Any:
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return _check(node.value)
    if isinstance(node, ast.Tuple):
        return tuple(_eval(element) for element in node.elts)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
        return _UNARY[type(node.op)](_number(_eval(node.operand)))
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
        left, right = _number(_eval(node.left)), _number(_eval(node.right))
        if isinstance(node.op, ast.Pow):
            _check_power(left, right)
        return _check(_BINARY[type(node.op)](left, right))
    raise ValueError(f"unsupported expression: {ast.dump(node)[:60]}")


def _number(value: Any) -> Any:
    """Arithmetic only on numbers, checked before the operation runs: on a tuple,
    ``*`` and ``+`` build new tuples, so ``(1,)*10**9`` would allocate before any
    size check. Tuples are values only; the input limit bounds their size."""
    if type(value) not in (int, float):
        raise ValueError("arithmetic is only supported on numbers, not on tuples")
    return value


def _check_power(base: Any, exponent: Any) -> None:
    """Refuse a power whose integer result would exceed MAX_INT_BITS, before
    computing it (floats overflow quickly on their own)."""
    if isinstance(base, int) and isinstance(exponent, int) and exponent > 0 and abs(base) > 1:
        if exponent * math.log2(abs(base)) > MAX_INT_BITS:
            raise ValueError("result too large")
