"""How a probe copies, compares and shows a value it recorded."""

from __future__ import annotations

import datetime as _dt
import decimal
import enum
import hashlib
import math
import pathlib
import uuid
from typing import Any

from agentprobe._redaction import Redactor, shorten

_BINARY = (bytes, bytearray, memoryview)


def _binary_summary(value: bytes | bytearray | memoryview) -> str:
    """``<bytes, 512 bytes>``: binary content can't be checked for secrets. Never copies
    the buffer and never raises (a released memoryview has no size to read)."""
    name = type(value).__name__
    try:
        size = value.nbytes if isinstance(value, memoryview) else len(value)
    except Exception:  # noqa: BLE001 - presentation must not change what the agent sees
        return f"<{name}, size unavailable>"
    return f"<{name}, {size} bytes>"


class _Shown:
    """Stands in for a value in a repr: prints as the given text."""

    def __init__(self, text: str) -> None:
        self.text = text

    def __repr__(self) -> str:
        return self.text


def _presentable(
    value: Any, redactor: Redactor | None = None, limit: int | None = None, depth: int = 0
) -> Any:
    """*value* as its repr can be shown, with its parts in dicts, lists, tuples and sets:
    binary ones are replaced by their summary, and strings that the repr would escape
    are redacted first, up to *limit* characters. Containers more than 16 deep are left
    out. Other objects are returned as they are."""
    if isinstance(value, _BINARY):
        return _Shown(_binary_summary(value))
    if isinstance(value, str):
        # An escaped quote would end a key or a value too early for the redactor.
        if redactor is None or not ("\\" in value or ("'" in value and '"' in value)):
            return value
        return redactor.text(value) if limit is None else redactor.preview(value, limit)
    if depth > 16 and isinstance(value, (dict, list, tuple, set, frozenset)):
        return _Shown("...")  # not the value: nothing below has been redacted

    def part(v: Any) -> Any:
        return _presentable(v, redactor, limit, depth + 1)

    if isinstance(value, dict):
        return {part(k): part(v) for k, v in value.items()}
    if isinstance(value, list):
        return [part(v) for v in value]
    if isinstance(value, tuple):
        return tuple(part(v) for v in value)
    if isinstance(value, (set, frozenset)):
        return type(value)(part(v) for v in value)
    return value


def _short(value: Any, limit: int = 200, redactor: Redactor | None = None) -> str:
    if redactor is not None and redactor.enabled:
        try:
            value = _presentable(value, redactor, limit)
        except Exception:  # noqa: BLE001 - an odd container: show it as it is, redacted
            pass
    try:
        text = repr(value)
    except Exception as exc:  # noqa: BLE001 - repr of arbitrary user objects
        text = f"<unrepresentable {type(value).__name__}: {type(exc).__name__}>"
    if redactor is not None:
        return redactor.preview(text, limit)
    return shorten(text, limit)


_EXCEPTION_PREVIEW = 300


#: Longer strings in argument and input snapshots are stored as previews.
_TEXT_SNAPSHOT_LIMIT = 10_000


class _Opaque:
    """Stands in for a value that can't be copied exactly. Equal only to itself,
    so a recorded opaque value never matches an expectation."""

    __slots__ = ("type_name",)

    def __init__(self, value: Any) -> None:
        self.type_name = f"{type(value).__module__}.{type(value).__qualname__}"

    def __repr__(self) -> str:
        return f"<opaque {self.type_name}>"


#: Immutable types compared as they are, with Python's own equality. Matched by
#: exact type: a subclass (a pandas ``Timestamp`` is a ``datetime``) may define
#: its own equality, so it is opaque.
_EXACT_SCALARS = frozenset(
    {
        type(None),
        bool,
        int,
        float,
        complex,
        str,
        _dt.datetime,
        _dt.date,
        _dt.time,
        _dt.timedelta,
        decimal.Decimal,
        uuid.UUID,
    }
)


_EXACT_PATHS = frozenset(
    {
        pathlib.PurePath,
        pathlib.PurePosixPath,
        pathlib.PureWindowsPath,
        pathlib.Path,
        pathlib.PosixPath,
        pathlib.WindowsPath,
    }
)


def _exact(value: Any, _depth: int = 0) -> Any:
    """An immutable copy of *value* that compares like the original did when copied.

    Only built-in types are supported, matched by exact type: ``None``, ``bool``,
    numbers, ``str``, dates and times, ``Decimal``, ``UUID``, paths, enum members,
    bytes, and ``list``/``tuple``/``dict``/``set``/``frozenset`` of these.
    Containers become tagged tuples, so a list never equals a tuple and dict keys
    keep their types, as with Python's ``==``. Bytes keep their length and a
    SHA-256 of the full content. Everything else, including subclasses of these
    types, dataclasses and pydantic models, becomes ``_Opaque``: their equality is
    user-defined, so a copy can't be trusted to compare the same way.
    """
    if _depth > 50:
        return _Opaque(value)
    kind = type(value)
    if kind in _EXACT_SCALARS or kind in _EXACT_PATHS:
        return value
    if isinstance(value, enum.Enum):
        return value  # members are singletons: keep the member itself, not a copy
    if kind in (bytes, bytearray, memoryview):
        raw = bytes(value)
        return ("bytes", len(raw), hashlib.sha256(raw).digest())
    if kind is tuple:
        return ("tuple", tuple(_exact(v, _depth + 1) for v in value))
    if kind is list:
        return ("list", tuple(_exact(v, _depth + 1) for v in value))
    if kind in (set, frozenset):
        return ("set", frozenset(_exact(v, _depth + 1) for v in value))
    if kind is dict:
        return (
            "dict",
            frozenset((_exact(k, _depth + 1), _exact(v, _depth + 1)) for k, v in value.items()),
        )
    return _Opaque(value)


def _exact_or_opaque(value: Any) -> Any:
    try:
        return _exact(value)
    except Exception:  # noqa: BLE001 - e.g. a dict key that is unhashable after copying
        return _Opaque(value)


def _find_opaque(frozen: Any) -> _Opaque | None:
    """The first opaque value inside a copy made by ``_exact``, if any."""
    if isinstance(frozen, _Opaque):
        return frozen
    if isinstance(frozen, (tuple, frozenset)):
        for v in frozen:
            if (found := _find_opaque(v)) is not None:
                return found
    return None


def _has_opaque(frozen: Any) -> bool:
    return _find_opaque(frozen) is not None


def _jsonable(value: Any, _depth: int = 0, redactor: Redactor | None = None) -> Any:
    """Convert to JSON-safe data without touching the caller's objects.

    JSON-native values pass through. Datetimes, dates, times, decimals, UUIDs,
    paths and enums become strings. Bytes become ``{"type": "bytes", "length",
    "preview"}``. Anything else becomes ``{"type": <qualified name>, "repr": ...}``.
    """
    if isinstance(value, str) and len(value) > _TEXT_SNAPSHOT_LIMIT:
        # A preview, so a multi-megabyte argument doesn't make the report huge or
        # take time to redact inside the run; exact copies keep the full value.
        shown = redactor.preview(value, _TEXT_SNAPSHOT_LIMIT) if redactor else value
        return shorten(shown, _TEXT_SNAPSHOT_LIMIT, cut=True) + f" ({len(value)} chars)"
    if value is None or isinstance(value, (bool, int, str)):
        return redactor.value(value) if redactor else value
    if isinstance(value, float):
        return value if math.isfinite(value) else repr(value)
    if _depth > 20:
        return {"type": type(value).__name__, "repr": _short(value, redactor=redactor)}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_jsonable(v, _depth + 1, redactor) for v in value]
    if isinstance(value, dict):
        items = [
            (
                str(k),
                redactor.marker(v)
                if redactor and redactor.sensitive(str(k), v)
                else _jsonable(v, _depth + 1, redactor),
            )
            for k, v in value.items()
        ]
        return redactor.mapping(items) if redactor else dict(items)
    if isinstance(value, (_dt.datetime, _dt.date, _dt.time)):
        text = value.isoformat()
        return redactor.text(text) if redactor else text
    if isinstance(value, enum.Enum):
        return _jsonable(value.value, _depth + 1, redactor)
    if isinstance(value, (decimal.Decimal, uuid.UUID, pathlib.PurePath)):
        text = str(value)
        return redactor.text(text) if redactor else text
    if isinstance(value, _BINARY):
        try:
            length: int | None = value.nbytes if isinstance(value, memoryview) else len(value)
        except Exception:  # noqa: BLE001 - a released memoryview
            length = None
        summary: dict[str, Any] = {"type": "bytes", "length": length}
        if redactor is not None and redactor.enabled:  # can't be checked for secrets
            return summary
        try:  # the first 32 bytes only (not elements: a view of ints has wider items)
            view = memoryview(value)
            try:
                view = view.cast("B")  # no copy
            except TypeError:  # not contiguous: copy it to read bytes
                view = memoryview(view.tobytes())
            summary["preview"] = bytes(view[:32]).hex()
        except Exception:  # noqa: BLE001
            pass
        return summary
    return {
        "type": f"{type(value).__module__}.{type(value).__qualname__}",
        "repr": _short(value, redactor=redactor),
    }
