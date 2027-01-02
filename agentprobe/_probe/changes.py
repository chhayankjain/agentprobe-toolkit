"""Data faults: one change to what the real tool returned, made on a copy."""

from __future__ import annotations

import copy
import json
from collections.abc import Callable
from typing import Any

from agentprobe.errors import ProbeError

#: Changes the field *key* of *holder* (a copy of the dict that has it), in place.
_Edit = Callable[[Any, Any], None]


class _Unchanged(Exception):
    """The output stays as the tool returned it, and the message says why. The message
    goes into the report: it names fields and types, never a value."""


def _path_parts(method: str, path: Any) -> list[str]:
    parts = path.split(".") if isinstance(path, str) else []
    if not all(parts) or not parts:
        raise ProbeError(
            f"{method}(path) must be a field name or a dotted path such as 'user.name', "
            f"got {path!r}"
        )
    return parts


def _changer(parts: list[str], edit: _Edit) -> Callable[[Any], Any]:
    """A function that applies *edit* to the field at *parts* of a tool's output (to the
    output itself when *parts* is empty) and returns the changed copy."""

    def change(output: Any) -> Any:
        if not isinstance(output, str):
            return _edited({None: output}, [None, *parts], 0, edit)[None]
        try:
            data = json.loads(output)
        except (ValueError, RecursionError):
            raise _Unchanged("the output is a string that isn't JSON") from None
        # Written as the tool did: escaped if it had nothing but ASCII.
        ascii_only = output.isascii()
        before = json.dumps(data, ensure_ascii=ascii_only)
        after = json.dumps(change_data(data), ensure_ascii=ascii_only)
        if after == before:
            raise _Unchanged("no effect: the JSON text stays the same")
        return after

    def change_data(data: Any) -> Any:
        return _edited({None: data}, [None, *parts], 0, edit)[None]

    return change


def _named(parts: list[Any]) -> str:
    """The field at *parts* (the first stands for the output itself), for a message."""
    return repr(".".join(parts[1:])) if len(parts) > 1 else "the output"


def _edited(holder: Any, parts: list[Any], at: int, edit: _Edit) -> Any:
    """A copy of *holder* with *edit* applied at ``parts[at:]``. Only the dicts on the
    way are copied: the tool may keep the object it returned, such as a cached one."""
    if not isinstance(holder, dict):
        raise _Unchanged(f"{_named(parts[:at])} has type {type(holder).__name__}, not dict")
    if parts[at] not in holder:
        raise _Unchanged(f"the output has no field {_named(parts[: at + 1])}")
    changed = copy.copy(holder)
    if at + 1 < len(parts):
        changed[parts[at]] = _edited(holder[parts[at]], parts, at + 1, edit)
    else:
        edit(changed, parts[at])
    return changed


def _drop() -> _Edit:
    def edit(holder: Any, key: Any) -> None:
        del holder[key]

    return edit


def _rename(path: str, to: str, overwrite: bool) -> _Edit:
    def edit(holder: Any, key: Any) -> None:
        if to in holder and not overwrite:
            raise _Unchanged(
                f"collision: the output already has {to!r} beside {path!r} "
                "(overwrite=True replaces it)"
            )
        items = [(k, v) for k, v in holder.items() if k != to]
        holder.clear()  # filled again, so the field keeps its place
        holder.update((to if k == key else k, v) for k, v in items)

    return edit


def _retype(path: str, to: type) -> _Edit:
    def edit(holder: Any, key: Any) -> None:
        value = holder[key]
        if type(value) is to:
            raise _Unchanged(f"no effect: {path!r} is already of type {to.__name__}")
        try:
            new = to(copy.deepcopy(value))  # a copy: *to* may change what it is given
        except Exception as exc:  # noqa: BLE001 - its message can carry the value
            raise _Unchanged(
                f"{path!r} can't be turned into {to.__name__} ({type(exc).__name__})"
            ) from None
        if type(new) is type(value) and new == value:
            raise _Unchanged(f"no effect: {path!r} stays the same as {to.__name__}")
        holder[key] = new

    return edit


def _null(path: str) -> _Edit:
    def edit(holder: Any, key: Any) -> None:
        if holder[key] is None:
            raise _Unchanged(f"no effect: {path!r} is already None")
        holder[key] = None

    return edit


def _truncate(path: str | None, to: int) -> _Edit:
    what = "the output" if path is None else repr(path)

    def edit(holder: Any, key: Any) -> None:
        value = holder[key]
        if not isinstance(value, (list, tuple)):
            raise _Unchanged(f"{what} has type {type(value).__name__}, not list")
        if len(value) <= to:
            raise _Unchanged(f"no effect: {what} has no more than {to} items")
        holder[key] = value[:to]

    return edit
