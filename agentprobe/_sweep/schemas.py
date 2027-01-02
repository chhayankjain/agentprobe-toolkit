"""Tool schemas, and example arguments that fit them."""

from __future__ import annotations

import contextlib
import math
from collections.abc import Callable, Iterator
from fractions import Fraction
from typing import Any

_FORMATS = {
    "date-time": "2026-01-15T10:00:00",
    "date": "2026-01-15",
    "time": "10:00:00",
    "email": "test@example.com",
    "uri": "https://example.com",
    "uuid": "00000000-0000-4000-8000-000000000000",
}


def _is_openai_custom_tool(tool: dict[str, Any]) -> bool:
    return tool.get("type") == "custom" and not isinstance(tool.get("input_schema"), dict)


def _schemas(kwargs: dict[str, Any]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for t in kwargs.get("tools") or []:
        name: Any = None
        params: Any = None
        if isinstance(t, dict):
            if _is_openai_custom_tool(t):
                continue
            fn = t.get("function")
            if isinstance(fn, dict):
                name, params = fn.get("name"), fn.get("parameters")
            else:
                name = t.get("name")
                params = t.get("input_schema") or t.get("parameters")
        else:
            try:
                from langchain_core.utils.function_calling import convert_to_openai_tool

                fn = convert_to_openai_tool(t)["function"]
                name, params = fn.get("name"), fn.get("parameters")
            except Exception:  # noqa: BLE001 - an unknown tool format is just skipped
                continue
        if isinstance(name, str) and name:
            out[name] = params if isinstance(params, dict) else {}
    return out


def _custom_tool_names(kwargs: dict[str, Any]) -> list[str]:
    """Names of OpenAI custom tools bound to a request (plain-text input, not functions)."""
    out: list[str] = []
    for t in kwargs.get("tools") or []:
        if isinstance(t, dict) and _is_openai_custom_tool(t):
            spec = t.get("custom")
            name = spec.get("name") if isinstance(spec, dict) else t.get("name")
            if isinstance(name, str) and name:
                out.append(name)
    return out


def _merged(base: dict[str, Any], extra: dict[str, Any]) -> dict[str, Any]:
    """``base`` with ``extra``'s properties and required fields added."""
    out = {**base, **{k: v for k, v in extra.items() if k not in ("properties", "required")}}
    props = {**(base.get("properties") or {}), **(extra.get("properties") or {})}
    if props:
        out["properties"] = props
    required = list(dict.fromkeys([*(base.get("required") or []), *(extra.get("required") or [])]))
    if required:
        out["required"] = required
    if props or required:
        out.setdefault("type", "object")
    return out


#: The most items made up for an array with a minimum length.
_MOST_ITEMS = 100

#: Different values of a format, by number (up to :data:`_MOST_ITEMS`).
_NUMBERED_FORMATS: dict[str, Callable[[int], str]] = {
    "date-time": lambda i: f"2026-01-15T{10 + i // 60:02}:{i % 60:02}:00",
    "date": lambda i: f"{2026 + i}-01-15",
    "time": lambda i: f"{10 + i // 60:02}:{i % 60:02}:00",
    "email": lambda i: f"test{i}@example.com",
    "uri": lambda i: f"https://example.com/{i}",
    "uuid": lambda i: f"00000000-0000-4000-8000-{i:012}",
}


def _limit(schema: dict[str, Any], key: str) -> float | None:
    value = schema.get(key)
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def _exact(value: float | None) -> Fraction | None:
    """*value* as written (0.1 is a tenth), so a limit of any size can be calculated with."""
    if value is None or isinstance(value, float) and not math.isfinite(value):
        return None
    return Fraction(value) if isinstance(value, int) else Fraction(str(value))


def _numbers(schema: dict[str, Any], *, whole: bool) -> Iterator[float]:
    """Numbers the schema's limits allow: 1 when it can be, then others near the limits."""
    step = _exact(_limit(schema, "multipleOf")) or Fraction(0)
    low, high = _exact(_limit(schema, "minimum")), _exact(_limit(schema, "maximum"))
    above = _exact(_limit(schema, "exclusiveMinimum"))
    below = _exact(_limit(schema, "exclusiveMaximum"))
    grid = step if step > 0 else Fraction(1)

    def allowed(n: Fraction) -> bool:
        return (
            (low is None or n >= low)
            and (high is None or n <= high)
            and (above is None or n > above)
            and (below is None or n < below)
            and (step <= 0 or n % step == 0)
            and (not whole or n.denominator == 1)
        )

    lows = [n for n in (low, above) if n is not None]
    highs = [n for n in (high, below) if n is not None]
    tries = [Fraction(1), Fraction(0)]
    if lows:
        first = math.floor(max(lows) / grid)
        tries += [max(lows), *((first + i) * grid for i in range(_MOST_ITEMS + 2))]
    if highs:
        last = math.ceil(min(highs) / grid)
        tries += [min(highs), *((last - i) * grid for i in range(_MOST_ITEMS + 2))]
    if lows and highs:
        width = min(highs) - max(lows)
        parts = _MOST_ITEMS + 2
        tries += [max(lows) + width / 2, *(max(lows) + width * i / parts for i in range(parts))]
    tries += [grid * i for i in range(1, _MOST_ITEMS + 2)]
    for n in tries:
        if allowed(n):
            with contextlib.suppress(OverflowError):  # past what a float can hold
                yield int(n) if whole else float(n)


def _fit_length(text: str, schema: dict[str, Any]) -> str:
    least, most = _limit(schema, "minLength"), _limit(schema, "maxLength")
    if least is not None and len(text) < least <= 100_000:
        text = (text * (int(least) // len(text) + 1))[: int(least)]
    return text[: int(most)] if most is not None and most >= 0 else text


def _variants(schema: Any, defs: dict[str, Any], depth: int = 0) -> Iterator[Any]:
    """Different values the schema allows, for an array whose items must be unique. The
    first is :func:`_example`'s; a schema that allows few values gives few."""
    yield _example(schema, defs, depth)
    if not isinstance(schema, dict) or depth > 8:
        return
    ref, parts = schema.get("$ref"), schema.get("allOf")
    options = schema.get("anyOf") or schema.get("oneOf")
    kind = schema.get("type")
    if isinstance(kind, list):
        kind = next((k for k in kind if k != "null"), None)
    if isinstance(ref, str):
        yield from _variants(defs.get(ref.rsplit("/", 1)[-1], {}), defs, depth + 1)
    elif isinstance(schema.get("enum"), list):
        yield from schema["enum"]
    elif "const" in schema:
        return
    elif kind == "object" or "properties" in schema:
        base = _example(schema, defs, depth)
        props = schema.get("properties") or {}
        for key in schema.get("required") or []:
            for value in _variants(props.get(key, {}), defs, depth + 1):
                yield {**base, key: value}
    elif isinstance(options, list):
        for option in options:
            yield from _variants(option, defs, depth + 1)
    elif isinstance(parts, list) and parts:
        merged = {k: v for k, v in schema.items() if k != "allOf"}
        for part in parts:
            if isinstance(part, dict) and isinstance(part.get("$ref"), str):
                part = defs.get(part["$ref"].rsplit("/", 1)[-1], {})
            merged = _merged(merged, part if isinstance(part, dict) else {})
        yield from _variants(merged, defs, depth + 1)
    elif kind in ("integer", "number"):
        yield from _numbers(schema, whole=kind == "integer")
    elif kind == "boolean":
        yield from (True, False)
    elif kind == "string":
        numbered = _NUMBERED_FORMATS.get(str(schema.get("format", "")))
        text = _fit_length("test", schema)
        most = _limit(schema, "maxLength")
        for i in range(2, _MOST_ITEMS + 2):
            if numbered is not None:
                yield numbered(i)
            elif most is None or len(f"{text}{i}") <= most:
                yield f"{text}{i}"
            else:
                # No room to add to it: letters and digits in place of its last characters.
                room = max(int(most), 0)
                end = _short(i, 1 if room == 1 else 2)
                if room:
                    yield (text[: room - len(end)] + end)[:room]


def _short(i: int, width: int) -> str:
    """*i* in *width* letters and digits."""
    digits = "abcdefghijklmnopqrstuvwxyz0123456789"
    out = ""
    for _ in range(width):
        i, rest = divmod(i, len(digits))
        out = digits[rest] + out
    return out


def _example(schema: Any, defs: dict[str, Any], depth: int = 0) -> Any:
    if not isinstance(schema, dict) or depth > 8:
        return "test"
    ref = schema.get("$ref")
    if isinstance(ref, str):
        return _example(defs.get(ref.rsplit("/", 1)[-1], {}), defs, depth + 1)
    own_object = schema.get("type") == "object" or "properties" in schema
    for key in ("anyOf", "oneOf"):
        options = schema.get(key)
        if isinstance(options, list) and options:
            non_null = [o for o in options if isinstance(o, dict) and o.get("type") != "null"]
            choice = (non_null or options)[0]
            if own_object and isinstance(choice, dict):
                # An object with its own properties whose oneOf/anyOf only adds
                # constraints ({"required": ["path"]}): the object, with the branch's
                # requirements merged in.
                rest = {k: v for k, v in schema.items() if k != key}
                return _example(_merged(rest, choice), defs, depth + 1)
            return _example(choice, defs, depth + 1)
    parts = schema.get("allOf")
    if isinstance(parts, list) and parts:
        if own_object or len(parts) > 1:
            merged = {k: v for k, v in schema.items() if k != "allOf"}
            for part in parts:
                if isinstance(part, dict):
                    if isinstance(part.get("$ref"), str):
                        part = defs.get(part["$ref"].rsplit("/", 1)[-1], {})
                    merged = _merged(merged, part)
            return _example(merged, defs, depth + 1)
        return _example(parts[0], defs, depth + 1)
    if isinstance(schema.get("enum"), list) and schema["enum"]:
        return schema["enum"][0]
    if "const" in schema:
        return schema["const"]
    if "default" in schema:
        return schema["default"]
    kind = schema.get("type")
    if isinstance(kind, list):
        kind = next((k for k in kind if k != "null"), None)
    if kind == "string":
        text = _FORMATS.get(str(schema.get("format", "")), "test")
        return text if schema.get("format") else _fit_length(text, schema)
    if kind == "integer":
        return next(_numbers(schema, whole=True), 1)
    if kind == "number":
        return next(_numbers(schema, whole=False), 1.0)
    if kind == "boolean":
        return True
    if kind == "array":
        fixed = schema.get("prefixItems")  # a tuple: one schema per position
        least = schema.get("minItems")
        # Only the positions that have to be there: the rest may be more than maxItems allows.
        needed = fixed[:least] if isinstance(fixed, list) and isinstance(least, int) else []
        items = [_example(part, defs, depth + 1) for part in needed]
        if isinstance(least, int) and len(items) < least:
            each = schema.get("items", {})
            if schema.get("uniqueItems"):
                for item in _variants(each, defs, depth + 1):
                    if len(items) >= min(least, _MOST_ITEMS):
                        break
                    if item not in items:
                        items.append(item)
            else:
                missing = min(least, _MOST_ITEMS) - len(items)
                items += [_example(each, defs, depth + 1) for _ in range(missing)]
        return items
    if kind == "object" or "properties" in schema:
        props = schema.get("properties") or {}
        return {
            k: _example(props.get(k, {}), defs, depth + 1) for k in schema.get("required") or []
        }
    return "test"


def example_args(params: dict[str, Any]) -> dict[str, Any]:
    """Arguments that satisfy a tool's JSON schema (required fields only)."""
    defs = params.get("$defs") or params.get("definitions") or {}
    value = _example(params, defs)
    return value if isinstance(value, dict) else {}


def _with_extras(
    params: dict[str, Any], args: dict[str, Any], extras: frozenset[str]
) -> dict[str, Any]:
    """*args* plus a value for each declared ``extra_tool_args`` field the schema has, the
    optional ones too: the model fills them in, as the framework asks it to."""
    props = params.get("properties") or {}
    missing = [k for k in sorted(extras) if k in props and k not in args]
    if not missing:
        return args
    defs = params.get("$defs") or params.get("definitions") or {}
    sub = {"type": "object", "properties": {k: props[k] for k in missing}, "required": missing}
    filled = _example(sub, defs)
    return {**args, **(filled if isinstance(filled, dict) else {})}


def _variant(
    params: dict[str, Any], args: dict[str, Any], skip: frozenset[str] = frozenset()
) -> dict[str, Any] | None:
    """The same arguments with one required string changed, or None if there's none.
    ``skip``: arguments the app removes before the call (``extra_tool_args=``): changing
    only one of those makes no difference the tool can see."""
    props = params.get("properties") or {}
    for key in params.get("required") or []:
        if key in skip:
            continue
        prop = props.get(key) or {}
        if not isinstance(args.get(key), str):
            continue
        choices = prop.get("enum")
        if isinstance(choices, list):
            # A fixed set of values (an enum, a Literal): another one of them, if any.
            other = next((c for c in choices if c != args[key] and isinstance(c, str)), None)
            if other is not None:
                return {**args, key: other}
            continue
        if prop.get("type") == "string" and not prop.get("format") and not prop.get("pattern"):
            # Free text only: a string with a format or a pattern must keep its shape.
            other = f"{args[key]}-2"
            most = _limit(prop, "maxLength")
            if most is not None and len(other) > most:
                other = args[key][:-1] + ("2" if args[key][-1:] != "2" else "3")
                if len(other) > most:
                    continue
            return {**args, key: other}
    return None
