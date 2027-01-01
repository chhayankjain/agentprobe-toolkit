"""Which part of an agent's output is the reply its user reads.

An entry point may return the reply inside a response (``{"answer": "...", "status": "ok"}``,
an object, JSON text). Read as a whole, an empty reply in one looks like text. The field that
held the model's text in a run where the text is known shows where the reply is, so another
run's reply can be read from the same field, whatever else in the response changed.
"""

from __future__ import annotations

import contextlib
import dataclasses
import html
import json
import re
import types
import unicodedata
from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence
from typing import Any

#: Limits for a response that is large, or refers to itself.
_MAX_DEPTH = 8
_MAX_FIELDS = 5000

#: Markdown, brackets and quotes: with nothing inside them there is nothing to read.
_FORMATTING = re.compile(r"[\s*_`~#>\[\](){}\"']+")

#: Markup that shows nothing by itself: comments, line breaks and tags that only lay out or
#: style text. An image or a button is something to see.
_TAGS = re.compile(
    r"<!--.*?-->|</?(?:a|b|blockquote|br|code|div|em|font|h[1-6]|hr|i|li|ol|p|pre|s|section|small|"
    r"span|strong|sub|sup|table|tbody|td|th|thead|tr|u|ul)(?:\s[^<>]*)?/?>",
    re.IGNORECASE | re.DOTALL,
)
#: Characters that render as nothing though Unicode classes them as letters or symbols: the
#: Hangul fillers and the blank Braille pattern.
_BLANKS = frozenset("\u115f\u1160\u2800\u3164\uffa0")

#: A field's place: mapping keys and attribute names, and positions from a list's end.
_Path = tuple[Any, ...]


@dataclasses.dataclass(frozen=True)
class Shape:
    """Where the reply is in what the agent returns, learned from one run."""

    paths: tuple[_Path, ...]
    #: What the app put around the model's text in that field.
    wrapper: str
    #: The other text in that response.
    rest: str


@dataclasses.dataclass(frozen=True)
class Reply:
    text: str
    #: Messages (more than one word) elsewhere in the response that the known run didn't have.
    elsewhere: tuple[str, ...] = ()
    #: Where each of those is.
    places: tuple[_Path, ...] = ()
    #: The field that held the reply holds a whole response now (``"text"`` became
    #: ``{"answer": "", "status": "ok"}``), and nothing in it reads as a message.
    unsure: bool = False
    #: One of the fields that held the reply is blank, and the others say nothing of the
    #: app's own: a log or a cache may still hold the model's text.
    leftover: bool = False

    def message(self, redact: Callable[[Any], Any]) -> str:
        """The first of those messages for a report, redacted with the names of the fields it
        is in: ``{"password": "two words"}`` can't be recognised by its value alone."""
        held: Any = self.elsewhere[0]
        for key in reversed([k for k in self.places[0] if not _in_list(k)]):
            held = {str(key): held}
        held = redact(held)
        while isinstance(held, dict):
            held = next(iter(held.values()))
        return str(held)


def keep(result: Any) -> None:
    """Remember what *result* holds now. An app may return the same dict every turn, and
    change it in the next one."""
    value = _value(result)
    if not isinstance(value, str):
        with contextlib.suppress(AttributeError, TypeError):
            setattr(result, _KEPT, _copied(value, [_MAX_FIELDS]))


#: The attribute keep() uses.
_KEPT = "_agentprobe_kept"


def _copied(value: Any, left: list[int], depth: int = 0) -> Any:
    left[0] -= 1
    if isinstance(value, str) or left[0] <= 0 or depth > _MAX_DEPTH:
        return value
    if isinstance(value, Mapping):
        return {k: _copied(v, left, depth + 1) for k, v in list(value.items())}
    if isinstance(value, (list, tuple)):
        return [_copied(v, left, depth + 1) for v in value]
    held = _children(value)
    if not held:
        return value
    return types.SimpleNamespace(**{k: _copied(v, left, depth + 1) for k, v in held})


def shape_of(result: Any, text: str) -> Shape | None:
    """Where *result* holds the model's *text*, or None when it doesn't."""
    found = whole(text)
    cut: list[bool] = []
    fields = list(_fields(_value(result), cut))
    paths = [path for path, field in fields if found.search(field)]
    # A conversation in the response holds the text too: prefer a field outside any list.
    # Without one, a response too large to read whole may still have it further on.
    paths = [p for p in paths if not any(_in_list(k) for k in p)] or (paths[-1:] if not cut else [])
    if not paths:
        return None
    return Shape(
        tuple(paths),
        "\n".join(found.sub(" ", field) for path, field in fields if path in paths),
        "\n".join(field for path, field in fields if path not in paths),
    )


def read(result: Any, shape: Shape, known: Sequence[str] = ()) -> Reply:
    """The reply in *result*. *known* texts (the questions, the model's lines) aren't messages
    of the app's own."""
    value = _value(result)
    if isinstance(value, str):
        return Reply(value)
    found = [_same_field(value, path) for path in shape.paths]
    held = [_at(value, path) for paths in found for path in paths[:1]]
    seen = "\n".join((shape.rest, *known))
    elsewhere = [
        (path, field)
        for path, field in _fields(value)
        if path not in shape.paths
        and not _in_record(path)
        and len(re.findall(r"\w+", field)) > 1
        and new_words(field, seen)
    ]
    return Reply(
        "\n".join(t for t in held if t),
        tuple(field for _, field in elsewhere),
        tuple(path for path, _ in elsewhere),
        _unsure(value, found, seen),
        any(not visible(t) for t in held)
        and any(visible(t) for t in held)
        and not any(new_words(t, f"{seen}\n{shape.wrapper}") for t in held),
    )


def _unsure(value: Any, found: list[list[_Path]], seen: str) -> bool:
    """There is something to read where the reply was, but no telling whether it is one: more
    than one field could be it, or a text became a response with no message in it."""
    texts = [field for paths in found for p in paths for _, field in _fields(_held(value, p))]
    if not any(visible(field) for field in texts):
        return False
    if any(len(paths) > 1 for paths in found):
        return True
    now = [_held(value, paths[0]) for paths in found]
    grown = [v for v in now if isinstance(v, (Mapping, list, tuple)) or _attributes(v)]
    return bool(grown) and not any(
        len(re.findall(r"\w+", field)) > 1 and new_words(field, seen)
        for v in grown
        for _, field in _fields(v)
    )


def visible(text: str) -> str:
    """*text* without what a user can't see: layout tags, zero-width characters, blanks."""
    shown = html.unescape(_TAGS.sub(" ", text))
    return "".join(
        c
        for c in shown
        if c not in _BLANKS and unicodedata.category(c) not in ("Cf", "Cc", "Zs") or c in " \n\t"
    ).strip()


def unreadable(result: Any) -> str | None:
    """The type of what the agent returned, when it is an object that shows no text at all:
    its answer is only Python's ``<Thing object at 0x...>``."""
    from agentprobe._probe.answer import _answer_parts

    source = _answer_parts(getattr(result, "raw_output", None))[1]
    kind = type(source)
    own_text = any(name in vars(c) for c in kind.__mro__[:-1] for name in ("__str__", "__repr__"))
    if source is None or own_text or any(True for _ in _fields(source)):
        return None
    return kind.__name__


def own_message(result: Any, plain: Any) -> str | None:
    """For an app whose reply never holds the model's text as is, so there's no telling where
    the reply is: ``"new"`` when *result* has a message that the fault-free run *plain*
    doesn't, ``"same"`` when it has that run's message again, or None when neither is certain
    (a field lost its text, say, which may have been the reply)."""
    now, before = _value(result), _value(plain)
    cut: list[bool] = []
    for value in (now, before):
        for _ in _fields(value, cut):
            pass
    if cut:  # not read whole: what differs may be in the rest
        return None
    if isinstance(now, str):
        said, usual = visible(now), "\n".join(field for _, field in _fields(before))
        if not said:
            return None
        if new_words(said, usual):
            return "new"
        return "same" if not new_words(usual, said) else None
    fields = dict(_fields(now))
    outcome = None
    for path, usual in _fields(before):
        if _in_record(path) or not visible(usual):
            continue
        said = visible(fields.get(path, ""))
        changed = new_words(said, usual)
        if not said or (not changed and new_words(usual, said)):
            return None
        if len(re.findall(r"\w+", said)) > 1:  # a status word isn't a message
            outcome = "new" if changed else outcome or "same"
    return outcome


def adds_nothing(text: str, wrapper: str) -> bool:
    """*text* is blank, only formatting, or no more than the *wrapper* the app puts around
    every reply."""
    text, wrapper = visible(text), visible(wrapper)
    if not _FORMATTING.sub("", text) or _packed(text) == _packed(wrapper):
        return True
    return (
        re.search(r"\w", wrapper) is not None
        and not new_words(text, wrapper)
        and _symbols(text) <= _symbols(wrapper)
    )


def _symbols(text: str) -> int:
    """How many emoji and other pictures *text* has: a reply can be just one."""
    return sum(unicodedata.category(c) == "So" for c in text)


def _folded(text: str) -> str:
    """*text* without its case and the characters that take no space."""
    if not text.isascii():
        text = "".join(c for c in text if unicodedata.category(c) != "Cf")
    return text.casefold()


@dataclasses.dataclass(frozen=True)
class _Whole:
    pattern: re.Pattern[str]

    def search(self, text: str) -> re.Match[str] | None:
        return self.pattern.search(_folded(text))

    def fullmatch(self, text: str) -> re.Match[str] | None:
        return self.pattern.fullmatch(_folded(text))

    def sub(self, new: str, text: str) -> str:
        """*text* without it, casefolded."""
        return self.pattern.sub(new, _folded(text))


def whole(text: str) -> _Whole:
    """Matches *text*, but not inside longer words. An app may change its case (``Straße``
    becomes ``STRASSE``) or wrap its lines: it is still that text."""
    words = r"\s+".join(re.escape(word) for word in _folded(text).split())
    return _Whole(re.compile(rf"(?<!\w){words}(?!\w)"))


def new_words(second: str, first: str) -> bool:
    """Whether *second* has a word *first* doesn't, or has one more often. Words that carry a
    number (a turn count, a time, a request ID) are all alike, since they change every turn,
    but one more of them is new: ``[turn 2] 404`` after ``[turn 1]``."""

    def words(text: str) -> Counter[str]:
        return Counter(
            "#" if re.search(r"\d", w) else w
            for w in text.casefold().split()
            if re.search(r"\w", w)
        )

    return bool(words(second) - words(first))


def _packed(text: str) -> str:
    return "".join(text.casefold().split())


def _value(result: Any) -> Any:
    """What the agent returned: its text, or the value its text was made from with str()."""
    from agentprobe._probe.answer import _answer_parts

    kept = getattr(result, "__dict__", {}).get(_KEPT)
    if kept is not None:
        return kept
    text, source, _ = _answer_parts(getattr(result, "raw_output", None))
    if source is None:
        # A test double, or a message: the text itself, which may be JSON.
        text = getattr(result, "answer", None) if text is None else text
        source = text or ""
        if source.lstrip()[:1] in ("{", "["):
            try:
                parsed = json.loads(source)
            except (ValueError, RecursionError):  # not JSON, or nested too deeply
                return source
            return parsed if isinstance(parsed, (dict, list)) else source
        return source
    if any(True for _ in _fields(source)) or isinstance(source, (Mapping, list, tuple)):
        return source
    return source if _attributes(source) else str(source)


@dataclasses.dataclass(frozen=True)
class _FromEnd:
    """A position in a list, counted from its end: a conversation grows, its last entry stays."""

    index: int


def _in_list(key: Any) -> bool:
    return isinstance(key, _FromEnd)


#: Fields that hold a list of messages about what went wrong.
_ERROR_LISTS = frozenset(("error", "errors", "warning", "warnings", "detail"))


def _in_record(path: _Path) -> bool:
    """Inside an entry of a list (a conversation, a trace): a record of the run, not a message
    to the user. A list of errors (``"errors": [{"message": ...}]``) is one to the user."""
    return any(
        _in_list(key) and not (i and str(path[i - 1]).casefold() in _ERROR_LISTS)
        for i, key in enumerate(path[:-1])
    )


def _attributes(value: Any) -> dict[str, Any]:
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {f.name: getattr(value, f.name, None) for f in dataclasses.fields(value)}
    try:
        held = vars(value)
    except TypeError:
        return {}
    return {k: v for k, v in held.items() if isinstance(k, str) and not k.startswith("_")}


def _children(value: Any) -> list[tuple[Any, Any]]:
    if isinstance(value, Mapping):
        return list(value.items())
    if isinstance(value, (list, tuple)):
        return [(_FromEnd(len(value) - i), v) for i, v in enumerate(value)]
    if value is None or isinstance(value, (bytes, bytearray, int, float, complex, type)):
        return []
    return list(_attributes(value).items())


def _fields(value: Any, cut: list[bool] | None = None) -> Iterator[tuple[_Path, str]]:
    """Every text in *value*, with its place. *cut* gets an entry when *value* has more
    fields than are read."""
    left = _MAX_FIELDS
    stack: list[tuple[_Path, Any]] = [((), value)]
    while stack and left > 0:
        left -= 1
        path, item = stack.pop()
        if isinstance(item, str):
            yield path, item
        elif len(path) < _MAX_DEPTH:
            stack.extend(((*path, k), v) for k, v in reversed(_children(item)))
    if stack and cut is not None:
        cut.append(True)


def _same_field(value: Any, path: _Path) -> list[_Path]:
    """Where the field at *path* is in this response. An app may key its responses by a
    request ID, so when that place is gone, the fields of the same name as deep in the
    response are possible (not a list's entries, which are records)."""
    inner = value
    for key in path:
        for k, v in _children(inner):
            if k == key:
                inner = v
                break
        else:
            break
    else:
        return [path]
    if len(path) < 2 or any(_in_list(key) for key in path):
        return [path]
    others = [
        p
        for p, _ in _fields(value)
        if len(p) == len(path) and p[-1] == path[-1] and not any(_in_list(key) for key in p)
    ]
    return others or [path]


def _held(value: Any, path: _Path) -> Any:
    for key in path:
        value = next((v for k, v in _children(value) if k == key), None)
    return value


def _at(value: Any, path: _Path) -> str:
    value = _held(value, path)
    if value is None or isinstance(value, bool):
        return ""
    if isinstance(value, (Mapping, list, tuple)):
        return "\n".join(field for _, field in _fields(value))
    return str(value)
