"""Dependency-free report redaction; never used for execution or comparisons."""

from __future__ import annotations

import ast
import hashlib
import hmac
import json
import re
import secrets
import threading
import warnings
from collections.abc import Callable, Sequence
from typing import Any

from agentprobe.errors import ProbeError

RedactionPattern = str | re.Pattern[str]
_DEFAULT_KEYS = (
    "api_key",
    "token",
    "password",
    "secret",
    "authorization",
    "aws_secret_access_key",
    "cookie",
    "private_key",
    "passwd",
    "pwd",
    "passphrase",
    "credential",
    "credentials",
    "passwords",
    "secrets",
    "api_keys",
    "auth",
    "ssn",
    "access_key",
    "secret_key",
    "client_key",
    "subscription_key",
    "signature",
    "sig",
    "sessionid",
)
# Not "tokens": usage counts such as prompt_tokens and max_tokens end with it.
# A PEM private-key block, or its start when the END line is missing (a truncated
# value). Certificates and public keys are not secrets. Applied before everything
# else (see Redactor.text).
_PEM = re.compile(
    r"-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY-----.*?"
    r"(?:-----END (?:[A-Z0-9]+ )*PRIVATE KEY-----|$)",
    re.S,
)
# The password in a URL's userinfo (scheme://user:password@host). Only the password
# is replaced (see Redactor._replace); anchoring on "://" keeps the search linear. The
# password runs to the last '@' before the host: a raw '@' in it (p@ss) is common.
_URL_PASSWORD = re.compile(r"://[^\s/@:]*:(?P<secret>[^\s/]+)@")
_PATTERNS = (
    ("bearer", re.compile(r"\bBearer\s+[A-Za-z0-9._~+/=-]+", re.I)),
    # Lookbehind, not \b: a match may start only where a run of token characters
    # starts. With \b, "eyJ-eyJ-..." started an attempt at every "eyJ", each
    # scanning the rest of the run for a dot (quadratic).
    (
        "jwt",
        re.compile(r"(?<![A-Za-z0-9_-])eyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+"),
    ),
    (
        "api_key",
        re.compile(
            r"\b(?:sk-(?:proj-|ant-)?[A-Za-z0-9_-]{16,}"
            r"|gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}"
            r"|(?:AKIA|ASIA)[A-Z0-9]{16}"
            r"|(?:sk|rk)_(?:live|test)_[A-Za-z0-9]{16,}"
            r"|AIza[A-Za-z0-9_-]{35}"
            r"|xox[baprs]-[A-Za-z0-9-]{16,}"
            r"|hf_[A-Za-z0-9]{20,}|tvly-[A-Za-z0-9_-]{20,}"
            r"|gsk_[A-Za-z0-9]{20,}|csk-[A-Za-z0-9]{20,}"
            r"|pypi-AgE[A-Za-z0-9_-]{16,}|glpat-[A-Za-z0-9_-]{20,}|npm_[A-Za-z0-9]{36}"
            r"|SG\.[A-Za-z0-9_-]{16,}\.[A-Za-z0-9_-]{16,})\b"
        ),
    ),
    ("password", _URL_PASSWORD),
    (
        "email",
        re.compile(
            # Start only where a run of local-part characters starts (see "jwt"):
            # with \b, base64 ('+' and '/' make a boundary at almost every
            # character) was scanned from each boundary to the end (quadratic).
            # "'" is left out: emails are usually quoted in reprs ('a@b.com'), and a
            # match must not swallow the opening quote.
            r"(?<![A-Za-z0-9.!#$%&*+/=?^_`{|}~-])[A-Za-z0-9.!#$%&*+/=?^_`{|}~-]+"
            r"@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}\b"
        ),
    ),
)


# Where a preview window may end. Whitespace: no built-in single-token secret
# contains it. '"', '<', '>', '\\', '[', ']': API keys, bearer tokens, JWTs and
# emails don't use them, but a (malformed) URL password can, so a cut there is
# skipped when it could be inside URL user information (see _cut_point). Values
# that can contain these characters (quoted or bracketed key/value values,
# Authorization headers, PEM blocks) are redacted to the window's end when cut.
# Commas, semicolons and parentheses are never cut points.
_SAFE_CUT = re.compile(r'[\s"<>\\\[\]]')
_USERINFO_END = re.compile(r"[\s/]")  # a password may contain '@' (see _URL_PASSWORD)
# A base64 or base64url run: only API-key patterns (a fixed prefix, then an
# open-ended tail) can match inside one, and a cut tail still matches. JWTs and
# emails need '.' or '@'.
_BASE64_CHARACTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/=_-"
_NOT_BASE64 = re.compile(r"[^A-Za-z0-9+/=_-]")
# Characters that can bound a base64 run without continuing a token: whitespace,
# quotes, angle and square brackets, parentheses, commas, semicolons. None of them
# may be a character an email local part, JWT, API key or bearer token can contain
# (so not '{', '}', '.', '@', ':'); tests/test_redaction_boundaries.py checks this.
_RUN_BOUNDARY = frozenset(" \t\r\n\f\v\"'<>\\[](),;")
_PREVIEW_MARGIN = 4096  # characters redacted beyond the shown part
_PREVIEW_SCAN = 1 << 20  # how far to look for a safe cut before redacting everything


def _cut_point(text: str, start: int) -> int | None:
    """A safe place to end a preview window, at or after *start*."""
    position, end = start, start + _PREVIEW_SCAN
    for _ in range(64):
        found = _SAFE_CUT.search(text, position, end)
        if found is None:
            break
        cut = found.start()
        if text[cut].isspace() or not _in_url_userinfo(text, cut):
            return cut
        position = cut + 1
    # Inside one long base64 run (an image, a file). Safe only if the run is
    # bounded on both sides by characters that can't extend it into another
    # token: it starts the text or follows whitespace, a quote or a bracket (not
    # '.', ':' or '@': a JWT segment, a URL password), and it ends the text or is
    # followed by one (not '@' or '.': "aaaa...@example.com" is an email and
    # "eyJAAAA....payload.sig" a JWT whose punctuation comes after the cut).
    # Anything else is ambiguous: redact the whole text.
    # A run inside URL user information may be (part of) a password, whatever
    # surrounds it; the URL pattern accepts quotes and commas there too.
    if text[start] in _BASE64_CHARACTERS and not _in_url_userinfo(text, start):
        run_start = len(text[:start].rstrip(_BASE64_CHARACTERS))
        before = text[run_start - 1] if run_start else ""
        after = _NOT_BASE64.search(text, start)
        following = after.group() if after else ""
        if (not before or before in _RUN_BOUNDARY) and (
            not following or following in _RUN_BOUNDARY
        ):
            return start
    return None


def _in_url_userinfo(text: str, index: int) -> bool:
    """Whether *index* could be inside a URL's user information: a "://" before
    it with no '/', '@' or whitespace in between."""
    scheme_end = text.rfind("://", 0, index)
    return scheme_end >= 0 and _USERINFO_END.search(text, scheme_end + 3, index) is None


def shorten(text: str, limit: int, *, cut: bool = False) -> str:
    """At most *limit* characters, ending in ``...`` when anything was dropped."""
    if len(text) <= limit and not cut:
        return text
    return text[: limit - 3] + "..."


# A sensitive name as an XML or HTML element: <password>value</password>. The value runs
# to the next '<', closing tag or not, at any length: a preview window can cut the
# closing tag off, and must not show more than full redaction would.
_ELEMENT = re.compile(r"<(?P<tag>[A-Za-z_][A-Za-z0-9_:.-]{0,63})>(?P<value>[^<]*)(?:</(?P=tag)>)?")
_LITERAL_LIMIT = 256  # longer values are kept as text: parsing them is never needed
_BEARER = re.compile(r"Bearer\s+", re.I)
_LINE_END = re.compile(r"[\r\n]")


def _literal(raw: str) -> Any:
    """The Python value *raw* spells, for sensitive()'s typed exemptions and stable
    markers, or *raw* itself. Never raises: a value it can't read stays text (and a
    sensitive one is still replaced by a marker)."""
    if raw in ("true", "false"):
        return raw == "true"
    if "\\" in raw or len(raw) > _LITERAL_LIMIT:  # an invalid escape warns; long: skip
        return raw
    try:
        with warnings.catch_warnings():  # "1abc" warns about an invalid decimal literal
            warnings.simplefilter("ignore", SyntaxWarning)
            return ast.literal_eval(raw)
    except Exception:  # noqa: BLE001 - SyntaxError, ValueError, TypeError ({[1]: 2}), ...
        return raw


def _normalize(key: str) -> str:
    return re.sub(r"[^a-z0-9]", "", key.lower())


class Redactor:
    def __init__(
        self,
        redact: bool = True,
        keys: Sequence[str] = (),
        *,
        patterns: Sequence[RedactionPattern] = (),
    ) -> None:
        if not isinstance(redact, bool):
            raise TypeError("redact must be a bool; pass custom patterns with redact_patterns")
        if isinstance(patterns, (str, bytes)) or not isinstance(patterns, Sequence):
            raise TypeError("redact_patterns must be a sequence of string regex patterns")
        for pattern in patterns:
            if not isinstance(pattern, (str, re.Pattern)) or (
                isinstance(pattern, re.Pattern) and not isinstance(pattern.pattern, str)
            ):
                raise TypeError("redact_patterns must contain strings or compiled string patterns")
        if isinstance(keys, (str, bytes)) or any(
            not isinstance(k, str) or not _normalize(k) for k in keys
        ):
            raise TypeError("redact_keys must be a sequence of nonempty strings")
        self._salt = secrets.token_bytes(32)
        self._lock = threading.RLock()
        self._markers: dict[tuple[str, str], str] = {}
        self._issued: set[str] = set()
        self.enabled = redact is not False
        self.custom_keys = {_normalize(k) for k in keys}
        self.keys = {_normalize(k) for k in _DEFAULT_KEYS} | self.custom_keys
        self.patterns = list(_PATTERNS)
        self._custom_patterns = bool(patterns)
        #: new field name, in each way a text can spell it -> the names it replaced
        self._renamed: dict[str, set[str]] = {}
        for pattern in patterns:
            try:
                compiled = re.compile(pattern)
            except re.error as exc:
                raise ProbeError(f"invalid redaction pattern {pattern!r}: {exc}") from None
            self.patterns.append(("custom", compiled))
        self.pairs = self._pairs()

    def _pairs(self) -> re.Pattern[str]:
        # Match key/value pairs in prose, JSON, and Python reprs, including quoted
        # values containing spaces. Keep the key visible to explain the removal.
        names = self.keys | {n for n in map(_normalize, self._renamed) if n}
        key_pattern = "|".join("[_-]*".join(map(re.escape, k)) for k in sorted(names))
        if self._renamed:  # whole and as written: such a name can have spaces or no a-z
            written = "|".join(map(re.escape, sorted(self._renamed, key=len, reverse=True)))
            key_pattern = rf"(?<![\w-])(?-i:(?P<renamed>{written}))|{key_pattern}"
        # Search for the suffix directly: a greedy word prefix retries from
        # every character of long nonmatching words (quadratic time).
        return re.compile(rf"""(?:{key_pattern})["']?\s*[:=]\s*""", re.I)

    def renamed(self, key: str, to: str) -> None:
        """A scenario renames the field *key* to *to*: what is sensitive under the old
        name is sensitive under the new one."""
        with self._lock:
            in_json = (json.dumps(to, ensure_ascii=plain)[1:-1] for plain in (True, False))
            for name in (to, *in_json):
                # As it is, and as a repr writes it in either kind of quotes.
                for spelling in (name, repr(name)[1:-1], repr('"' + name)[2:-1]):
                    self._renamed.setdefault(spelling, set()).add(key)
            self.pairs = self._pairs()

    def sensitive(self, key: str, value: Any = None) -> bool:
        """Whether *value* must not be shown under *key*, or under a name *key* had
        before a scenario renamed it."""
        names = [key]
        for name in names:  # grows: a field can be renamed more than once
            normalized = _normalize(name)
            for new, old in list(self._renamed.items()):
                if new == name or (normalized and normalized == _normalize(new)):
                    names += old.difference(names)
        return any(self._sensitive(name, value) for name in names)

    def _sensitive(self, key: str, value: Any) -> bool:
        normalized = _normalize(key)
        if not self.enabled:
            return False
        if any(normalized.endswith(k) for k in self.custom_keys):
            return True
        if not any(normalized.endswith(k) for k in self.keys):
            return False
        # Only exempt typed metadata with an explicit flag/count prefix. Numeric
        # passwords, tokens and custom sensitive fields remain protected.
        if type(value) is bool and normalized.startswith(("is", "has")):
            return False
        if type(value) in (int, float) and normalized.startswith(("num", "count", "total")):
            return False
        return True

    def _digest(self, value: Any) -> str:
        try:
            representation = repr(value)
        except Exception:  # A report must not stop execution for an opaque value.
            representation = (
                f"<opaque:{type(value).__module__}.{type(value).__qualname__}:{id(value)}>"
            )
        return hmac.new(
            self._salt, representation.encode("utf-8", "backslashreplace"), hashlib.sha256
        ).hexdigest()

    def marker(self, value: Any, label: str = "secret") -> str:
        """Stable per-probe identity without retaining plaintext secret values."""
        with self._lock:
            if isinstance(value, str) and value in self._issued:
                return value
            digest = self._digest(value)
            identity = (label, digest)
            if identity not in self._markers:
                stem = f"[REDACTED:{label}#{digest[:16]}"
                candidate = stem + "]"
                suffix = 2
                while candidate in self._issued:
                    candidate = f"{stem}-{suffix}]"
                    suffix += 1
                self._markers[identity] = candidate
                self._issued.add(candidate)
            return self._markers[identity]

    def _unmarked(self, text: str, transform: Callable[[str], str]) -> str:
        # Do not let a second report pass or a custom regex rewrite issued markers.
        return "".join(
            part if part in self._issued else transform(part)
            for part in re.split(r"(\[REDACTED:[a-z_]+#[0-9a-f]+(?:-\d+)?\])", text)
        )

    def text(self, text: str) -> str:
        if not self.enabled:
            return text
        try:
            return self._text(text)
        except Exception:  # noqa: BLE001 - never show text redaction couldn't finish
            return self.marker(text, "unredactable")

    def _text(self, text: str) -> str:
        with self._lock:
            # Multi-line blocks first: the key/value pass below stops a value at
            # whitespace, which would cut a PEM block's BEGIN line off its body.
            text = self._unmarked(
                text, lambda part: _PEM.sub(lambda m: self._replace(m, "private_key"), part)
            )
            parts: list[str] = []
            end = 0
            for match in self.pairs.finditer(text):
                if match.start() < end:
                    continue
                parts.append(text[end : match.end()])
                end = match.end()
                start = match.start()
                while start and (text[start - 1].isalnum() or text[start - 1] in "_-"):
                    start -= 1
                key = self._renamed and match["renamed"]
                if not key:
                    key = re.split(r"[\"'\s:=]", text[start : match.end()], maxsplit=1)[0]
                if not self.sensitive(key):
                    continue  # its value is still searched: a secret can be further in
                end = _value_end(text, match.end())
                raw_value = text[match.end() : end]
                value: Any = _literal(raw_value)
                if _SCHEME.match(text, match.end()):
                    # "Basic abc", "Digest a=b, c=d", "Token xyz": the credentials
                    # follow the scheme, up to the end of the header line. The same
                    # for any sensitive key ("secret: Basic dXNl...",
                    # "x-api-key: Token 9f8e"), not just Authorization: stopping at
                    # the first space would hide the scheme word and show the secret.
                    end = _header_end(text, match.end())
                    raw_value = value = text[match.end() : end]
                if not self.sensitive(key, value):
                    parts.append(raw_value)
                    continue
                parts.append(self.marker(value))
            parts.append(text[end:])
            text = "".join(parts)
            text = self._unmarked(text, lambda part: _ELEMENT.sub(self._element, part))
            for label, pattern in self.patterns:
                text = self._unmarked(
                    text, lambda part: pattern.sub(lambda m: self._replace(m, label), part)
                )
            return text

    def _element(self, match: re.Match[str]) -> str:
        tag, value = match["tag"], match["value"]
        if not value or not self.sensitive(tag, _literal(value)):
            return match[0]
        closing = match[0][len(tag) + 2 + len(value) :]  # "</tag>", or "" when cut off
        return f"<{tag}>{self.marker(_literal(value))}{closing}"

    def _replace(self, match: re.Match[str], label: str) -> str:
        if not match[0]:
            return ""  # a custom pattern that matches empty text must not mark gaps
        if match.re is _URL_PASSWORD:  # custom patterns always hide the whole match
            whole, (a, b) = match[0], match.span("secret")
            offset = match.start()
            return whole[: a - offset] + self.marker(match["secret"], label) + whole[b - offset :]
        return self.marker(match[0], label)

    def preview(self, text: str, limit: int) -> str:
        """Redact, then shorten to *limit* characters, without redacting all of a
        long text when only its start is shown.

        The shown part is a prefix of ``self.text(text)``, apart from marker IDs.
        It can stop early: a quoted or bracketed value that the window cuts is
        redacted to the window's end, so a preview never shows more than full
        redaction would. Custom patterns can match anything, so with them the
        whole text is redacted.
        """
        if not self.enabled:
            return shorten(text, limit)
        start = limit + _PREVIEW_MARGIN
        if self._custom_patterns or len(text) <= start:
            return shorten(self.text(text), limit)
        cut = _cut_point(text, start)
        if cut is None:  # one enormous token: no safe place to cut it
            return shorten(self.text(text), limit)
        return shorten(self.text(text[:cut]), limit, cut=True)

    def mapping(self, items: list[tuple[str, Any]]) -> dict[str, Any]:
        """Redact keys without overwriting entries, even literal marker-like keys."""
        reserved = {key for key, _ in items}
        result: dict[str, Any] = {}
        for key, value in items:
            shown = self.text(key)
            stem = shown
            suffix = 2
            while shown in result or (shown != key and shown in reserved):
                shown = f"{stem}~{suffix}"
                suffix += 1
            result[shown] = value
        return result

    def value(self, value: Any, *, renames: bool = True) -> Any:
        """Copy JSON-safe report data, filtering values and free-text keys. With
        ``renames=False`` the keys are the report's own, which no scenario renamed."""
        if not self.enabled:
            return value
        if isinstance(value, str):
            return self.text(value)
        if isinstance(value, list):
            return [self.value(v, renames=renames) for v in value]
        if isinstance(value, dict):
            # JSON keys are strings: a non-string key (a tool's {1: ...} argument) is
            # reported as its string, as json.dumps would write it.
            items = [(k if isinstance(k, str) else str(k), v) for k, v in value.items()]
            sensitive = self.sensitive if renames else self._sensitive
            return self.mapping(
                [
                    (k, self.marker(v) if sensitive(k, v) else self.value(v, renames=renames))
                    for k, v in items
                ]
            )
        return value


_SCHEME = re.compile(r"[A-Za-z][A-Za-z0-9._-]*[ \t]+\S")


def _header_end(text: str, start: int) -> int:
    """End of an Authorization value: a quoted value ends at its closing quote,
    anything else at the end of the line (an unterminated one runs to the end)."""
    if start < len(text) and text[start] in "\"'":
        return _value_end(text, start)
    found = _LINE_END.search(text, start)  # the first line end: no scan to the text's end
    return found.start() if found else len(text)


def _value_end(text: str, start: int) -> int:
    """Find a quoted, balanced container, or bare value without evaluating it.

    An unterminated quoted/container value consumes the rest conservatively.
    This also handles reprs of nested containers in answers and exceptions.
    """
    if text.startswith("[REDACTED:", start):
        close = text.find("]", start)
        return len(text) if close < 0 else close + 1
    bearer = _BEARER.match(text, start)  # in place: no copy of the rest of the text
    cursor = bearer.end() if bearer else start
    stack: list[str] = []
    quote: str | None = None
    while cursor < len(text):
        char = text[cursor]
        if quote:
            if char == "\\":
                cursor += 2
                continue
            if char == quote:
                quote = None
                if not stack:
                    return cursor + 1
        elif char in "\"'":
            quote = char
        elif char in "[{(":
            stack.append(char)
        elif char in "]})":
            if not stack:
                return cursor
            stack.pop()
            if not stack:
                return cursor + 1
        elif not stack and (char.isspace() or char in ",;"):
            return cursor
        cursor += 1
    return len(text)
