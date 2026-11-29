"""Systematic check of preview cut points against every supported secret shape.

For each printable ASCII character placed right before or right after a long
run, a preview must never show a secret prefix that full redaction hides. Found
by review of #140: '{' and '}' were treated as run boundaries, but an email's
local part may contain them ("aaaa...{tag}@example.com").
"""

import string

import pytest

from agentprobe._redaction import Redactor

R = Redactor()
RUN = "a" * 6000
CHARACTERS = [c for c in string.printable if c not in "\x0b\x0c"]

# (name, build(run, c) -> text whose secret starts at the first character)
SHAPES = [
    ("email, c then local part", lambda run, c: run + c + "tag@example.com"),
    ("email, c then @", lambda run, c: run + c + "@example.com"),
    ("jwt first segment", lambda run, c: "eyJ" + run + c + "x.payload.sig"),
    ("jwt c then dot", lambda run, c: "eyJ" + run + c + ".payload.sig"),
    ("api key", lambda run, c: "sk-" + run + c),
    ("github token", lambda run, c: "ghp_" + run + c),
    ("bearer", lambda run, c: "Bearer " + run + c),
]


@pytest.mark.parametrize(("name", "build"), SHAPES, ids=[s[0] for s in SHAPES])
@pytest.mark.parametrize("before", ["", " ", "'", '"', "(", "[", "{", "<", ","])
def test_no_character_after_a_run_lets_a_preview_show_a_hidden_secret(name, build, before):
    leaks = []
    for c in CHARACTERS:
        text = before + build(RUN, c)
        secret_start = text[len(before) : len(before) + 12]
        if secret_start in R.text(text):
            continue  # full redaction doesn't hide it either: not a preview leak
        if secret_start in R.preview(text, 500):
            leaks.append(c)
    assert leaks == [], f"{name}: preview shows the secret when the run is followed by {leaks!r}"


@pytest.mark.parametrize("c", CHARACTERS)
def test_no_character_before_a_run_lets_a_preview_cut_a_token_tail(c):
    """A run right after c may be a token's tail (a JWT segment)."""
    text = "eyJhbGciOiJIUzI1NiJ9" + c + RUN + ".sig"
    if "eyJhbGciOiJI" not in R.text(text):
        assert "eyJhbGciOiJI" not in R.preview(text, 500), repr(c)


PASSWORD = "PwStart" + "a" * 6000  # distinctive start; the scheme and user stay visible


@pytest.mark.parametrize("before", CHARACTERS)
@pytest.mark.parametrize("after", [",", '"', " ", ")", ";", "'", "]", ">"])
def test_a_long_url_password_never_leaks_whatever_surrounds_it(before, after):
    """Review of #140: 'postgres://alice:"aaaa...,tail@db/app' showed the
    password's start, because the base64 cut ignored URL context. Checks a
    distinctive part of the password, not the URL's visible start."""
    text = "postgres://alice:" + before + PASSWORD + after + "tail@db/app"
    if "PwStart" in R.text(text):
        return  # not a URL password to full redaction either
    assert "PwStart" not in R.preview(text, 500), (repr(before), repr(after))


def test_the_reported_url_password_case():
    text = 'postgres://alice:"' + "a" * 6000 + ",tail@db/app"
    assert "a" * 20 not in R.text(text)
    assert "a" * 20 not in R.preview(text, 500)


def test_no_token_pattern_match_contains_a_run_boundary():
    """A boundary character must never be part of a match, so a token can't
    continue across it (a match may start right after one)."""
    from agentprobe._redaction import _PATTERNS, _RUN_BOUNDARY

    for c in _RUN_BOUNDARY:
        for text in (
            "a" * 30 + c + "b" * 30 + "@example.com",
            "eyJ" + "a" * 30 + c + "b" * 30 + ".x.y",
            "sk-" + "a" * 30 + c + "b" * 30,
            "ghp_" + "a" * 30 + c + "b" * 30,
            "Bearer " + "a" * 30 + c + "b" * 30,
        ):
            for label, pattern in _PATTERNS:
                if label == "bearer" and c.isspace():
                    continue  # "Bearer<space>token": whitespace inside is the pattern itself
                for match in pattern.finditer(text):
                    assert c not in match.group()[len("Bearer ") if label == "bearer" else 0 :], (
                        label,
                        repr(c),
                    )
