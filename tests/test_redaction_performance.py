"""Redaction stays linear and previews stay cheap on large, realistic values.

Found in review of main @75c062e: the email and JWT patterns started a match at
every word boundary, so base64 (where '+' and '/' make a boundary at almost every
character) took quadratic time (0.43 s for 100 KB, minutes for an image), and
previews of whitespace-free values (minified JSON, base64) fell back to redacting
the whole value inside the run.
"""

import base64
import json
import os
import time

import pytest

from agentprobe._redaction import Redactor
from agentprobe.testing import probe

R = Redactor()


@pytest.mark.parametrize(
    ("name", "text"),
    [
        ("base64", base64.b64encode(os.urandom(750_000)).decode()),
        ("email-like run", "a+" * 500_000),
        ("dotted run", "a." * 500_000),
        ("JWT-like run", "eyJ-" * 250_000),
        ("many @", "a@" * 500_000),
    ],
)
def test_full_redaction_is_linear(name, text):
    started = time.perf_counter()
    R.text(text)
    assert time.perf_counter() - started < 1.5, name  # minutes before the fix


def _values():
    rows = [{"id": i, "name": f"item{i}", "tags": ["a", "b"]} for i in range(120_000)]
    return {
        "minified JSON": json.dumps(rows, separators=(",", ":")),
        "base64": base64.b64encode(os.urandom(3_750_000)).decode(),
        "JSON with spaces": json.dumps(rows),
    }


@pytest.mark.parametrize("name", ["minified JSON", "base64", "JSON with spaces"])
def test_large_tool_values_add_little_run_time(name):
    big = _values()[name]
    timings = {}
    for redact in (False, True):
        with probe(enforce=False, redact=redact) as p:
            fetch = p.wrap({"fetch": lambda: big})["fetch"]
            upload = p.wrap({"upload": lambda data: "ok"})["upload"]
            result = p.run(lambda _: (fetch(), upload(big), "done")[2], "q")
            timings[redact] = result.elapsed_ms
    assert timings[True] - timings[False] < 200, (name, timings)


def test_emails_in_reprs_keep_their_quotes_and_markers():
    plain = R.text("alice@example.com")
    assert R.text("'alice@example.com'") == f"'{plain}'"
    assert R.text("{'to': 'alice@example.com'}") == f"{{'to': '{plain}'}}"


def test_a_cut_inside_a_base64_run_keeps_api_keys_hidden():
    key = "sk-" + base64.b64encode(os.urandom(30_000)).decode().replace("+", "a").replace("/", "b")
    for prefix in ("", "x " * 100, "'"):
        shown = R.preview(prefix + key + " tail", 500)
        assert "sk-" not in shown.replace("[REDACTED", ""), prefix[:5]


def test_a_jwt_with_a_huge_segment_is_not_cut_inside_it():
    """The run after '.' is a JWT segment: cutting it would break the match."""
    jwt = "eyJhbGciOiJIUzI1NiJ9." + "A" * 200_000 + ".sig"
    for prefix in ("", "token ", "x" * 300 + " "):
        # No whitespace after the JWT, so the base64-run cut is what's tested.
        shown = R.preview(prefix + jwt, 500)
        assert "eyJhbGci" not in shown, prefix[:5]


@pytest.mark.parametrize(
    "secret",
    [
        "a" * 6000 + "@example.com",  # review of #140: an email's '@' after the cut
        "eyJ" + "A" * 6000 + ".payload.signature",  # a JWT's first '.' after the cut
        "b" * 6000 + ".c@example.com",
        "user" + "x" * 6000 + "%2Btag@example.com",
    ],
    ids=["email", "jwt-first-segment", "email-dotted-local", "email-percent"],
)
@pytest.mark.parametrize("prefix", ["", "'", "see "])
def test_long_runs_that_continue_into_a_token_are_not_cut(secret, prefix):
    # Nothing after the secret: a later whitespace cut would bypass the run check.
    text = prefix + secret
    full = R.text(text)
    assert secret[:12] not in full  # full redaction hides it...
    shown = R.preview(text, 500)
    assert secret[:12] not in shown  # ...and so must the preview
    with probe(enforce=False) as p:
        result = p.run(lambda _: text, "q")
        with pytest.raises(AssertionError) as failed:
            result.assert_answer_contains("missing")
    assert secret[:12] not in result.summary() and secret[:12] not in str(failed.value)


# Not '{' or '}': an email local part may contain them, so a run followed by one is
# redacted in full (still linear). In JSON, base64 is followed by '"'.
@pytest.mark.parametrize("following", ["", " ", "'", '"', ",", ";", ")", "]", ">", "\n"])
def test_bounded_base64_runs_are_still_cut_cheaply(following):
    blob = base64.b64encode(os.urandom(3_000_000)).decode()
    text = "'" + blob + following
    started = time.perf_counter()
    R.preview(text, 500)
    assert time.perf_counter() - started < 0.15, repr(following)
