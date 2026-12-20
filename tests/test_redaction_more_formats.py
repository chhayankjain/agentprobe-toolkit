"""More credential formats, values that can't be parsed, and large header-heavy text.

Every value here is fake, built from a fixed filler. Each format has a positive case
(the secret part must not survive) and, where one exists, a lookalike that must stay.
"""

from __future__ import annotations

import subprocess
import sys
import textwrap
import time
import warnings

import pytest

from agentprobe._redaction import Redactor

A = "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8S9t0"

FORMATS = [
    ("AWS STS key id", "ASIAIOSFODNN7EXAMPLE", "IOSFODNN7EXAMPLE"),
    ("Groq", "gsk_" + A, A),
    ("Cerebras", "csk-" + A, A),
    ("PyPI token", "pypi-AgEIcHlwaS5vcmcCJ" + A, A),
    ("GitLab token", "glpat-" + A[:20], A[:20]),
    ("npm token", "npm_" + A[:36], A[:36]),
    ("SendGrid", "SG." + A[:22] + "." + A, A),
    ("Azure SAS signature", "https://acct.blob.core.windows.net/c/b?sv=2022&sig=" + A, A),
    (
        "S3 presigned signature",
        "https://b.s3.amazonaws.com/k?X-Amz-Signature=" + A.lower(),
        A.lower(),
    ),
    ("subscription key header", "Ocp-Apim-Subscription-Key: " + A[:32], A[:32]),
    ("access_key field", "access_key=" + A, A),
    ("secret_key field", '{"secret_key": "' + A + '"}', A),
    ("client_key field", "client_key: " + A, A),
    ("session id cookie", "Cookie: sessionid=" + A, A),
    ("XML element", "<password>hunter2pw</password>", "hunter2pw"),
    ("XML element, namespaced name", "<db:api_key>" + A + "</db:api_key>", A),
    ("URL password with '@'", "mysql://root:p@ssw0rd@localhost/db", "ssw0rd"),
]


@pytest.mark.parametrize(("name", "text", "secret"), FORMATS, ids=[f[0] for f in FORMATS])
def test_the_secret_part_is_redacted(name, text, secret):
    out = Redactor().text(text)
    assert secret not in out, out
    assert "[REDACTED:" in out


@pytest.mark.parametrize(
    "text",
    [
        "<title>Weekly report</title>",  # an element whose name isn't sensitive
        "<signature></signature>",  # empty
        "gsk_short",  # too short to be a key
        "npm_install is a command",
        "SG.short.parts",
        "https://example.com/docs/page?lang=en",
        "user@example.com",  # emails are redacted as emails, but no URL password here
    ],
)
def test_lookalikes_stay(text):
    out = Redactor().text(text)
    if "@" in text:
        assert "[REDACTED:email" in out
    else:
        assert out == text


@pytest.mark.parametrize(
    "text",
    [
        "token={[1]: 2}",  # literal_eval raised TypeError
        "token=" + "-" * 200_000 + "1",  # raised MemoryError / RecursionError
        "token=" + "[" * 5_000,
        "password=" + "(" * 100_000,
        "secret={1: 2",
        "api_key=1abc",  # SyntaxWarning noise
    ],
)
def test_values_that_cant_be_parsed_are_still_replaced(text):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = Redactor().text(text)
    assert out.split("=", 1)[1].startswith("[REDACTED:")


def test_redaction_never_raises_and_never_returns_what_it_couldnt_check(monkeypatch):
    r = Redactor()

    def broken(text):
        raise RuntimeError("bug")

    monkeypatch.setattr(r, "_text", broken)
    out = r.text("password=hunter2pw")
    assert out.startswith("[REDACTED:unredactable#") and "hunter2pw" not in out


def test_an_unparsable_answer_doesnt_abort_a_session_with_a_report(tmp_path):
    test = tmp_path / "test_case.py"
    test.write_text(
        textwrap.dedent(
            """
            def test_one(probe):
                probe.run(lambda q: "token={[1]: 2}", "q").assert_no_crash()

            def test_two(probe):
                probe.run(lambda q: "ok", "q").assert_no_crash()
            """
        )
    )
    done = subprocess.run(
        [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "--agentprobe-report=r.json"],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        timeout=120,
    )
    assert done.returncode == 0, done.stdout + done.stderr
    assert "2 passed" in done.stdout
    assert (tmp_path / "r.json").read_text().count('"outcome": "passed"') == 2


@pytest.mark.parametrize(
    "unit",
    ["Authorization: Basic dXNlcjpodW50ZXIy\n", "x Authorization: Bearer ", "token=1 "],
    ids=["header lines", "bearer runs", "short pairs"],
)
def test_header_heavy_text_scales_linearly(unit):
    r = Redactor()

    def seconds(n: int) -> float:
        text = unit * (n // len(unit))
        best = float("inf")
        for _ in range(3):
            started = time.perf_counter()
            r.text(text)
            best = min(best, time.perf_counter() - started)
        return best

    small, large = seconds(200_000), seconds(800_000)
    # Four times the text: about four times the time if linear, sixteen if quadratic.
    assert large < max(small * 8, 0.05), (small, large)


@pytest.mark.parametrize(
    "text",
    [
        "<password>" + "x" * 5_000 + "</password>",  # longer than any fixed bound
        "<password>hunter2pw",  # closing tag cut off
        "<password>hunter2pw " + "y " * 3_000 + "</password>",  # cut off by a preview
    ],
    ids=["oversized", "unterminated", "long"],
)
def test_xml_values_are_redacted_at_any_length_and_when_cut_off(text):
    r = Redactor()
    secret = "x" * 5_000 if "xxx" in text else "hunter2pw"
    assert secret not in r.text(text)
    assert secret not in r.preview(text, 40)


@pytest.mark.parametrize(("name", "text", "secret"), FORMATS, ids=[f[0] for f in FORMATS])
def test_previews_never_show_a_format_that_full_redaction_hides(name, text, secret):
    r = Redactor()
    filler = "word " * 2_000
    for padded in (text + " " + filler, filler + text + " " + filler, filler + text):
        for limit in (20, 200, len(filler) + len(text) // 2, len(padded)):
            assert secret not in r.preview(padded, limit), (name, limit)


# The full inventory: every format checked for 1.9.2, with what's expected. Add a row
# when a format is added or a gap is found; the known gaps are asserted so a change in
# them is noticed either way.
INVENTORY = [
    ("OpenAI sk-proj", "key sk-proj-" + A, A),
    ("OpenAI service account", "sk-svcacct-" + A, A),
    ("Anthropic", "sk-ant-api03-" + A, A),
    ("OpenRouter", "sk-or-v1-" + A, A),
    ("GitHub ghp_", "ghp_" + A[:36], A[:36]),
    ("GitHub Actions ghs_", "token ghs_" + A[:36], A[:36]),
    ("GitHub fine-grained", "github_pat_11ABCDE_" + A, A),
    ("AWS AKIA key id", "AKIAIOSFODNN7EXAMPLE", "IOSFODNN7EXAMPLE"),
    (
        "AWS secret, named",
        "aws_secret_access_key=wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY",
        "wJalr",
    ),
    ("Bearer header", "Authorization: Bearer abc.def.ghi-" + A, A),
    ("Basic header", "Authorization: Basic dXNlcjpodW50ZXIy", "dXNlcjpodW50ZXIy"),
    ("x-api-key header", "x-api-key: " + A, A),
    ("JWT", "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjMifQ.c2lnbmF0dXJlLXNlY3JldA", "c2lnbmF0dXJl"),
    ("URL password", "postgres://app:hunter2pw@db.internal:5432/x", "hunter2pw"),
    ("URL password with '/'", "redis://:hunter/2pw@cache.internal:6379", "hunter/2pw"),
    ("query api_key", "GET https://api.x.com/v1?api_key=" + A + "&q=1", A),
    ("JSON password", '{"password": "hunter2pw"}', "hunter2pw"),
    ("repr password", "{'db_password': 'hunter2pw'}", "hunter2pw"),
    ("YAML password", "password: hunter2pw", "hunter2pw"),
    ("env-style", "OPENAI_API_KEY=" + A, A),
    ("Slack", "xoxb-1234567890-" + A, A),
    ("Stripe", "sk_live_" + A, A),
    ("Google", "AIzaSyD" + A[:32], A[:32]),
    ("Hugging Face", "hf_" + A, A),
    (
        "PEM",
        "-----BEGIN RSA PRIVATE KEY-----\nMIIEowIBAAKCAQEA" + A + "\n-----END RSA PRIVATE KEY-----",
        A,
    ),
    ("Cookie header", "Cookie: session=" + A, A),
    *FORMATS,
]
# No shape and no sensitive name: pattern-based redaction can't tell these from text.
KNOWN_GAPS = [
    ("AWS secret, bare", "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY", "wJalrXUtnFEMI"),
    ("key with no prefix", "MISTRAL key is " + A[:32], A[:32]),
    ("password in prose", "the password is hunter2pw", "hunter2pw"),
]


def test_the_inventory_has_every_checked_format():
    assert len(INVENTORY) + len(KNOWN_GAPS) == 46
    assert len({name for name, _, _ in INVENTORY + KNOWN_GAPS}) == 46


@pytest.mark.parametrize(("name", "text", "secret"), INVENTORY, ids=[f[0] for f in INVENTORY])
def test_every_inventoried_format_is_redacted(name, text, secret):
    assert secret not in Redactor().text(text)


@pytest.mark.parametrize(("name", "text", "secret"), KNOWN_GAPS, ids=[g[0] for g in KNOWN_GAPS])
def test_known_gaps_are_documented(name, text, secret):
    assert secret in Redactor().text(text)  # if this starts failing, move it to INVENTORY
