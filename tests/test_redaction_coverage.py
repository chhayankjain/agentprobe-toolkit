"""Credential formats and key names the first redaction release missed (review of
main @85342bd), and guards for custom patterns and very large arguments."""

import functools
import json
import re
import time

import pytest

from agentprobe._redaction import Redactor
from agentprobe.testing import probe

R = Redactor()
PEM = (
    "-----BEGIN RSA PRIVATE KEY-----\nMIIEpAIBAAKCAQEAs3cr3tKeyMaterialLine1\n"
    "c2Vjb25kTGluZU9mS2V5TWF0ZXJpYWw=\n-----END RSA PRIVATE KEY-----"
)


@pytest.mark.parametrize(
    ("text", "secret"),
    [
        ("Authorization: Basic dXNlcjpwYXNzd29yZA==", "dXNlcjpwYXNzd29yZA"),
        ("Authorization: Token abcdef123456", "abcdef123456"),
        ("authorization=Digest username=x, response=6629fae4", "6629fae4"),
        ("Proxy-Authorization: Basic cHJveHk6c2VjcmV0", "cHJveHk6c2VjcmV0"),
        ("{'Authorization': 'Basic dXNlcjpwYXNz'}", "dXNlcjpwYXNz"),
        ("headers: Authorization: ApiKey k3y-v4lue-123", "k3y-v4lue-123"),
    ],
)
def test_authorization_with_any_scheme(text, secret):
    out = R.text(text)
    assert secret not in out, out
    assert "[REDACTED:" in out


@pytest.mark.parametrize(
    ("text", "secret"),
    [
        ("password: Basic s3cr3tvalue", "s3cr3tvalue"),
        ("secret: Basic dXNlcjpwYXNzd29yZA==", "dXNlcjpwYXNzd29yZA"),
        ("x-api-key: Token 9f8e7d6c5b4a", "9f8e7d6c5b4a"),
        ("client_secret: Digest username=x, response=6629fae4", "6629fae4"),
        ("{'secret': 'Basic dXNlcjpwYXNz'}", "dXNlcjpwYXNz"),
    ],
)
def test_other_sensitive_keys_with_a_scheme_hide_the_credential(text, secret):
    """Before 1.8 only Authorization took the whole value; any other sensitive key
    stopped at the first space and showed the credential after the scheme word."""
    out = R.text(text)
    assert secret not in out, out
    assert "[REDACTED:" in out


def test_a_scheme_value_is_hidden_only_to_the_end_of_its_line_or_quote():
    assert R.text("secret: Basic xyz\nnext=ok").endswith("\nnext=ok")
    # A value with letters outside a-f: the redaction marker's hex hash could contain "abc".
    out = R.text("{'secret': 'Basic xyz', 'mode': 'fast'}")
    assert "'mode': 'fast'" in out and "xyz" not in out


@pytest.mark.parametrize("text", ["note: Basic plan selected", "max_tokens: Basic 5"])
def test_a_scheme_word_under_a_harmless_key_is_kept(text):
    assert R.text(text) == text


@pytest.mark.parametrize(
    "text",
    [
        PEM,
        PEM.replace("RSA PRIVATE", "PRIVATE"),
        PEM.replace("RSA PRIVATE", "OPENSSH PRIVATE"),
        PEM.replace("RSA PRIVATE", "EC PRIVATE"),
        "key = " + PEM.split("-----END")[0],  # truncated: no END line
        json.dumps({"config": PEM}),  # escaped newlines
    ],
)
def test_pem_private_key_blocks(text):
    out = R.text(text)
    assert "MIIEpAIBAAKCAQEAs3cr3t" not in out and "c2Vjb25kTGluZU9m" not in out, out


def test_public_certificates_are_not_private_keys():
    cert = "-----BEGIN CERTIFICATE-----\nMIIBszCCAVmgAwIBAgIUQ\n-----END CERTIFICATE-----"
    assert R.text(cert) == cert


@pytest.mark.parametrize(
    ("text", "secret"),
    [
        ("postgres://alice:s3cret@db.internal:5432/app", "s3cret"),
        ("redis://:p4ss-w0rd@cache:6379/0", "p4ss-w0rd"),
        ("https://user:tok%40en@example.com/path", "tok%40en"),
        ("amqp://guest:gu3st@rabbit/", "gu3st"),
    ],
)
def test_passwords_in_urls(text, secret):
    out = R.text(text)
    assert secret not in out, out
    assert "://" in out and "@" in out  # host and scheme stay readable


def test_urls_without_passwords_are_unchanged():
    for url in ("https://example.com/a?b=c", "postgres://alice@db/app", "http://host:8080/x"):
        assert R.text(url) == url


@pytest.mark.parametrize(
    "key",
    [
        "passwd",
        "pwd",
        "passphrase",
        "credentials",
        "credential",
        "passwords",
        "secrets",
        "api_keys",
        "auth",
        "ssn",
        "db_password",
        "user_passwd",
    ],
)
def test_more_sensitive_key_names(key):
    assert "hunter2" not in R.text(f"{key}=hunter2")
    assert R.value({key: "hunter2"})[key].startswith("[REDACTED:")


@pytest.mark.parametrize("key", ["bypass", "compass", "author", "passenger", "tokenizer"])
def test_ordinary_names_are_not_sensitive(key):
    assert R.value({key: "visible"}) == {key: "visible"}


def test_token_usage_counts_stay_visible():
    usage = {"prompt_tokens": 12, "completion_tokens": 30, "max_tokens": 100}
    assert R.value(usage) == usage


def test_custom_pattern_that_matches_empty_text_does_not_explode():
    out = Redactor(patterns=[r"\d*"]).text("abc 123 def")
    assert out.count("[REDACTED:") == 1 and "abc" in out and "def" in out, out


def test_large_string_arguments_are_previewed_in_the_snapshot(monkeypatch):
    big = "word " * 400_000 + "alice@example.com"  # 2 MB
    # What's scanned, not how long it took (a time limit fails at random on busy CI
    # runners): only a preview of the argument is redacted, never all 2 MB.
    scanned: list[int] = []
    text = Redactor._text

    def recording(self, value):
        scanned.append(len(value))
        return text(self, value)

    monkeypatch.setattr(Redactor, "_text", recording)
    with probe(enforce=False) as p:
        tool = p.wrap({"t": lambda x: 1})["t"]
        result = p.run(lambda _: (tool(big), "ok")[1], "q")
        result.assert_called_with("t", big)  # exact copies keep the full value
    shown = result.calls[0].args[0]
    assert len(shown) < 11_000 and f"({len(big)} chars)" in shown
    assert result.calls[0].raw_args[0] is big
    assert scanned and max(scanned) < 100_000, max(scanned)  # was the whole 2 MB


def test_secrets_in_previewed_arguments_stay_hidden():
    big = "x" * 9_990 + " sk-" + "a" * 30 + " " + "y" * 20_000
    with probe(enforce=False) as p:
        tool = p.wrap({"t": lambda x: 1})["t"]
        result = p.run(lambda _: (tool(big), "ok")[1], "q")
    assert "sk-aaa" not in json.dumps(result.calls[0].to_dict())


def test_redaction_keeps_markers_parseable():
    out = R.text("Authorization: Basic abc postgres://a:b@h " + PEM)
    assert all(
        re.fullmatch(r"\[REDACTED:[a-z_]+#[0-9a-f]+(?:-\d+)?\]", m)
        for m in re.findall(r"\[REDACTED[^\]]*\]", out)
    )


def test_new_patterns_stay_linear():
    for text in (
        "-----BEGIN PRIVATE KEY-----" + "A" * 500_000,
        "a://" + "b" * 500_000 + ":" + "c" * 500_000,
        "Authorization: " + "x " * 250_000,
    ):
        started = time.perf_counter()
        R.text(text)
        assert time.perf_counter() - started < 1.0


@pytest.mark.parametrize("prefix", ['"token": ', "password=", "Authorization: ", "secret: "])
def test_pem_block_after_a_sensitive_key(prefix):
    """Found by the preview property test: the key/value pass cut the BEGIN line
    off at its first space, so the PEM pattern no longer matched the body."""
    out = R.text(prefix + PEM)
    assert "MIIEpAIBAAKCAQEAs3cr3t" not in out and "c2Vjb25kTGluZU9m" not in out, out


@pytest.mark.parametrize("char", list(',;()[]<>"\\'))
def test_long_url_password_with_punctuation_never_leaks_through_a_preview(char):
    """Review of #137: previews were cut at punctuation, and URL passwords can
    contain it; a cut before the closing @ stopped the password from matching."""
    text = "postgres://alice:" + "a" * 5000 + char + "b" * 100 + "@db/app"
    with probe(enforce=False) as p:
        result = p.run(lambda _: text, "q")
        with pytest.raises(AssertionError) as failed:
            result.assert_answer_contains("missing")
    for shown in (result.summary(), str(failed.value), Redactor().preview(text, 500)):
        assert "aaaaaaaa" not in shown, shown[:200]


def test_custom_pattern_with_a_group_named_secret_hides_the_whole_match():
    """Review of #137: only the built-in URL pattern replaces just its password."""
    custom = Redactor(patterns=[r"customer-(?P<secret>\d+)-[A-Z]+"])
    out = custom.text("ref customer-12345-CONFIDENTIAL end")
    assert "customer-" not in out and "CONFIDENTIAL" not in out and "12345" not in out
    assert out.startswith("ref [REDACTED:custom#") and out.endswith("] end")


class _Text(str):
    pass


@pytest.mark.parametrize(
    "text",
    ['{"password": "it\'s \\"horse-staple"}', '{"password": "a\\"horse-staple"}'],
    ids=["both kinds of quotes", "a backslash"],
)
@pytest.mark.parametrize(
    "shape",
    [
        str,
        _Text,
        lambda s: {"note": s},
        lambda s: {s: "note"},
        lambda s: [{"parts": (s,)}],
        lambda s: {s},
        lambda s: functools.reduce(lambda inner, _: [inner], range(18), s),
    ],
    ids=["text", "subclass", "dict", "key", "nested", "set", "deep"],
)
def test_a_secret_in_text_that_a_repr_escapes_is_hidden_whole(shape, text):
    with probe(enforce=False) as p:
        tool = p.wrap({"fetch": lambda: shape(text)})["fetch"]
        result = p.run(lambda q: tool(), "q")
    assert result.raw_output == shape(text)
    assert "horse-staple" not in json.dumps(result.to_dict()) + result.summary()
