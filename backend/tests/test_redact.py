"""Tests for the filter that removes secrets from text."""

from types import SimpleNamespace

import pytest
from pydantic import SecretStr

from app.redact import REMOVED, remove_secrets

# Put together here, so that no tool mistakes this file for a real leak.
RANDOM = "a1B2c3D4" * 5
SECRETS = {
    "github": "ghp_" + RANDOM,
    "github_server": "ghs_" + RANDOM,
    "github_fine_grained": "github_pat_" + "11ABC_" + RANDOM,
    "groq": "gsk_" + RANDOM,
    "google": "AIza" + RANDOM[:35],
    "openai": "sk-proj-" + RANDOM,
    "langfuse": "pk-lf-12345678-1234-1234-1234-123456789abc",
    "aws": "AKIA" + "ABCD1234" * 2,
    "slack": "xoxb-" + "123456789-abcdef",
    "jwt": "eyJ" + "hbGciOiJIUzI1" + ".eyJzdWIi.c2ln",
    "bearer": "Bearer " + "abcdefgh.12345678",
    "hex": "0123abcd" * 8,
    "unknown_kind": RANDOM,
    "private_key": "-----BEGIN RSA PRIVATE KEY-----\nMIIabc\n-----END RSA PRIVATE KEY-----",
    "unfinished_private_key": "-----BEGIN PRIVATE KEY-----\nMIIabc",
}
NONE = SimpleNamespace()


@pytest.mark.parametrize("secret", SECRETS.values(), ids=SECRETS)
@pytest.mark.parametrize("around", ["Here: {}", "`{}`", '"{}"', "key={}", "({})\n"])
def test_secrets_are_removed(secret, around):
    text = remove_secrets(around.format(secret), NONE)
    assert REMOVED in text
    assert secret not in text and "MIIabc" not in text


def test_login_in_a_url():
    text = remove_secrets("postgresql://admin:hunter2@db:5432/app", NONE)
    assert text == f"postgresql://{REMOVED}@db:5432/app"


def test_hidden_characters_do_not_help():
    split = SECRETS["github"].replace("_", "_\u200b").replace("B2", "B\u20602")
    assert remove_secrets(split, NONE) == REMOVED


def test_own_secrets_are_removed_whatever_they_look_like():
    settings = SimpleNamespace(
        a=SecretStr("plainwords"),
        b=SecretStr("plainwords-and-more"),
        empty=SecretStr(""),
        short=SecretStr("dev"),
        name="not-a-secret",
    )
    text = "plainwords-and-more, plainwords, dev, not-a-secret"
    assert remove_secrets(text, settings) == f"{REMOVED}, {REMOVED}, dev, not-a-secret"


@pytest.mark.parametrize(
    "text",
    [
        "Use a list of keys: `URLSafeTimedSerializer(['old', 'new'])`.",
        "token = serializer.dumps(value); serializer.loads(token, max_age=604800)",
        "- `src/itsdangerous/url_safe.py`",
        "`TimedJSONWebSignatureSerializer.load_payload` was removed in 2.1.0",
        "test_that_python_3_keeps_very_long_names_working_everywhere",
        "See https://github.com/ada/demo/issues/7 and commit 672971d",
        "Pass secret_key, or set SECRET_KEY. The word Bearer is fine too.",
    ],
)
def test_normal_text_is_kept(text):
    assert remove_secrets(text, NONE) == text
