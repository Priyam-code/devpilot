"""Removes anything that looks like a token or key from text.

This is a safety net. The real protection is that the agent is never given a
secret. A secret that is written in an unusual way, for example with spaces in
it, can still get through, so a person should read every comment too.
"""

import re

from pydantic import SecretStr

REMOVED = "[secret removed]"

# Shorter values could be ordinary words.
MIN_SECRET_CHARS = 8

# Characters nobody can see. They could hide a token from the patterns below.
INVISIBLE = re.compile("[\u00ad\u200b-\u200f\u2060-\u2064\ufeff]")

PATTERNS = re.compile(
    "|".join(
        [
            r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?(?:-----END [A-Z ]*PRIVATE KEY-----|\Z)",
            r"\bgh[a-z]_[A-Za-z0-9]{16,}",  # GitHub
            r"\bgithub_pat_[A-Za-z0-9_]{16,}",  # GitHub, fine-grained
            r"\bgsk_[A-Za-z0-9]{16,}",  # Groq
            r"\bAIza[A-Za-z0-9_-]{16,}",  # Google
            r"\b[ps]k-[A-Za-z0-9_-]{16,}",  # OpenAI, Langfuse and others
            r"\bAKIA[A-Z0-9]{16}\b",  # AWS
            r"\bxox[a-z]-[A-Za-z0-9-]{10,}",  # Slack
            r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]+(?:\.[A-Za-z0-9_-]+)?",  # JWT
            r"\bBearer\s+[A-Za-z0-9._~+/-]{16,}=*",
            r"(?<=://)[^\s/:@]+:[^\s/@]+(?=@)",  # A login inside a URL
            r"\b[0-9a-fA-F]{32,}\b",  # Long hex, which also matches commit ids
            # Any long run of characters that mixes capitals, small letters and digits.
            r"(?<![\w-])(?=[\w-]*[a-z])(?=[\w-]*[A-Z])(?=[\w-]*\d)[A-Za-z0-9_-]{32,}",
        ]
    ),
    re.DOTALL,
)


def remove_secrets(text: str, settings: object) -> str:
    """Remove the app's own secrets, and anything shaped like a token or key.

    Every SecretStr in the settings counts, so new keys are covered by themselves.
    """
    text = INVISIBLE.sub("", text)
    own = [v.get_secret_value() for v in vars(settings).values() if isinstance(v, SecretStr)]
    # Longest first, in case one secret contains another.
    for secret in sorted(own, key=len, reverse=True):
        if len(secret) >= MIN_SECRET_CHARS:
            text = text.replace(secret, REMOVED)
    return PATTERNS.sub(REMOVED, text)
