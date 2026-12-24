"""The LLM layer: chat through Groq, embeddings through Gemini.

Both providers offer OpenAI-compatible endpoints, so the same SDK talks to each.
"""

import logging
import math
import random
import time
from collections.abc import Callable
from functools import lru_cache
from typing import TypeVar

from openai import OpenAI, OpenAIError, RateLimitError
from openai.types.chat import ChatCompletionMessageParam

from app import tracing, usage
from app.config import EMBED_DIMENSIONS, get_settings

logger = logging.getLogger(__name__)

T = TypeVar("T")

REQUEST_TIMEOUT_SECONDS = 60
HEALTH_TIMEOUT_SECONDS = 20

EMBED_BATCH_SIZE = 50

EMBED_MAX_TRIES = 5
FIRST_RETRY_DELAY_SECONDS = 4
MAX_RETRY_DELAY_SECONDS = 60


class LLMError(Exception):
    """A setting is missing, or a provider sent back something unusable."""


def _require(name: str, value: str) -> str:
    if not value:
        raise LLMError(f"{name} is not set in .env")
    return value


@lru_cache
def _groq_client() -> OpenAI:
    settings = get_settings()
    # The SDK's own retries (two, with backoff) stay on for chat.
    return OpenAI(
        api_key=_require("GROQ_API_KEY", settings.groq_api_key.get_secret_value()),
        base_url=settings.groq_base_url,
        timeout=REQUEST_TIMEOUT_SECONDS,
        http_client=usage.http_client("groq"),
    )


@lru_cache
def _gemini_client() -> OpenAI:
    settings = get_settings()
    return OpenAI(
        api_key=_require("GEMINI_API_KEY", settings.gemini_api_key.get_secret_value()),
        base_url=settings.gemini_base_url,
        timeout=REQUEST_TIMEOUT_SECONDS,
        http_client=usage.http_client("gemini"),
        # _retry_on_429 handles retries. Leaving the SDK's on would multiply them.
        max_retries=0,
    )


def chat(messages: list[ChatCompletionMessageParam]) -> str:
    """Send a conversation to the model for /ask and return its reply."""
    model = _require("ASK_MODEL or CHAT_MODEL", get_settings().ask_model)
    return _chat(_groq_client(), model, messages)


def _chat(
    client: OpenAI, model: str, messages: list[ChatCompletionMessageParam]
) -> str:
    with tracing.span("chat", "generation", model=model, input=messages) as step:
        response = client.chat.completions.create(model=model, messages=messages)
        text = response.choices[0].message.content or ""
        step.update(output=text, usage=getattr(response, "usage", None))
    return text


def embed(texts: list[str]) -> list[list[float]]:
    """Return one vector per text, in the same order as the input."""
    vectors: list[list[float]] = []
    for start in range(0, len(texts), EMBED_BATCH_SIZE):
        batch = texts[start : start + EMBED_BATCH_SIZE]
        vectors.extend(_embed_batch(_gemini_client(), batch, EMBED_MAX_TRIES))
    return vectors


def _embed_batch(client: OpenAI, texts: list[str], max_tries: int) -> list[list[float]]:
    model = _require("EMBED_MODEL", get_settings().embed_model)
    with tracing.span("embed", "embedding", model=model, input=texts) as step:
        response = _retry_on_429(
            lambda: client.embeddings.create(
                model=model,
                input=texts,
                dimensions=EMBED_DIMENSIONS,
                encoding_format="float",
            ),
            max_tries,
        )
        count = len(response.data)
        # The numbers themselves would only fill up the trace.
        step.update(output=f"{count} vectors", usage=getattr(response, "usage", None))
        # A missing vector would silently pair the rest with the wrong texts.
        if count != len(texts):
            raise LLMError(f"Sent {len(texts)} texts but got {count} vectors")
    return [_normalize(item.embedding) for item in response.data]


def _normalize(vector: list[float]) -> list[float]:
    """Scale a vector to length 1. Gemini doesn't do this for shortened vectors."""
    length = math.hypot(*vector)
    return [value / length for value in vector] if length else vector


def _retry_on_429(call: Callable[[], T], max_tries: int) -> T:
    """Run call(), waiting longer after each 429 until max_tries is reached."""
    attempt = 1
    while True:
        try:
            return call()
        except RateLimitError as exc:
            if attempt >= max_tries:
                raise
            delay = _retry_delay(exc, attempt)
            logger.warning(
                "Rate limited on try %d of %d, waiting %.1fs", attempt, max_tries, delay
            )
            time.sleep(delay)
            attempt += 1


def _retry_delay(exc: RateLimitError, attempt: int) -> float:
    """Use the server's Retry-After if it sent one, else 4s, 8s, 16s, 32s."""
    try:
        delay = float(exc.response.headers.get("retry-after", ""))
    except ValueError:
        delay = 0
    if not delay > 0:
        delay = FIRST_RETRY_DELAY_SECONDS * 2 ** (attempt - 1)
    # The random extra stops several callers from all retrying at once.
    return min(delay, MAX_RETRY_DELAY_SECONDS) + random.uniform(0, 1)


def check_chat() -> str | None:
    """Check that CHAT_MODEL answers. Return None if it does, else the error."""
    return _check_model("CHAT_MODEL", get_settings().chat_model)


def check_subagent() -> str | None:
    """Check that SUBAGENT_MODEL answers. Return None if it does, else the error."""
    return _check_model("SUBAGENT_MODEL", get_settings().subagent_model)


def _check_model(name: str, model: str) -> str | None:
    """Make one tiny chat call."""
    try:
        _require(name, model)
        client = _groq_client().with_options(
            max_retries=0, timeout=HEALTH_TIMEOUT_SECONDS
        )
        _chat(client, model, [{"role": "user", "content": "Reply with: ok"}])
    except (OpenAIError, LLMError) as exc:
        return safe_message(exc)
    return None


def check_embeddings() -> tuple[int | None, str | None]:
    """Make one tiny embedding call. Return (vector size, error message)."""
    try:
        client = _gemini_client().with_options(timeout=HEALTH_TIMEOUT_SECONDS)
        [vector] = _embed_batch(client, ["ok"], max_tries=1)
    except (OpenAIError, LLMError) as exc:
        return None, safe_message(exc)
    return len(vector), None


def safe_message(exc: Exception) -> str:
    """Return the error text with any API key removed."""
    message = str(exc)
    settings = get_settings()
    for secret in (settings.groq_api_key, settings.gemini_api_key):
        if key := secret.get_secret_value():
            message = message.replace(key, "[key removed]")
    return message
