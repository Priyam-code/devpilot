"""Sends traces to Langfuse, so you can see what happened inside a request.

A trace is the story of one request. A span is one step in it, with a start, an
end and a result. Spans opened inside another span become its children.

- Tracing is off unless all three LANGFUSE settings are in .env.
- Keys and tokens are removed from everything we send. Langfuse's own package adds
  its public key to each step, which only names the project.
- A problem in here is logged, and never breaks the request.
"""

import logging
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager, nullcontext
from functools import lru_cache
from typing import Any, Literal

from app.config import get_settings
from app.redact import remove_secrets

logger = logging.getLogger(__name__)

# Langfuse shows each kind with its own icon. Only the last two can have a model.
Kind = Literal["span", "agent", "tool", "retriever", "generation", "embedding"]


@lru_cache
def _client() -> Any:
    """Return the Langfuse client, or None if tracing is off."""
    settings = get_settings()
    public_key = settings.langfuse_public_key.get_secret_value()
    secret_key = settings.langfuse_secret_key.get_secret_value()
    if not (public_key and secret_key and settings.langfuse_base_url):
        return None
    try:
        # Imported here, because loading it takes a second.
        from langfuse import Langfuse
        from opentelemetry.sdk.trace import TracerProvider

        return Langfuse(
            public_key=public_key,
            secret_key=secret_key,
            base_url=settings.langfuse_base_url,
            # Our own provider, so other packages can't add spans we didn't clean.
            tracer_provider=TracerProvider(),
        )
    except Exception as exc:
        _warn(exc)
        return None


class Span:
    """One step of a trace. Does nothing when tracing is off."""

    def __init__(self, observation: Any = None):
        self._observation = observation

    def update(self, *, error: object = None, usage: object = None, **fields) -> None:
        """Add input, output, model or metadata, the tokens used, or an error.

        A value can also be a function. It only runs when tracing is on.
        """
        if self._observation is None:
            return
        try:
            values = {name: _clean(value) for name, value in fields.items()}
            if tokens := _tokens(usage):
                values["usage_details"] = tokens
            if error is not None:
                if isinstance(error, Exception):
                    error = f"{type(error).__name__}: {error}"
                values |= {"level": "ERROR", "status_message": _clean(error)}
            self._observation.update(**values)
        except Exception as exc:
            _warn(exc)


@contextmanager
def span(name: str, kind: Kind = "span", **fields) -> Iterator[Span]:
    """Record the code inside the "with" block as one step."""

    def start() -> AbstractContextManager:
        client = _client()
        if client is None:
            return nullcontext()
        return client.start_as_current_observation(name=_clean(name), as_type=kind)

    with _guarded(start) as observation:
        step = Span(observation)
        step.update(**fields)
        try:
            yield step
        except Exception as exc:
            step.update(error=exc)
            raise


@contextmanager
def trace(endpoint: str, repo: str, models: list[str], **fields) -> Iterator[Span]:
    """Record a whole request, tagged with its endpoint, repo and models.

    models are the names of settings, such as "chat_model".
    """

    def label() -> AbstractContextManager:
        if _client() is None:
            return nullcontext()
        from langfuse import propagate_attributes

        settings = get_settings()
        tags = [f"endpoint:{endpoint}", f"repo:{repo}"]
        tags += [f"model:{getattr(settings, name)}" for name in models]
        return propagate_attributes(trace_name=endpoint, tags=_clean(tags))

    with _guarded(label), span(endpoint, **fields) as step:
        yield step


def flush() -> None:
    """Send what is still waiting. Normally that happens in the background."""
    try:
        if client := _client():
            client.flush()
    except Exception as exc:
        _warn(exc)


@contextmanager
def _guarded(make: Callable[[], AbstractContextManager]) -> Iterator[Any]:
    """Use one of Langfuse's "with" blocks without letting it break ours.

    Langfuse also never sees our exceptions. It would send their full text, and
    its own filter for secrets doesn't cover that.
    """
    block = value = None
    try:
        block = make()
        value = block.__enter__()
    except Exception as exc:
        _warn(exc)
        block = None
    try:
        yield value
    finally:
        if block is not None:
            try:
                block.__exit__(None, None, None)
            except Exception as exc:
                _warn(exc)


def _clean(value: Any) -> Any:
    """Remove secrets from every text in value. All data to send goes through here."""
    # LangChain's texts can be called too, but they are already text.
    if callable(value) and not isinstance(value, str):
        value = value()
    if value is None or isinstance(value, bool | int | float):
        return value
    if isinstance(value, dict):
        return {_clean(key): _clean(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_clean(item) for item in value]
    return remove_secrets(str(value), get_settings())


def _tokens(usage: Any) -> dict[str, int]:
    """Read the token counts, which are an object or a dict. Some may be missing."""
    names = {"input": "prompt_tokens", "output": "completion_tokens", "total": "total_tokens"}
    read = usage.get if isinstance(usage, dict) else lambda name: getattr(usage, name, None)
    counts = {ours: read(theirs) for ours, theirs in names.items()}
    return {name: count for name, count in counts.items() if isinstance(count, int)}


def _warn(exc: Exception) -> None:
    # Only the type, because the text could contain what we tried to send.
    logger.warning("Tracing problem: %s", type(exc).__name__)
