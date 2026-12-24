"""Counts every call to Groq and Gemini, and compares it with the daily limits.

The openai package retries some failed calls by itself, and our other code never
sees those. So the counting happens where each request leaves the app.

Groq also tells us how many calls are left. Those numbers are better than our own
count, because they include calls made outside DevPilot. Its token numbers are per
minute, so for tokens per day there is only our own count.

"Today" means the last 24 hours. A problem in here never breaks a model call.
"""

import json
import logging
import re
import time
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from typing import Literal

import httpx2
from openai import DefaultHttpxClient
from psycopg import Connection

from app.config import get_settings
from app.db import connect

logger = logging.getLogger(__name__)

Provider = Literal["groq", "gemini"]

WARN_ABOVE_PERCENT = 90

# Which route the current request came in on. Evals don't use a route.
endpoint: ContextVar[str] = ContextVar("endpoint", default="script")


@dataclass(frozen=True)
class Count:
    used: int
    # None if the limit isn't known.
    limit: int | None
    percent: float | None


@dataclass(frozen=True)
class GroqSays:
    """The numbers that came with the last call. as_of says when that was."""

    calls: Count
    calls_reset_at: datetime | None
    tokens_left_this_minute: int | None
    tokens_limit_per_minute: int | None
    tokens_reset_at: datetime | None
    as_of: datetime


@dataclass(frozen=True)
class ModelUsage:
    model: str
    provider: Provider
    # Our own count. Calls that were refused with a 429 are not part of it.
    calls: Count
    tokens: Count
    refused_429: int
    other_errors: int
    # Calls that weren't needed, because /ask had the answer in its cache.
    saved_by_cache: int
    groq_says: GroqSays | None
    warning: str | None


@dataclass(frozen=True)
class EndpointUsage:
    endpoint: str
    # Only calls that worked, because a refused call takes almost no time.
    calls: int
    average_seconds: float


@dataclass(frozen=True)
class Usage:
    hours: int
    models: list[ModelUsage]
    endpoints: list[EndpointUsage]


class CountingTransport(httpx2.HTTPTransport):
    """Sends requests as usual, and records each one."""

    def __init__(self, provider: Provider):
        super().__init__()
        self._provider = provider

    def handle_request(self, request: httpx2.Request) -> httpx2.Response:
        start = time.perf_counter()
        # Stays None if there is no complete answer, for example after a timeout.
        answer = None
        try:
            response = super().handle_request(request)
            response.read()
            answer = response
            return response
        finally:
            _record(self._provider, request, answer, time.perf_counter() - start)


@lru_cache
def http_client(provider: Provider) -> httpx2.Client:
    """The connection that all calls to one provider must use."""
    return DefaultHttpxClient(transport=CountingTransport(provider))


def _record(
    provider: Provider,
    request: httpx2.Request,
    response: httpx2.Response | None,
    seconds: float,
) -> None:
    try:
        model = json.loads(request.content)["model"]
        status = response.status_code if response is not None else None
        tokens = None
        if status == 200:
            tokens = (response.json().get("usage") or {}).get("total_tokens")
        with connect() as conn:
            conn.execute(
                "INSERT INTO llm_calls "
                "(provider, model, endpoint, status, tokens, seconds) "
                "VALUES (%s, %s, %s, %s, %s, %s)",
                [provider, model, endpoint.get(), status, tokens, seconds],
            )
            if provider == "groq" and response is not None:
                _save_headers(conn, model, response.headers)
            [row] = [row for row in _models(conn) if row.model == model]
        if row.warning:
            logger.warning("%s", row.warning)
    except Exception as exc:
        # Only the type, because the text could contain parts of the request.
        logger.warning("Could not record a model call: %s", type(exc).__name__)


def record_cache_hit(model: str) -> None:
    """Note that a saved answer made one call to the chat model unnecessary.

    There is no embedding call to count: the question's vector was saved as well.
    """
    try:
        with connect() as conn:
            conn.execute(
                "INSERT INTO llm_calls (provider, model, endpoint, seconds, cached) "
                "VALUES ('groq', %s, %s, 0, true)",
                [model, endpoint.get()],
            )
    except Exception as exc:
        logger.warning("Could not record a cache hit: %s", type(exc).__name__)


def _save_headers(conn: Connection, model: str, headers: httpx2.Headers) -> None:
    """Keep Groq's newest numbers for this model, if it sent them."""

    def number(name: str) -> int | None:
        value = headers.get(f"x-ratelimit-{name}", "")
        return int(value) if value.isdecimal() else None

    limit, left = number("limit-requests"), number("remaining-requests")
    if limit is None or left is None:
        return
    now = datetime.now(timezone.utc)
    conn.execute(
        """
        INSERT INTO groq_limits VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
        ON CONFLICT (model) DO UPDATE SET
            calls_limit = excluded.calls_limit,
            calls_left = excluded.calls_left,
            calls_reset_at = excluded.calls_reset_at,
            minute_tokens_limit = excluded.minute_tokens_limit,
            minute_tokens_left = excluded.minute_tokens_left,
            minute_tokens_reset_at = excluded.minute_tokens_reset_at,
            as_of = excluded.as_of
        """,
        [
            model,
            limit,
            left,
            _reset_time(headers.get("x-ratelimit-reset-requests"), now),
            number("limit-tokens"),
            number("remaining-tokens"),
            _reset_time(headers.get("x-ratelimit-reset-tokens"), now),
            now,
        ],
    )


def _reset_time(text: str | None, now: datetime) -> datetime | None:
    """Turn Groq's waiting time, such as "2m59.56s" or "120ms", into a time."""
    part = r"(\d+(?:\.\d+)?)(ms|d|h|m|s)"
    if not text or not re.fullmatch(f"(?:{part})+", text):
        return None
    units = {"ms": 0.001, "s": 1, "m": 60, "h": 3_600, "d": 86_400}
    seconds = sum(float(n) * units[unit] for n, unit in re.findall(part, text))
    return now + timedelta(seconds=seconds)


def get_usage() -> Usage:
    """Add up the last 24 hours. This makes no model calls."""
    with connect() as conn:
        rows = conn.execute(
            """
            SELECT endpoint, count(*), avg(seconds) FROM llm_calls
            WHERE created_at > now() - interval '24 hours' AND status = 200
            GROUP BY endpoint ORDER BY endpoint
            """
        ).fetchall()
        endpoints = [EndpointUsage(name, n, round(avg, 2)) for name, n, avg in rows]
        return Usage(24, _models(conn), endpoints)


def _models(conn: Connection) -> list[ModelUsage]:
    """The models from .env, and any others that were used in the last 24 hours."""
    settings = get_settings()
    rows = conn.execute(
        """
        SELECT
            model,
            provider,
            count(*) FILTER (WHERE NOT cached AND status IS DISTINCT FROM 429),
            coalesce(sum(tokens), 0),
            count(*) FILTER (WHERE status = 429),
            count(*) FILTER (
                WHERE NOT cached AND (status IS NULL OR status NOT IN (200, 429))
            ),
            count(*) FILTER (WHERE cached)
        FROM llm_calls
        WHERE created_at > now() - interval '24 hours'
        GROUP BY model, provider ORDER BY model
        """
    ).fetchall()
    counts = {
        settings.chat_model: ("groq", 0, 0, 0, 0, 0),
        settings.subagent_model: ("groq", 0, 0, 0, 0, 0),
        settings.ask_model: ("groq", 0, 0, 0, 0, 0),
        settings.embed_model: ("gemini", 0, 0, 0, 0, 0),
    } | {model: tuple(rest) for model, *rest in rows}
    groq = {row[0]: row[1:] for row in conn.execute("SELECT * FROM groq_limits")}

    models = []
    for model, (provider, used, tokens, refused, errors, saved) in counts.items():
        is_groq = provider == "groq"
        calls_limit = settings.groq_daily_calls if is_groq else settings.gemini_daily_calls
        calls = _count(used, calls_limit)
        day_tokens = _count(tokens, settings.groq_daily_tokens if is_groq else None)
        says = _groq_says(groq[model]) if is_groq and model in groq else None
        warning = _warning(model, calls, day_tokens, says)
        models.append(
            ModelUsage(
                model, provider, calls, day_tokens, refused, errors, saved, says, warning
            )
        )
    return models


def _count(used: int, limit: int | None) -> Count:
    return Count(used, limit, round(100 * used / limit, 1) if limit else None)


def _groq_says(row: tuple) -> GroqSays:
    limit, left, reset_at, minute_limit, minute_left, minute_reset_at, as_of = row
    return GroqSays(
        calls=_count(limit - left, limit),
        calls_reset_at=reset_at,
        tokens_left_this_minute=minute_left,
        tokens_limit_per_minute=minute_limit,
        tokens_reset_at=minute_reset_at,
        as_of=as_of,
    )


def _warning(
    model: str, calls: Count, tokens: Count, says: GroqSays | None
) -> str | None:
    """Say which daily limits are nearly used up, if any."""
    source = "our count"
    # After the reset time, Groq's old numbers say nothing about today.
    if says and (
        says.calls_reset_at is None or says.calls_reset_at > datetime.now(timezone.utc)
    ):
        calls, source = says.calls, "Groq's count"
    parts = [
        f"{count.used:,} of {count.limit:,} {name} ({whose})"
        for count, name, whose in (
            (calls, "calls", source),
            (tokens, "tokens", "our count"),
        )
        if count.limit and 100 * count.used > WARN_ABOVE_PERCENT * count.limit
    ]
    if not parts:
        return None
    return f"{model} is close to its daily limit: {' and '.join(parts)}"
