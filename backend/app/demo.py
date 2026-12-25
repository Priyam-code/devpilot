"""The rules of demo mode, for when strangers can reach the app.

With DEPLOY_MODE=local, nothing in here does anything.

There are two limits: requests per visitor in one hour, and model calls for all
visitors together in 24 hours. Both are counted in Postgres, so a restart doesn't
reset them.
"""

import hashlib
import hmac
import ipaddress
import logging
import math
import secrets
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timedelta
from typing import Annotated

from fastapi import HTTPException, Request, Security
from fastapi.security import APIKeyHeader

from psycopg import Connection

from app.config import get_settings
from app.db import connect

logger = logging.getLogger(__name__)

# Reads the header, and gives the /docs page its "Authorize" button.
api_key_header = APIKeyHeader(
    name="X-API-Key",
    scheme_name="Demo key",
    description="The key you got for the demo. Your own local copy needs none.",
    auto_error=False,
)

TURNED_OFF = "This is turned off in the demo. It only works on your own copy of DevPilot."
WRONG_KEY = "Please send the demo's key in the X-API-Key header."
BUSY = "The free AI service is busy or used up right now. Please try again later."

HOUR = timedelta(hours=1)
DAY = timedelta(hours=24)


def is_on() -> bool:
    return get_settings().deploy_mode == "demo"


def turned_off() -> None:
    """A dependency for routes that don't exist for visitors."""
    if is_on():
        raise HTTPException(403, TURNED_OFF)


def require_key(key: Annotated[str | None, Security(api_key_header)]) -> None:
    """A dependency for routes that visitors may only use with the demo's key."""
    if not is_on():
        return
    right_key = get_settings().demo_api_key.get_secret_value()
    # Takes equally long for every wrong key, so the time gives nothing away.
    if not secrets.compare_digest((key or "").encode(), right_key.encode()):
        raise HTTPException(401, WRONG_KEY)


class Visit:
    """One counted request. In local mode it has no id, and nothing is saved."""

    def __init__(self, visit_id: int | None = None):
        self.id = visit_id

    def made_no_calls(self) -> None:
        """Give the model calls back. It still counts for the visitor's own limit."""
        if self.id is not None:
            with connect() as conn:
                conn.execute("UPDATE demo_visits SET calls = 0 WHERE id = %s", [self.id])


@contextmanager
def count_visit(
    request: Request, calls: int, free_errors: tuple[type[Exception], ...]
) -> Iterator[Visit]:
    """Count a request that may make this many model calls, or refuse it.

    free_errors are the problems that are found before any model call.
    """
    visit = Visit(_save_visit(_visitor(request), calls)) if is_on() else Visit()
    try:
        yield visit
    except free_errors:
        visit.made_no_calls()
        raise


def _visitor(request: Request) -> str:
    """The visitor's internet address, scrambled so we don't keep the real one."""
    settings = get_settings()
    address = request.client.host if request.client else ""
    if settings.visitor_ip_header:
        # Without the header, all visitors share one limit, which is the safe side.
        address = request.headers.get(settings.visitor_ip_header, address)
    try:
        if (ip := ipaddress.ip_address(address)).version == 6:
            # One home gets a whole block of these, so count the block as one.
            address = str(ipaddress.ip_network((ip, 64), strict=False))
    except ValueError:
        pass
    key = settings.demo_api_key.get_secret_value()
    return hmac.new(key.encode(), address.encode(), hashlib.sha256).hexdigest()


def _save_visit(visitor: str, calls: int) -> int:
    """Check both limits and count the request. A refused request isn't counted."""
    settings = get_settings()
    with connect() as conn, conn.transaction():
        # Requests wait here for each other, so two can't both take the last place.
        conn.execute("SELECT pg_advisory_xact_lock(hashtextextended('demo_visits', 0))")
        [now] = conn.execute("SELECT clock_timestamp()").fetchone()
        conn.execute("DELETE FROM demo_visits WHERE created_at <= %s", [now - DAY])
        _check_visitor(conn, visitor, settings.demo_hourly_requests, now)
        _check_day(conn, calls, settings.demo_daily_calls, now)
        [visit_id] = conn.execute(
            "INSERT INTO demo_visits (visitor, calls, created_at) "
            "VALUES (%s, %s, %s) RETURNING id",
            [visitor, calls, now],
        ).fetchone()
    return visit_id


def _check_visitor(conn: Connection, visitor: str, limit: int, now: datetime) -> None:
    # If there are this many requests, the oldest of them has to be an hour old
    # before there is room for another one.
    row = conn.execute(
        "SELECT created_at FROM demo_visits WHERE visitor = %s AND created_at > %s "
        "ORDER BY created_at DESC OFFSET %s LIMIT 1",
        [visitor, now - HOUR, limit - 1],
    ).fetchone()
    if row:
        requests = "1 request" if limit == 1 else f"{limit} requests"
        raise _too_many(
            f"You've reached the limit of {requests} an hour.", row[0] + HOUR - now
        )


def _check_day(conn: Connection, calls: int, limit: int, now: datetime) -> None:
    rows = conn.execute(
        "SELECT calls, created_at FROM demo_visits WHERE calls > 0 ORDER BY created_at"
    ).fetchall()
    used = sum(row[0] for row in rows)
    if used + calls <= limit:
        return
    # Requests stop counting after 24 hours, the oldest first. Find the one that
    # makes enough room.
    wait = DAY
    for old_calls, created_at in rows:
        used -= old_calls
        if used + calls <= limit:
            wait = created_at + DAY - now
            break
    raise _too_many(
        "The demo doesn't have enough free AI calls left for this today.", wait
    )


def _too_many(problem: str, wait: timedelta) -> HTTPException:
    seconds = max(1, math.ceil(wait.total_seconds()))
    minutes = math.ceil(seconds / 60)
    if minutes < 90:
        when = "1 minute" if minutes == 1 else f"{minutes} minutes"
    else:
        when = f"about {math.ceil(minutes / 60)} hours"
    return HTTPException(
        429,
        f"{problem} Please try again in {when}.",
        headers={"Retry-After": str(seconds)},
    )


def model_error(detail: str) -> HTTPException:
    """The answer when a model call failed. Visitors don't get the details."""
    if not is_on():
        return HTTPException(502, detail)
    logger.warning("%s", detail)
    return HTTPException(503, BUSY)
