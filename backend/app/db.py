"""Database access."""

import logging

import psycopg

from app.config import get_settings

logger = logging.getLogger(__name__)

CONNECT_TIMEOUT_SECONDS = 3


def check_database() -> bool:
    """Return True if Postgres accepts a connection and answers a simple query."""
    url = get_settings().database_url.get_secret_value()
    try:
        with psycopg.connect(url, connect_timeout=CONNECT_TIMEOUT_SECONDS) as conn:
            conn.execute("SELECT 1")
    except psycopg.OperationalError as exc:
        logger.warning("Database check failed: %s", exc)
        return False
    return True
