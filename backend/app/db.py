"""Database access."""

import logging

import psycopg
from pgvector.psycopg import register_vector

from app.config import get_settings
from app.llm import EMBED_DIMENSIONS

logger = logging.getLogger(__name__)

CONNECT_TIMEOUT_SECONDS = 3

# "IF NOT EXISTS" makes this safe to run on every startup. It won't change a
# table that already exists, so later column changes need a migration.
SCHEMA = f"""
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS repos (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    git_url text NOT NULL UNIQUE,
    name text NOT NULL,
    status text NOT NULL CHECK (status IN ('ingesting', 'ready', 'failed')),
    created_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS code_chunks (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    repo_id bigint NOT NULL REFERENCES repos (id) ON DELETE CASCADE,
    file_path text NOT NULL,
    symbol_name text NOT NULL,
    symbol_type text NOT NULL CHECK (symbol_type IN ('function', 'class', 'module')),
    start_line integer NOT NULL,
    end_line integer NOT NULL,
    code text NOT NULL,
    content_hash text NOT NULL,
    embedding vector({EMBED_DIMENSIONS}) NOT NULL
);

CREATE INDEX IF NOT EXISTS code_chunks_repo_hash_idx
    ON code_chunks (repo_id, content_hash);
"""


def _connect(autocommit: bool = False) -> psycopg.Connection:
    url = get_settings().database_url.get_secret_value()
    return psycopg.connect(
        url, connect_timeout=CONNECT_TIMEOUT_SECONDS, autocommit=autocommit
    )


def check_database() -> bool:
    """Return True if Postgres accepts a connection and answers a simple query."""
    try:
        with _connect() as conn:
            conn.execute("SELECT 1")
    except psycopg.OperationalError as exc:
        logger.warning("Database check failed: %s", exc)
        return False
    return True


def init_db() -> None:
    """Create the pgvector extension and any missing tables."""
    with _connect() as conn:
        conn.execute(SCHEMA)


def connect() -> psycopg.Connection:
    """Open a connection that can read and write vectors.

    Each statement is saved immediately. Use conn.transaction() to group several.
    """
    conn = _connect(autocommit=True)
    register_vector(conn)
    return conn
