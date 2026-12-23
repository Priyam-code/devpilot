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
SCHEMA = rf"""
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

-- Splits names into words, so keyword search can match part of a name:
-- "URLSafeSerializer sign_value" -> "URLSafeSerializer sign value URL Safe
-- Serializer sign value". The first half keeps names like URLSafeSerializer whole.
CREATE OR REPLACE FUNCTION split_identifiers(input text) RETURNS text
LANGUAGE sql IMMUTABLE AS $$
    SELECT words || ' ' || regexp_replace(
        regexp_replace(words, '([a-z0-9])([A-Z])', '\1 \2', 'g'),
        '([A-Z]+)([A-Z][a-z])', '\1 \2', 'g'
    )
    FROM regexp_replace(input, '[^A-Za-z0-9]+', ' ', 'g') AS words
$$;

-- The words of each chunk, cut to their stems so "loading" matches "load".
-- Postgres fills this column in by itself, for old rows too. left() keeps huge
-- chunks under the 1 MB limit of a tsvector.
ALTER TABLE code_chunks ADD COLUMN IF NOT EXISTS keyword_stems tsvector
    GENERATED ALWAYS AS (
        to_tsvector('english', split_identifiers(
            file_path || ' ' || symbol_name || ' ' || left(code, 200000)
        ))
    ) STORED;

CREATE INDEX IF NOT EXISTS code_chunks_keyword_stems_idx
    ON code_chunks USING gin (keyword_stems);

-- The earlier version of that column, which only matched exact word forms.
ALTER TABLE code_chunks DROP COLUMN IF EXISTS keywords;

-- Questions already embedded, so asking one again doesn't use the API.
CREATE TABLE IF NOT EXISTS query_embeddings (
    model text NOT NULL,
    question_hash text NOT NULL,
    question text NOT NULL,
    embedding vector({EMBED_DIMENSIONS}) NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (model, question_hash)
);

-- One row per run of the triage agent. The answer columns stay empty until the
-- run is done.
CREATE TABLE IF NOT EXISTS triage_runs (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    repo_id bigint NOT NULL REFERENCES repos (id) ON DELETE CASCADE,
    issue_number integer NOT NULL,
    status text NOT NULL CHECK (status IN ('running', 'done', 'failed')),
    error text,
    label text,
    relevant_files text[],
    summary text,
    confidence text,
    created_at timestamptz NOT NULL DEFAULT now()
);

-- Everything the agent thought, did and saw during a run, in order of id.
CREATE TABLE IF NOT EXISTS triage_steps (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    run_id bigint NOT NULL REFERENCES triage_runs (id) ON DELETE CASCADE,
    step integer NOT NULL,
    kind text NOT NULL,
    tool text,
    content text NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS triage_steps_run_id_idx ON triage_steps (run_id);

-- Vectors of code that is only on a branch, so it is never embedded twice.
CREATE TABLE IF NOT EXISTS branch_embeddings (
    model text NOT NULL,
    content_hash text NOT NULL,
    embedding vector({EMBED_DIMENSIONS}) NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (model, content_hash)
);

-- One row per run of the bug investigator. The report stays empty until it's done.
CREATE TABLE IF NOT EXISTS investigations (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    repo text NOT NULL,
    branch text NOT NULL,
    bug_report text NOT NULL,
    status text NOT NULL CHECK (status IN ('running', 'done', 'failed')),
    error text,
    report jsonb,
    model_calls integer,
    created_at timestamptz NOT NULL DEFAULT now()
);

-- Everything the lead and its helpers thought, did and saw, in order of id.
CREATE TABLE IF NOT EXISTS investigation_steps (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    investigation_id bigint NOT NULL REFERENCES investigations (id) ON DELETE CASCADE,
    agent text NOT NULL,
    model_call integer NOT NULL,
    kind text NOT NULL,
    tool text,
    content text NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS investigation_steps_investigation_id_idx
    ON investigation_steps (investigation_id);

-- What the agent wants to do on GitHub. Nothing happens until a person approves.
CREATE TABLE IF NOT EXISTS proposed_actions (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    repo text NOT NULL,
    issue_number integer NOT NULL,
    action text NOT NULL CHECK (action IN ('add_label', 'post_comment')),
    details jsonb NOT NULL,
    reason text NOT NULL,
    status text NOT NULL
        CHECK (status IN ('pending', 'approved', 'rejected', 'done', 'failed')),
    created_at timestamptz NOT NULL DEFAULT now(),
    decided_at timestamptz
);

-- Every proposal, decision and result. The app only ever adds rows here.
CREATE TABLE IF NOT EXISTS audit_log (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    action_id bigint NOT NULL REFERENCES proposed_actions (id),
    event text NOT NULL
        CHECK (event IN ('proposed', 'approved', 'rejected', 'done', 'failed')),
    details text NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now()
);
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
