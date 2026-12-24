"""Database access."""

import logging

import psycopg
from pgvector.psycopg import register_vector

from app.config import EMBED_DIMENSIONS, get_settings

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

-- Goes up each time the repo is ingested, so old answers can be recognised.
ALTER TABLE repos ADD COLUMN IF NOT EXISTS version integer NOT NULL DEFAULT 0;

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

-- Answers of /ask, reused for 24 hours. See retrieval/cache.py.
CREATE TABLE IF NOT EXISTS answer_cache (
    repo_id bigint NOT NULL REFERENCES repos (id) ON DELETE CASCADE,
    question_hash text NOT NULL,
    search_method text NOT NULL,
    top_k integer NOT NULL,
    model text NOT NULL,
    repo_version integer NOT NULL,
    question text NOT NULL,
    -- The answer and its sources
    answer jsonb NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (repo_id, question_hash, search_method, top_k, model)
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

-- Requests in demo mode, kept for 24 hours to check the limits. See demo.py.
CREATE TABLE IF NOT EXISTS demo_visits (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    -- A scrambled internet address
    visitor text NOT NULL,
    -- How many model calls the request may make
    calls integer NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now()
);

-- One row per request to Groq or Gemini, also for retries. See usage.py.
CREATE TABLE IF NOT EXISTS llm_calls (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    created_at timestamptz NOT NULL DEFAULT now(),
    provider text NOT NULL CHECK (provider IN ('groq', 'gemini')),
    model text NOT NULL,
    endpoint text NOT NULL,
    -- 200 means it worked and 429 means too many requests. Empty means no answer.
    status integer,
    tokens integer,
    seconds double precision NOT NULL
);

-- True for a call that was not made, because /ask had the answer in its cache.
-- Such a row has no status and no tokens.
ALTER TABLE llm_calls ADD COLUMN IF NOT EXISTS cached boolean NOT NULL DEFAULT false;

CREATE INDEX IF NOT EXISTS llm_calls_created_at_idx ON llm_calls (created_at);

-- What Groq said about its limits in the latest call to each model. Its limit for
-- calls is per day, but its limit for tokens is per minute.
CREATE TABLE IF NOT EXISTS groq_limits (
    model text PRIMARY KEY,
    calls_limit integer NOT NULL,
    calls_left integer NOT NULL,
    calls_reset_at timestamptz,
    minute_tokens_limit integer,
    minute_tokens_left integer,
    minute_tokens_reset_at timestamptz,
    as_of timestamptz NOT NULL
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
