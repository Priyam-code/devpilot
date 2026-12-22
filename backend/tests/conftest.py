"""Fixtures shared by the tests that need a database."""

from types import SimpleNamespace

import psycopg
import pytest
from pgvector import Vector
from psycopg.conninfo import make_conninfo
from pydantic import SecretStr

from app import db
from app.config import get_settings

TEST_DB = "devpilot_test"


@pytest.fixture(scope="session")
def test_db_url():
    url = get_settings().database_url.get_secret_value()
    with psycopg.connect(url, autocommit=True) as conn:
        query = "SELECT 1 FROM pg_database WHERE datname = %s"
        if not conn.execute(query, [TEST_DB]).fetchone():
            conn.execute(f"CREATE DATABASE {TEST_DB}")
    return make_conninfo(url, dbname=TEST_DB)


@pytest.fixture
def conn(test_db_url, monkeypatch):
    """Point the app at the test database and empty it."""
    settings = SimpleNamespace(database_url=SecretStr(test_db_url))
    monkeypatch.setattr(db, "get_settings", lambda: settings)
    db.init_db()
    with db.connect() as conn:
        assert conn.info.dbname == TEST_DB
        conn.execute("TRUNCATE repos, query_embeddings CASCADE")
        yield conn


def vector(closeness):
    """A vector that is closer to the mocked question's the higher closeness is."""
    return [closeness, 1.0] + [0.0] * 766


@pytest.fixture
def add_repo(conn):
    def add(name="demo", status="ready", chunks=()):
        [repo_id] = conn.execute(
            "INSERT INTO repos (git_url, name, status) VALUES (%s, %s, %s) "
            "RETURNING id",
            [f"https://github.com/ada/{name}", name, status],
        ).fetchone()
        for path, symbol, start, end, code, closeness in chunks:
            conn.execute(
                "INSERT INTO code_chunks (repo_id, file_path, symbol_name, "
                "symbol_type, start_line, end_line, code, content_hash, embedding) "
                "VALUES (%s, %s, %s, 'function', %s, %s, %s, 'hash', %s)",
                [repo_id, path, symbol, start, end, code, Vector(vector(closeness))],
            )
        return repo_id

    return add
