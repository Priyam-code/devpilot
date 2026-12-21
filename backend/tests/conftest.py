"""Fixtures shared by the tests that need a database."""

from types import SimpleNamespace

import psycopg
import pytest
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
        conn.execute("TRUNCATE repos CASCADE")
        yield conn
