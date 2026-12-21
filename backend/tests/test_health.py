"""Tests for GET /health. The database connection is always mocked."""

from unittest.mock import MagicMock

import psycopg
import pytest
from fastapi.testclient import TestClient

from app import db
from app.main import app

client = TestClient(app)


@pytest.fixture
def mock_connect(monkeypatch):
    """Replace the settings and psycopg.connect, so no real database is used."""
    connect = MagicMock()
    # A real connection doesn't swallow errors raised inside its "with" block.
    connect.return_value.__exit__.return_value = False
    monkeypatch.setattr(db, "get_settings", MagicMock())
    monkeypatch.setattr(db.psycopg, "connect", connect)
    return connect


def test_health_when_database_is_reachable(mock_connect):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "database": "reachable"}
    mock_connect.assert_called_once()


def test_health_when_connection_fails(mock_connect):
    mock_connect.side_effect = psycopg.OperationalError("connection refused")

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "database": "unreachable"}


def test_health_when_query_fails(mock_connect):
    conn = mock_connect.return_value.__enter__.return_value
    conn.execute.side_effect = psycopg.OperationalError("server closed the connection")

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "database": "unreachable"}
