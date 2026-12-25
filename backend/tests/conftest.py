"""Fixtures shared by several test files."""

import gzip
import ipaddress
import json
import os
import socket
import threading
import uuid
from http.server import BaseHTTPRequestHandler, HTTPServer
from types import SimpleNamespace
from unittest.mock import MagicMock

# Turns tracing off for every test, even if .env has real keys. This has to come
# before anything reads the settings.
os.environ |= dict.fromkeys(
    [
        "LANGFUSE_PUBLIC_KEY",
        "LANGFUSE_SECRET_KEY",
        "LANGFUSE_BASE_URL",
        "LANGFUSE_HOST",
    ],
    "",
)

# Tests start in local mode, whatever .env says.
os.environ["DEPLOY_MODE"] = "local"

import psycopg
import pytest
from fakes import KEY
from pgvector import Vector
from psycopg.conninfo import make_conninfo
from pydantic import SecretStr

from app import db, llm, tracing, usage
from app.config import get_settings
from app.retrieval import answer, search

# Set TEST_DB_SUFFIX to run several groups of tests at once, each with its own database.
TEST_DB = "devpilot_test" + os.environ.get("TEST_DB_SUFFIX", "")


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
        conn.execute(
            "TRUNCATE repos, query_embeddings, proposed_actions, "
            "branch_embeddings, investigations, llm_calls, groq_limits, "
            "demo_visits CASCADE"
        )
        yield conn


@pytest.fixture(autouse=True)
def keep_out_of_the_real_usage_table(request, monkeypatch):
    """Only tests that use the test database may record their fake model calls."""
    if "conn" not in request.fixturenames:
        monkeypatch.setattr(usage, "_record", lambda *args: None)


@pytest.fixture(autouse=True)
def no_internet(monkeypatch):
    """Fail a test that tries to reach the internet, such as Groq or GitHub.

    Doesn't see the programs that a test starts, or psycopg's own connections.
    """
    tried = []

    def check(host):
        host = host.decode() if isinstance(host, bytes) else host
        try:
            allowed = ipaddress.ip_address(host).is_private
        except ValueError:
            # Names without a dot are local, such as localhost and sandbox.
            allowed = not host or "." not in host
        if not allowed:
            tried.append(host)
            raise OSError(f"Tests may not use the internet: {host}")

    look_up, connect = socket.getaddrinfo, socket.socket.connect

    def guarded_look_up(host, *args, **kwargs):
        check(host or "")
        return look_up(host, *args, **kwargs)

    def guarded_connect(self, address):
        if self.family in (socket.AF_INET, socket.AF_INET6):
            check(address[0])
        return connect(self, address)

    monkeypatch.setattr(socket, "getaddrinfo", guarded_look_up)
    monkeypatch.setattr(socket.socket, "connect", guarded_connect)
    yield tried
    # Checked here too, because the app may have handled the error.
    assert not tried, f"The test tried to use the internet: {tried}"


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


@pytest.fixture
def groq():
    """Sends the scripted replies in order, repeating the last one."""
    fake = SimpleNamespace(replies=[], requests=[], headers={})

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers["content-length"])
            fake.requests.append(json.loads(self.rfile.read(length)))
            number = min(len(fake.requests), len(fake.replies))
            status, body = fake.replies[number - 1]
            data = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(data)))
            self.send_header("retry-after", "0.01")
            for name, value in fake.headers.items():
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    # Checks for shutdown every 10 ms, so each test ends quickly.
    threading.Thread(target=server.serve_forever, args=[0.01], daemon=True).start()
    fake.url = f"http://127.0.0.1:{server.server_port}/v1"
    yield fake
    server.shutdown()
    server.server_close()


@pytest.fixture
def models(monkeypatch, groq):
    """The groq server also plays the part of Gemini."""
    fake = SimpleNamespace(
        groq_api_key=SecretStr(KEY),
        groq_base_url=groq.url,
        chat_model="lead-model",
        ask_model="lead-model",
        gemini_api_key=SecretStr("fake-gemini-key"),
        gemini_base_url=groq.url,
        embed_model="embed-model",
        search_method="vector",
        top_k=5,
    )
    for module in (llm, answer, search):
        monkeypatch.setattr(module, "get_settings", lambda: fake)
    monkeypatch.setattr(llm.time, "sleep", MagicMock())
    llm._groq_client.cache_clear()
    llm._gemini_client.cache_clear()
    yield groq
    llm._groq_client.cache_clear()
    llm._gemini_client.cache_clear()


class FakeLangfuse:
    """Collects what would have been sent to Langfuse."""

    def __init__(self):
        self.sent: list[bytes] = []

    @property
    def text(self) -> str:
        """Everything that was sent, to search for secrets."""
        tracing.flush()
        return b"".join(self.sent).decode("utf-8", "replace")

    @property
    def spans(self) -> list[SimpleNamespace]:
        """All steps, in the order they started. depth 0 is the whole request."""
        from opentelemetry.proto.collector.trace.v1 import trace_service_pb2

        tracing.flush()
        found = []
        for body in self.sent:
            request = trace_service_pb2.ExportTraceServiceRequest.FromString(body)
            for resource in request.resource_spans:
                for scope in resource.scope_spans:
                    found += scope.spans
        parents = {span.span_id: span.parent_span_id for span in found}

        def depth(span_id):
            parent = parents[span_id]
            return 1 + depth(parent) if parent in parents else 0

        return [
            SimpleNamespace(
                name=span.name,
                depth=depth(span.span_id),
                trace=span.trace_id,
                data={
                    item.key.removeprefix("langfuse."): (
                        [part.string_value for part in item.value.array_value.values]
                        or item.value.string_value
                    )
                    for item in span.attributes
                },
            )
            for span in sorted(found, key=lambda span: span.start_time_unix_nano)
        ]

    @property
    def tree(self) -> list[str]:
        return ["  " * span.depth + span.name for span in self.spans]


@pytest.fixture
def langfuse(monkeypatch):
    """Turns tracing on, but sends it to a small web server on this machine."""
    fake = FakeLangfuse()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = self.rfile.read(int(self.headers["content-length"]))
            if self.headers.get("content-encoding") == "gzip":
                body = gzip.decompress(body)
            fake.sent.append(body)
            self.send_response(200)
            self.end_headers()

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, args=[0.01], daemon=True).start()
    settings = SimpleNamespace(
        # Langfuse reuses its client for the same key, so each test gets its own.
        langfuse_public_key=SecretStr(f"pk-lf-{uuid.uuid4()}"),
        langfuse_secret_key=SecretStr("sk-lf-fake-secret"),
        langfuse_base_url=f"http://127.0.0.1:{server.server_port}",
        groq_api_key=SecretStr(KEY),
        chat_model="lead-model",
        ask_model="lead-model",
        subagent_model="helper-model",
    )
    monkeypatch.setattr(tracing, "get_settings", lambda: settings)
    tracing._client.cache_clear()
    yield fake
    tracing._client().shutdown()
    tracing._client.cache_clear()
    server.shutdown()
    server.server_close()
