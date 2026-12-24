"""Tests for the guard in conftest.py that keeps every test off the internet."""

import socket

import httpx2
import pytest


@pytest.mark.parametrize(
    ("url", "host"),
    [
        ("https://api.groq.com/openai/v1", "api.groq.com"),
        ("https://api.github.com", "api.github.com"),
        ("http://8.8.8.8", "8.8.8.8"),
    ],
)
def test_the_internet_is_blocked(no_internet, url, host):
    with pytest.raises(httpx2.ConnectError, match="may not use the internet"):
        httpx2.get(url)
    assert set(no_internet) == {host}
    # Otherwise the guard would fail this test too.
    no_internet.clear()


async def test_async_requests_are_blocked(no_internet):
    async with httpx2.AsyncClient() as client:
        with pytest.raises(httpx2.ConnectError):
            await client.get("https://api.github.com")
    assert set(no_internet) == {"api.github.com"}
    no_internet.clear()


def test_this_machine_is_allowed(no_internet):
    with socket.create_server(("127.0.0.1", 0)) as server:
        socket.create_connection(("localhost", server.getsockname()[1])).close()
    assert no_internet == []


@pytest.fixture
def anyio_backend():
    return "asyncio"


pytestmark = pytest.mark.anyio
