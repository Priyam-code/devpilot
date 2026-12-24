"""Tests for the tools that write to GitHub. The GitHub API is always faked."""

import json
import logging
import os
import sys
from functools import partial
from types import SimpleNamespace

import httpx2
import pytest
from mcp import Client
from mcp.client.stdio import StdioServerParameters
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import SecretStr

from app.agents import tools
from github_mcp import write
from github_mcp.server import mcp as read_mcp
from github_mcp.write_server import mcp as write_mcp

READ_TOKEN = "fake-read-token"
WRITE_TOKEN = "fake-write-token"
REPO = "ada/playground"
COMMENT = {"html_url": "https://github.com/ada/playground/issues/7#issuecomment-1"}

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture(autouse=True)
def fake(monkeypatch):
    """A fake GitHub that records requests. Set fake.answer to change its reply."""
    fake = SimpleNamespace(answer=httpx2.Response(201, json=COMMENT), requests=[])

    def handle(request):
        fake.requests.append(request)
        if isinstance(fake.answer, Exception):
            raise fake.answer
        return fake.answer

    client = partial(httpx2.AsyncClient, transport=httpx2.MockTransport(handle))
    monkeypatch.setattr(write.httpx2, "AsyncClient", client)
    monkeypatch.setenv("GITHUB_TOKEN", READ_TOKEN)
    monkeypatch.setenv("GITHUB_WRITE_TOKEN", WRITE_TOKEN)
    monkeypatch.setenv("WRITE_ALLOWED_REPOS", f"ada/other, {REPO} ,")
    monkeypatch.setenv("GITHUB_API_URL", "https://github.test")
    return fake


async def call(tool, **arguments):
    async with Client(write_mcp, raise_exceptions=True) as client:
        return await client.call_tool(tool, {"repo": REPO, "number": 7} | arguments)


async def error(tool, **arguments):
    result = await call(tool, **arguments)
    assert result.is_error
    return result.content[0].text


# allowed writes


async def test_add_label(fake):
    fake.answer = httpx2.Response(200, json=[{"name": "old"}, {"name": "bug"}])

    result = await call("add_label", label="bug")

    assert result.structured_content == {"labels": ["old", "bug"]}
    [request] = fake.requests
    assert request.method == "POST"
    assert str(request.url) == f"https://github.test/repos/{REPO}/issues/7/labels"
    assert json.loads(request.content) == {"labels": ["bug"]}
    assert request.headers["authorization"] == f"Bearer {WRITE_TOKEN}"


async def test_post_comment(fake):
    text = "  Thanks! é\n\n```python\nx = 1\n```\n"

    result = await call("post_comment", text=text)

    assert result.structured_content == {"url": COMMENT["html_url"]}
    [request] = fake.requests
    assert request.method == "POST"
    assert str(request.url) == f"https://github.test/repos/{REPO}/issues/7/comments"
    assert json.loads(request.content) == {"body": text}  # Exactly as approved.
    assert request.headers["authorization"] == f"Bearer {WRITE_TOKEN}"


async def test_repo_name_ignores_capitals(fake):
    assert not (await call("post_comment", repo="Ada/Playground", text="Hi")).is_error


async def test_longest_comment_is_allowed(fake):
    text = "x" * write.MAX_COMMENT_CHARS
    assert not (await call("post_comment", text=text)).is_error


# refused, without contacting GitHub


@pytest.mark.parametrize(
    "repo",
    [
        "pallets/itsdangerous",
        "ada/playground2",
        "ada/play",
        "eve/playground",
        "ada/playground/../secret",
        "ada",
        "",
        ",",
    ],
)
@pytest.mark.parametrize(
    ("tool", "arguments"),
    [("add_label", {"label": "bug"}), ("post_comment", {"text": "Hi"})],
)
async def test_other_repos_are_refused(fake, repo, tool, arguments):
    await error(tool, repo=repo, **arguments)
    # The check is in the code itself too, not only in the tool's description.
    with pytest.raises(ToolError, match="not allowed"):
        await getattr(write, tool)(repo, 7, *arguments.values())
    assert fake.requests == []


@pytest.mark.parametrize("allowed", ["", " , ", "*", "ada", "ada/*"])
async def test_nothing_is_allowed_without_a_full_name(fake, monkeypatch, allowed):
    monkeypatch.setenv("WRITE_ALLOWED_REPOS", allowed)
    assert "not allowed" in await error("post_comment", text="Hi")
    assert fake.requests == []


@pytest.mark.parametrize("label", ["wontfix", "Bug", "bug,docs", "", " bug"])
async def test_other_labels_are_refused(fake, label):
    await error("add_label", label=label)
    with pytest.raises(ToolError, match="Use one of: bug, feature, question, docs"):
        await write.add_label(REPO, 7, label)
    assert fake.requests == []


@pytest.mark.parametrize(
    ("text", "message"),
    [("", "is empty"), (" \n ", "is empty"), ("x" * 2_001, "has 2,001 characters")],
)
async def test_bad_comments_are_refused(fake, text, message):
    await error("post_comment", text=text)
    with pytest.raises(ToolError, match=message):
        await write.post_comment(REPO, 7, text)
    assert fake.requests == []


async def test_bad_issue_number_is_refused(fake):
    await error("add_label", number=0, label="bug")
    with pytest.raises(ToolError, match="1 or higher"):
        await write.add_label(REPO, -1, "bug")
    assert fake.requests == []


async def test_read_token_is_never_used_instead(fake, monkeypatch):
    monkeypatch.setenv("GITHUB_WRITE_TOKEN", "")
    text = await error("post_comment", text="Hi")
    assert "GITHUB_WRITE_TOKEN is not set" in text
    assert fake.requests == []


# problems at GitHub


@pytest.mark.parametrize(
    ("answer", "message"),
    [
        (httpx2.Response(401), "Check GITHUB_WRITE_TOKEN"),
        (httpx2.Response(403), "not allowed to write to this"),
        (httpx2.Response(404), "Not found on GitHub"),
        (httpx2.Response(500), "status 500"),
        (httpx2.ReadTimeout(f"failed with {WRITE_TOKEN}"), "may still have worked"),
    ],
)
async def test_errors_are_not_retried_and_hide_the_token(fake, caplog, answer, message):
    caplog.set_level(logging.DEBUG)
    fake.answer = answer

    text = await error("post_comment", text="Hi")

    assert message in text
    assert len(fake.requests) == 1
    assert WRITE_TOKEN not in text + caplog.text


@pytest.mark.parametrize("status", [301, 302, 307, 308])
async def test_redirects_are_not_followed(fake, status):
    moved = {"location": "https://github.test/repositories/9/issues/7/comments"}
    fake.answer = httpx2.Response(status, headers=moved)

    assert "Nothing was written" in await error("post_comment", text="Hi")
    assert len(fake.requests) == 1


# the agent can't reach any of this


async def test_read_server_has_no_write_tools():
    async with Client(read_mcp, raise_exceptions=True) as client:
        names = {tool.name for tool in (await client.list_tools()).tools}
    assert names == {"list_issues", "get_issue", "get_file"}


async def test_agent_gets_no_write_tools_or_token(monkeypatch):
    started = []

    def start(server, **kwargs):
        started.append(server)
        return Client(read_mcp)

    settings = SimpleNamespace(github_token=SecretStr(READ_TOKEN))
    monkeypatch.setattr(tools, "Client", start)
    monkeypatch.setattr(tools, "get_settings", lambda: settings)

    async with tools.open_toolbox(REPO, 1) as toolbox:
        names = [tool["function"]["name"] for tool in toolbox.definitions]
        assert names == ["list_issues", "get_issue", "get_file", "search_code"]
        for name in ("add_label", "post_comment"):
            result = await toolbox.call(name, {"number": 7})
            assert result == tools.ToolResult(f"There is no tool called {name}", True)

    [server] = started
    assert server.args == ["-m", "github_mcp.server"]
    assert server.env["GITHUB_TOKEN"] == READ_TOKEN
    assert WRITE_TOKEN not in str(server)


async def test_real_write_server_starts():
    # Its list of allowed repos is empty, so it refuses before contacting GitHub.
    server = StdioServerParameters(
        command=sys.executable,
        args=["-m", "github_mcp.write_server"],
        env={"PYTHONPATH": os.environ["PYTHONPATH"]},
    )
    async with Client(server) as client:
        names = {tool.name for tool in (await client.list_tools()).tools}
        arguments = {"repo": REPO, "number": 7, "text": "Hi"}
        result = await client.call_tool("post_comment", arguments)
    assert names == {"add_label", "post_comment"}
    assert result.is_error and "not allowed" in result.content[0].text
