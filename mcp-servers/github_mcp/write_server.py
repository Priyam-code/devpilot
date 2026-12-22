"""A second MCP server, with the two tools that write to GitHub.

It is separate from server.py on purpose. The triage agent and Claude Code use
that one, so these tools are out of their reach. Only the approval system may
start this server, with "python -m github_mcp.write_server".

It talks through stdin and stdout, so nothing here may print().
"""

from typing import Annotated

from mcp.server import MCPServer
from mcp.types import ToolAnnotations
from pydantic import Field

from github_mcp import write
from github_mcp.github import Repo

IssueNumber = Annotated[int, Field(ge=1)]

mcp = MCPServer(
    "github-write",
    instructions="Writes to GitHub issues. Only call these after a person approved it.",
)


@mcp.tool(
    annotations=ToolAnnotations(
        read_only_hint=False, destructive_hint=False, idempotent_hint=True
    )
)
async def add_label(
    repo: Repo, number: IssueNumber, label: write.Label
) -> write.LabelAdded:
    """Add one label to an issue. Labels it already has are kept."""
    return await write.add_label(repo, number, label)


@mcp.tool(
    annotations=ToolAnnotations(
        read_only_hint=False, destructive_hint=False, idempotent_hint=False
    )
)
async def post_comment(
    repo: Repo,
    number: IssueNumber,
    text: Annotated[str, Field(min_length=1, max_length=write.MAX_COMMENT_CHARS)],
) -> write.CommentPosted:
    """Post a public comment on an issue."""
    return await write.post_comment(repo, number, text)


if __name__ == "__main__":
    mcp.run()
