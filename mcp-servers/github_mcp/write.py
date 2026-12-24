"""Write to GitHub issues: add a label, or post a comment.

Every check here runs before GitHub is contacted, no matter who calls. The triage
agent must never get these functions: it reads text written by strangers, which
could trick it into posting something. Only the approval system may call them.

Problems are raised as ToolError.
"""

from typing import Any, Literal, get_args

import httpx2
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import BaseModel

from github_mcp.config import get_write_settings
from github_mcp.github import TIMEOUT_SECONDS, explain, headers

Label = Literal["bug", "feature", "question", "docs"]

MAX_COMMENT_CHARS = 2_000


class LabelAdded(BaseModel):
    # All labels the issue has now.
    labels: list[str]


class CommentPosted(BaseModel):
    url: str


async def add_label(repo: str, number: int, label: str) -> LabelAdded:
    _check_target(repo, number)
    if label not in get_args(Label):
        allowed = ", ".join(get_args(Label))
        raise ToolError(f"The label {label!r} is not allowed. Use one of: {allowed}")
    labels = await _post(f"/repos/{repo}/issues/{number}/labels", {"labels": [label]})
    return LabelAdded(labels=[item["name"] for item in labels])


async def post_comment(repo: str, number: int, text: str) -> CommentPosted:
    _check_target(repo, number)
    if not text.strip():
        raise ToolError("The comment is empty")
    # Refused, not cut, so what gets posted is always exactly what was approved.
    if len(text) > MAX_COMMENT_CHARS:
        raise ToolError(
            f"The comment has {len(text):,} characters. "
            f"The limit is {MAX_COMMENT_CHARS:,}"
        )
    comment = await _post(f"/repos/{repo}/issues/{number}/comments", {"body": text})
    return CommentPosted(url=comment["html_url"])


def _check_target(repo: str, number: int) -> None:
    settings = get_write_settings()
    if settings.deploy_mode == "demo":
        raise ToolError("Writing to GitHub is turned off in demo mode")
    if repo.lower() not in settings.allowed_repos:
        raise ToolError(f"Writing to {repo} is not allowed. See WRITE_ALLOWED_REPOS")
    if number < 1:
        raise ToolError("The issue number must be 1 or higher")


async def _post(path: str, body: dict[str, Any]) -> Any:
    settings = get_write_settings()
    token = settings.github_write_token.get_secret_value()
    if not token:
        # Never fall back to the read token.
        raise ToolError("GITHUB_WRITE_TOKEN is not set in .env")

    # Redirects are not followed: if an allowed repo was renamed, GitHub would
    # send the write to a name that isn't on the list.
    async with httpx2.AsyncClient(
        base_url=settings.github_api_url,
        headers=headers(token),
        timeout=TIMEOUT_SECONDS,
        follow_redirects=False,
    ) as client:
        try:
            response = await client.post(path, json=body)
        except httpx2.HTTPError as exc:
            # Not retried, because that could post the same comment twice.
            raise ToolError(
                f"No answer from GitHub ({type(exc).__name__}). It may still have "
                "worked, so check the issue before trying again"
            ) from exc
    if response.is_redirect:
        raise ToolError("Nothing was written: GitHub says this repo has moved")
    if not response.is_success:
        raise ToolError(explain(response, "GITHUB_WRITE_TOKEN", "write to"))
    return response.json()
