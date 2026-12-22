"""Read issues and files from the GitHub API, keeping the text short.

Problems are raised as ToolError, whose message the model gets to read.
"""

import base64
from typing import Annotated, Any, Literal
from urllib.parse import quote

import httpx2
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import BaseModel, Field

from github_mcp.config import get_settings

TIMEOUT_SECONDS = 20

# Letters, digits, ".", "_" and "-", but not a name made only of dots.
Repo = Annotated[
    str,
    Field(
        pattern=r"^[A-Za-z0-9_-]+/[A-Za-z0-9._-]*[A-Za-z0-9_-][A-Za-z0-9._-]*$",
        description="The repo as owner/name, for example pallets/itsdangerous",
    ),
]

MAX_TITLE_CHARS = 200
MAX_BODY_CHARS = 4_000
MAX_COMMENTS = 10
MAX_COMMENT_CHARS = 1_000
MAX_FILE_CHARS = 30_000
MAX_FOLDER_NAMES = 50

# GitHub returns issues and pull requests together, so finding enough issues can
# take several pages of 100. This stops a repo full of pull requests using many.
PAGE_SIZE = 100
MAX_PAGES = 5


class IssueSummary(BaseModel):
    number: int
    title: str
    state: str
    labels: list[str]
    comments: int
    created_at: str


class IssueList(BaseModel):
    issues: list[IssueSummary]
    more_available: bool


class Comment(BaseModel):
    author: str
    created_at: str
    body: str


class Issue(BaseModel):
    number: int
    title: str
    state: str
    author: str
    labels: list[str]
    created_at: str
    body: str
    comments: list[Comment]
    comments_left_out: int


class RepoFile(BaseModel):
    path: str
    text: str


async def list_issues(
    repo: str, state: Literal["open", "closed", "all"], limit: int
) -> IssueList:
    found: list[dict] = []
    more_pages = True
    async with _client() as client:
        for page in range(1, MAX_PAGES + 1):
            params = {"state": state, "per_page": PAGE_SIZE, "page": page}
            items = await _get(client, f"/repos/{repo}/issues", params)
            found += [item for item in items if "pull_request" not in item]
            more_pages = len(items) == PAGE_SIZE
            if len(found) >= limit or not more_pages:
                break

    issues = [
        IssueSummary(
            number=item["number"],
            title=cut(item["title"], MAX_TITLE_CHARS),
            state=item["state"],
            labels=_labels(item),
            comments=item["comments"],
            created_at=item["created_at"],
        )
        for item in found[:limit]
    ]
    return IssueList(issues=issues, more_available=len(found) > limit or more_pages)


async def get_issue(repo: str, number: int) -> Issue:
    async with _client() as client:
        item = await _get(client, f"/repos/{repo}/issues/{number}")
        if "pull_request" in item:
            raise ToolError(f"#{number} is a pull request, not an issue")
        comments = []
        if item["comments"]:
            comments = await _get(
                client,
                f"/repos/{repo}/issues/{number}/comments",
                {"per_page": MAX_COMMENTS},
            )

    return Issue(
        number=item["number"],
        title=cut(item["title"], MAX_TITLE_CHARS),
        state=item["state"],
        author=_author(item),
        labels=_labels(item),
        created_at=item["created_at"],
        body=cut(item["body"], MAX_BODY_CHARS),
        comments=[
            Comment(
                author=_author(comment),
                created_at=comment["created_at"],
                body=cut(comment["body"], MAX_COMMENT_CHARS),
            )
            for comment in comments
        ],
        comments_left_out=max(item["comments"] - len(comments), 0),
    )


async def get_file(repo: str, path: str) -> RepoFile:
    path = path.strip("/")
    if any(part in ("", ".", "..") for part in path.split("/")):
        raise ToolError("path must look like src/app/main.py")

    async with _client() as client:
        item = await _get(client, f"/repos/{repo}/contents/{quote(path)}")
    if isinstance(item, list):
        names = [entry["name"] for entry in item]
        shown = ", ".join(names[:MAX_FOLDER_NAMES])
        more = len(names) - MAX_FOLDER_NAMES
        rest = f" and {more} more" if more > 0 else ""
        raise ToolError(f"{path} is a folder. It contains: {shown}{rest}")
    if item["type"] != "file":
        raise ToolError(f"{path} is a {item['type']}, not a file")
    if item["encoding"] != "base64":
        raise ToolError(f"{path} is too large to read ({item['size']:,} bytes)")

    content = base64.b64decode(item["content"])
    try:
        text = content.decode("utf-8")
    except UnicodeDecodeError:
        text = "\0"
    if "\0" in text:
        raise ToolError(f"{path} is not a text file")
    return RepoFile(path=path, text=cut(text, MAX_FILE_CHARS))


def cut(text: str | None, limit: int) -> str:
    """Shorten text to the limit, saying how much was left out."""
    text = text or ""
    if len(text) <= limit:
        return text
    return f"{text[:limit]}\n[cut: {len(text) - limit:,} more characters]"


def _client() -> httpx2.AsyncClient:
    settings = get_settings()
    token = settings.github_token.get_secret_value()
    if not token:
        raise ToolError("GITHUB_TOKEN is not set in .env")
    return httpx2.AsyncClient(
        base_url=settings.github_api_url,
        headers=headers(token),
        timeout=TIMEOUT_SECONDS,
        # A renamed repo redirects to its new name. The token is not sent along
        # if a redirect leads to a different site.
        follow_redirects=True,
    )


def headers(token: str) -> dict[str, str]:
    return {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
    }


async def _get(
    client: httpx2.AsyncClient, path: str, params: dict[str, Any] | None = None
) -> Any:
    try:
        response = await client.get(path, params=params)
    except httpx2.HTTPError as exc:
        raise ToolError(f"Could not reach GitHub ({type(exc).__name__})") from exc
    if response.is_success:
        return response.json()
    raise ToolError(explain(response, "GITHUB_TOKEN", "read"))


def explain(response: httpx2.Response, token_name: str, action: str) -> str:
    """Turn an error from GitHub into a message without any secrets."""
    status = response.status_code
    out_of_requests = response.headers.get("x-ratelimit-remaining") == "0"
    if status == 429 or (
        status == 403 and (out_of_requests or "retry-after" in response.headers)
    ):
        return "GitHub's rate limit is used up. Try again later."
    if status == 401:
        return f"GitHub rejected the token. Check {token_name} in .env."
    if status == 403:
        return f"The GitHub token is not allowed to {action} this."
    if status == 404:
        return "Not found on GitHub. Check the name, or the repo may be private."
    if status == 410:
        return "Not available: it was deleted, or the repo has issues turned off."
    return f"GitHub returned an error (status {status})."


def _author(item: dict) -> str:
    # GitHub shows deleted accounts as "ghost".
    return (item["user"] or {}).get("login", "ghost")


def _labels(item: dict) -> list[str]:
    return [label["name"] for label in item["labels"]]
