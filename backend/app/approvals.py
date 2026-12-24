"""The approval queue: the agent proposes, a person decides, plain code writes.

    pending -> approved -> done or failed
            -> rejected

This is the only part of the app that may use the GitHub write tools. An action
leaves "pending" in one database step that only one request can win, so it can
never run twice. Nothing is ever tried again by itself.
"""

import asyncio
import json
import os
import re
import sys
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Literal

import psycopg
from mcp import Client
from mcp.client.stdio import StdioServerParameters
from psycopg.rows import class_row
from psycopg.types.json import Jsonb

from app import demo
from app.agents.triage import Triage
from app.config import get_settings
from app.db import connect
from app.redact import remove_secrets
from github_mcp.write import MAX_COMMENT_CHARS

# Longer than the write server waits for GitHub, so its own error arrives first.
WRITE_TIMEOUT_SECONDS = 60

MAX_FILES_CHARS = 1_000
SIGNATURE = "*Written by DevPilot, an AI assistant, and approved by a person.*"

ActionName = Literal["add_label", "post_comment"]
Status = Literal["pending", "approved", "rejected", "done", "failed"]


@dataclass(frozen=True)
class Action:
    id: int
    repo: str
    issue_number: int
    action: ActionName
    # What the write tool gets: {"label": ...} or {"text": ...}.
    details: dict[str, Any]
    reason: str
    status: Status
    created_at: datetime
    decided_at: datetime | None


@dataclass(frozen=True)
class Decision:
    action: Action
    message: str


class ActionNotFound(Exception):
    """There is no action with this id."""


class AlreadyDecided(Exception):
    """The action was already approved or rejected."""


def propose(repo: str, issue_number: int, result: Triage, run_id: int) -> list[Action]:
    """Turn a triage result into two pending actions: a label and a comment.

    The repo and issue number come from the person who asked for the triage, never
    from the agent.
    """
    proposals = [
        ("add_label", {"label": result.label}),
        ("post_comment", {"text": write_comment(result)}),
    ]
    summary = remove_secrets(result.summary, get_settings())
    reason = f"{summary} (confidence: {result.confidence})"
    with connect() as conn, conn.transaction():
        # Makes a second triage of the same issue wait here until this one is saved.
        conn.execute(
            "SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))",
            [f"{repo.lower()}#{issue_number}"],
        )
        replaced = conn.execute(
            "UPDATE proposed_actions SET status = 'rejected', decided_at = now() "
            "WHERE lower(repo) = lower(%s) AND issue_number = %s "
            "AND status = 'pending' RETURNING id",
            [repo, issue_number],
        ).fetchall()
        for (action_id,) in replaced:
            _log(conn, action_id, "rejected", f"Replaced by triage run {run_id}")

        actions = []
        for action, details in proposals:
            saved = _fetch(
                conn,
                "INSERT INTO proposed_actions "
                "(repo, issue_number, action, details, reason, status) "
                "VALUES (%s, %s, %s, %s, %s, 'pending') RETURNING *",
                [repo, issue_number, action, Jsonb(details), reason],
            )[0]
            _log(conn, saved.id, "proposed", f"By triage run {run_id}")
            actions.append(saved)
    return actions


def list_actions(status: Status | None = None) -> list[Action]:
    """Return the actions, oldest first. Without a status, return all of them."""
    with connect() as conn:
        return _fetch(
            conn,
            "SELECT * FROM proposed_actions "
            "WHERE %(status)s::text IS NULL OR status = %(status)s ORDER BY id",
            {"status": status},
        )


def approve(action_id: int) -> Decision:
    """Run a pending action. A second approval never gets past the first line."""
    action = _decide(action_id, "approved")
    try:
        worked, message = asyncio.run(_run_write_tool(action))
    except Exception as exc:
        worked = False
        message = (
            f"The write tool stopped ({type(exc).__name__}). It may still have "
            "worked, so check the issue"
        )
    return Decision(_finish(action_id, "done" if worked else "failed", message), message)


def reject(action_id: int) -> Decision:
    """Close a pending action, so it can never run."""
    return Decision(_decide(action_id, "rejected"), "Nothing was sent to GitHub")


def write_comment(result: Triage) -> str:
    """Write the exact comment text, short enough for the write tool.

    Secrets are removed first. Cutting the text before that could leave half a
    token, which the filter wouldn't recognise.
    """
    settings = get_settings()
    files = ""
    for file in result.relevant_files:
        line = f"- `{remove_secrets(file, settings)}`\n"
        if len(files) + len(line) > MAX_FILES_CHARS:
            break
        files += line
    ending = f"\n\n**Relevant files**\n{files}" if files else "\n"
    ending = f"{ending}\n---\n{SIGNATURE}"

    # An invisible character after the @ stops GitHub from notifying that person.
    reply = remove_secrets(result.reply.strip() or result.summary.strip(), settings)
    reply = re.sub(r"@(?=\w)", "@\u200b", reply)
    space = MAX_COMMENT_CHARS - len(ending)
    if len(reply) > space:
        reply = f"{reply[: space - 3]}..."
    return reply + ending


def _decide(action_id: int, status: Literal["approved", "rejected"]) -> Action:
    with connect() as conn, conn.transaction():
        # The check and the change are one step, so of two requests at the same
        # moment only one finds the action still pending.
        decided = _fetch(
            conn,
            "UPDATE proposed_actions SET status = %s, decided_at = now() "
            "WHERE id = %s AND status = 'pending' RETURNING *",
            [status, action_id],
        )
        if decided:
            _log(conn, action_id, status, "By a person")
            return decided[0]
        row = conn.execute(
            "SELECT status FROM proposed_actions WHERE id = %s", [action_id]
        ).fetchone()
    if row is None:
        raise ActionNotFound(f"There is no action with id {action_id}")
    raise AlreadyDecided(f"Action {action_id} was already decided. It is: {row[0]}")


def _finish(action_id: int, status: Literal["done", "failed"], message: str) -> Action:
    with connect() as conn, conn.transaction():
        [action] = _fetch(
            conn,
            "UPDATE proposed_actions SET status = %s "
            "WHERE id = %s AND status = 'approved' RETURNING *",
            [status, action_id],
        )
        _log(conn, action_id, status, message)
    return action


async def _run_write_tool(action: Action) -> tuple[bool, str]:
    """Start the write server, run one tool, and return if it worked and its reply."""
    if demo.is_on():
        return False, demo.TURNED_OFF
    settings = get_settings()
    server = StdioServerParameters(
        command=sys.executable,
        args=["-m", "github_mcp.write_server"],
        env={
            "GITHUB_WRITE_TOKEN": settings.github_write_token.get_secret_value(),
            "WRITE_ALLOWED_REPOS": settings.write_allowed_repos,
            "DEPLOY_MODE": os.environ.get("DEPLOY_MODE", "local"),
            "PYTHONPATH": os.environ.get("PYTHONPATH", ""),
        },
    )
    arguments = {"repo": action.repo, "number": action.issue_number, **action.details}
    async with Client(server, read_timeout_seconds=WRITE_TIMEOUT_SECONDS) as client:
        result = await client.call_tool(action.action, arguments)
    if result.is_error:
        text = "".join(getattr(part, "text", "") for part in result.content)
        return False, text.removeprefix(f"Error executing tool {action.action}: ")
    return True, json.dumps(result.structured_content, ensure_ascii=False)


def _fetch(conn: psycopg.Connection, query: str, params: Any) -> list[Action]:
    with conn.cursor(row_factory=class_row(Action)) as cursor:
        return cursor.execute(query, params).fetchall()


def _log(conn: psycopg.Connection, action_id: int, event: str, details: str) -> None:
    """Add a line to the audit log, in the same transaction as the change itself."""
    conn.execute(
        "INSERT INTO audit_log (action_id, event, details) VALUES (%s, %s, %s)",
        [action_id, event, details.replace("\0", "")],
    )
