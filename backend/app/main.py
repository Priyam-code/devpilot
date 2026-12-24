"""The FastAPI application."""

from collections.abc import Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, HTTPException, Request
from openai import OpenAIError
from pydantic import BaseModel, Field, StringConstraints

from app import approvals, tracing, usage
from app.agents.investigate import (
    InvestigationFailed,
    InvestigationResult,
    investigate,
)
from app.agents.triage import IssueUnavailable, TriageFailed, TriageResult, triage
from app.agents.workspace import BranchUnavailable
from app.approvals import Action, ActionNotFound, AlreadyDecided, Decision
from app.db import check_database, init_db
from app.ingest.ingest import (
    CloneError,
    IngestResult,
    InvalidGitUrl,
    RepoBusy,
    ingest_repo,
)
from app.llm import (
    LLMError,
    check_chat,
    check_embeddings,
    check_subagent,
    safe_message,
)
from app.retrieval.answer import Answer, RepoNotFound, RepoNotReady, ask


@asynccontextmanager
async def lifespan(app: FastAPI):
    """FastAPI runs the part before "yield" at the start, and the rest at the end."""
    init_db()
    yield
    tracing.flush()


async def note_endpoint(request: Request) -> None:
    """Remember the route, so usage.py can count model calls per endpoint."""
    usage.endpoint.set(request.scope["route"].path)


# FastAPI runs a dependency before the route. This one runs before every route. It
# must be "async def": a plain "def" would run in another thread and be forgotten.
app = FastAPI(
    title="DevPilot", lifespan=lifespan, dependencies=[Depends(note_endpoint)]
)


class HealthResponse(BaseModel):
    status: Literal["ok"]
    database: Literal["reachable", "unreachable"]


# A plain "def" route runs in a worker thread, so a slow database check
# doesn't block other requests.
@app.get("/health")
def health() -> HealthResponse:
    """Report that the API is running and whether it can reach the database."""
    database = "reachable" if check_database() else "unreachable"
    return HealthResponse(status="ok", database=database)


class ProviderHealth(BaseModel):
    status: Literal["ok", "error"]
    error: str | None = None


class EmbeddingHealth(ProviderHealth):
    vector_size: int | None = None


class LLMHealthResponse(BaseModel):
    groq: ProviderHealth
    groq_subagent: ProviderHealth
    gemini: EmbeddingHealth


# Each request here uses some of the free quota, so don't poll it.
@app.get("/health/llm", response_model_exclude_none=True)
def health_llm() -> LLMHealthResponse:
    """Make one tiny real call to each model and report the result."""
    chat_error = check_chat()
    subagent_error = check_subagent()
    vector_size, embed_error = check_embeddings()
    return LLMHealthResponse(
        groq=ProviderHealth(status="error" if chat_error else "ok", error=chat_error),
        groq_subagent=ProviderHealth(
            status="error" if subagent_error else "ok", error=subagent_error
        ),
        gemini=EmbeddingHealth(
            status="error" if embed_error else "ok",
            error=embed_error,
            vector_size=vector_size,
        ),
    )


@app.get("/usage")
def get_usage() -> usage.Usage:
    """Show the model calls and tokens of the last 24 hours against the limits."""
    return usage.get_usage()


class RepoRequest(BaseModel):
    git_url: str


@app.post("/repos")
def add_repo(request: RepoRequest) -> IngestResult:
    """Ingest a git repo. The request stays open until ingestion finishes."""
    try:
        return ingest_repo(request.git_url)
    except (InvalidGitUrl, CloneError) as exc:
        raise HTTPException(400, str(exc)) from exc
    except RepoBusy as exc:
        raise HTTPException(409, str(exc)) from exc
    except (OpenAIError, LLMError) as exc:
        detail = f"Embedding failed: {safe_message(exc)}"
        raise HTTPException(502, detail) from exc


class AskRequest(BaseModel):
    repo_id: int
    question: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)
    ]


@app.post("/ask")
def ask_question(request: AskRequest) -> Answer:
    """Answer a question about an ingested repo, with the code it's based on."""
    try:
        return ask(request.repo_id, request.question)
    except RepoNotFound as exc:
        raise HTTPException(404, str(exc)) from exc
    except RepoNotReady as exc:
        raise HTTPException(409, str(exc)) from exc
    except (OpenAIError, LLMError) as exc:
        detail = f"Answering failed: {safe_message(exc)}"
        raise HTTPException(502, detail) from exc


class TriageRequest(BaseModel):
    # A GitHub repo as owner/name, for example pallets/itsdangerous.
    repo: Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_-]+/[A-Za-z0-9._-]+$")]
    issue_number: Annotated[int, Field(ge=1, le=2_147_483_647)]


@dataclass(frozen=True)
class TriageResponse(TriageResult):
    # Waiting for a person to approve or reject them.
    actions: list[Action]


# Can take a few minutes, because the agent waits when Groq's limit is reached.
@app.post("/triage")
def triage_issue(request: TriageRequest) -> TriageResponse:
    """Let the agent investigate a GitHub issue, and propose a label and comment.

    Nothing is written to GitHub. The proposals wait in GET /actions.
    """
    try:
        done = triage(request.repo, request.issue_number)
    except RepoNotFound as exc:
        raise HTTPException(404, str(exc)) from exc
    except RepoNotReady as exc:
        raise HTTPException(409, str(exc)) from exc
    except IssueUnavailable as exc:
        raise HTTPException(400, str(exc)) from exc
    except TriageFailed as exc:
        raise HTTPException(502, str(exc)) from exc
    actions = approvals.propose(
        request.repo, request.issue_number, done.result, done.run_id
    )
    return TriageResponse(done.run_id, done.result, done.steps, actions)


class InvestigateRequest(BaseModel):
    # A repo as owner/name. It can be on GitHub or in /local-repos.
    repo: Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_-]+/[A-Za-z0-9._-]+$")]
    branch: Annotated[
        str, StringConstraints(pattern=r"^[A-Za-z0-9_][A-Za-z0-9._/-]*$", max_length=200)
    ]
    bug_report: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4_000)
    ]


# Takes several minutes, because the agents wait when Groq's limit is reached.
@app.post("/investigate")
def investigate_bug(request: InvestigateRequest) -> InvestigationResult:
    """Let a lead agent and its helpers look for the cause of a bug on one branch.

    Returns the report and every step. The suggested fix is not applied.
    """
    try:
        return investigate(request.repo, request.branch, request.bug_report)
    except BranchUnavailable as exc:
        raise HTTPException(404, str(exc)) from exc
    except InvestigationFailed as exc:
        raise HTTPException(502, str(exc)) from exc


def refuse_other_websites(request: Request) -> None:
    """Stop other web pages open in your browser from approving actions.

    Browsers add an Origin header that names the page a request came from. The
    host check stops a site that points its own name at this computer.
    """
    origin = request.headers.get("origin")
    host = request.headers.get("host", "")
    if request.url.hostname not in ("127.0.0.1", "localhost") or (
        origin is not None and origin != f"http://{host}"
    ):
        raise HTTPException(403, "Only this computer's own pages can use this")


@app.get("/actions", dependencies=[Depends(refuse_other_websites)])
def get_actions(status: approvals.Status | None = None) -> list[Action]:
    """List what the agent proposed. Use status=pending to see what needs you."""
    return approvals.list_actions(status)


@app.post("/actions/{action_id}/approve", dependencies=[Depends(refuse_other_websites)])
def approve_action(action_id: int) -> Decision:
    """Send one pending action to GitHub. This works only once per action."""
    return _decide(approvals.approve, action_id)


@app.post("/actions/{action_id}/reject", dependencies=[Depends(refuse_other_websites)])
def reject_action(action_id: int) -> Decision:
    """Close one pending action, so it never runs."""
    return _decide(approvals.reject, action_id)


def _decide(decide: Callable[[int], Decision], action_id: int) -> Decision:
    try:
        return decide(action_id)
    except ActionNotFound as exc:
        raise HTTPException(404, str(exc)) from exc
    except AlreadyDecided as exc:
        raise HTTPException(409, str(exc)) from exc
