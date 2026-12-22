"""The FastAPI application."""

from contextlib import asynccontextmanager
from typing import Annotated, Literal

from fastapi import FastAPI, HTTPException
from openai import OpenAIError
from pydantic import BaseModel, Field, StringConstraints

from app.agents.triage import IssueUnavailable, TriageFailed, TriageResult, triage
from app.db import check_database, init_db
from app.ingest.ingest import (
    CloneError,
    IngestResult,
    InvalidGitUrl,
    RepoBusy,
    ingest_repo,
)
from app.llm import LLMError, check_chat, check_embeddings, safe_message
from app.retrieval.answer import Answer, RepoNotFound, RepoNotReady, ask


@asynccontextmanager
async def lifespan(app: FastAPI):
    """FastAPI runs the part before "yield" once, when the server starts."""
    init_db()
    yield


app = FastAPI(title="DevPilot", lifespan=lifespan)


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
    gemini: EmbeddingHealth


# Each request here uses some of the free quota, so don't poll it.
@app.get("/health/llm", response_model_exclude_none=True)
def health_llm() -> LLMHealthResponse:
    """Make one tiny real call to each LLM provider and report the result."""
    chat_error = check_chat()
    vector_size, embed_error = check_embeddings()
    return LLMHealthResponse(
        groq=ProviderHealth(status="error" if chat_error else "ok", error=chat_error),
        gemini=EmbeddingHealth(
            status="error" if embed_error else "ok",
            error=embed_error,
            vector_size=vector_size,
        ),
    )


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


# Can take a few minutes, because the agent waits when Groq's limit is reached.
@app.post("/triage")
def triage_issue(request: TriageRequest) -> TriageResult:
    """Let the agent investigate a GitHub issue. Returns its answer and steps."""
    try:
        return triage(request.repo, request.issue_number)
    except RepoNotFound as exc:
        raise HTTPException(404, str(exc)) from exc
    except RepoNotReady as exc:
        raise HTTPException(409, str(exc)) from exc
    except IssueUnavailable as exc:
        raise HTTPException(400, str(exc)) from exc
    except TriageFailed as exc:
        raise HTTPException(502, str(exc)) from exc
