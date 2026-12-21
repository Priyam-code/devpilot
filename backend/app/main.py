"""The FastAPI application."""

from typing import Literal

from fastapi import FastAPI
from pydantic import BaseModel

from app.db import check_database
from app.llm import check_chat, check_embeddings

app = FastAPI(title="DevPilot")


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
