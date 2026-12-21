"""The FastAPI application."""

from typing import Literal

from fastapi import FastAPI
from pydantic import BaseModel

from app.db import check_database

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
