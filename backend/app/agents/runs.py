"""Saves each triage run and its steps, so you can see how it got its answer."""

from dataclasses import dataclass
from typing import Literal

from app.db import connect

StepKind = Literal["thought", "tool_call", "tool_result", "error", "answer"]


@dataclass(frozen=True)
class Step:
    # Which call to the chat model this belongs to. 0 is reading the issue,
    # which happens before the first one.
    step: int
    kind: StepKind
    tool: str | None
    content: str


class Run:
    """One triage run. Steps are saved straight away, so failed runs keep theirs."""

    def __init__(self, repo_id: int, issue_number: int):
        self.steps: list[Step] = []
        with connect() as conn:
            [self.id] = conn.execute(
                "INSERT INTO triage_runs (repo_id, issue_number, status) "
                "VALUES (%s, %s, 'running') RETURNING id",
                [repo_id, issue_number],
            ).fetchone()

    def save(
        self, step: int, kind: StepKind, content: str, tool: str | None = None
    ) -> None:
        # Postgres can't store the \0 character in text.
        saved = Step(step, kind, tool, content.replace("\0", ""))
        self.steps.append(saved)
        with connect() as conn:
            conn.execute(
                "INSERT INTO triage_steps (run_id, step, kind, tool, content) "
                "VALUES (%s, %s, %s, %s, %s)",
                [self.id, saved.step, saved.kind, saved.tool, saved.content],
            )

    def finish(
        self, label: str, relevant_files: list[str], summary: str, confidence: str
    ) -> None:
        with connect() as conn:
            conn.execute(
                "UPDATE triage_runs SET status = 'done', label = %s, "
                "relevant_files = %s, summary = %s, confidence = %s WHERE id = %s",
                [label, relevant_files, summary, confidence, self.id],
            )

    def fail(self, error: str) -> None:
        with connect() as conn:
            conn.execute(
                "UPDATE triage_runs SET status = 'failed', error = %s WHERE id = %s",
                [error.replace("\0", ""), self.id],
            )
