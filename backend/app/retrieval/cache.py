"""Remembers the answers of /ask for 24 hours, so a repeated question is free.

An answer is only reused if everything in its key is the same, and the repo wasn't
ingested again since. The question must be exactly the same text.
"""

import hashlib
import json
from dataclasses import asdict, dataclass
from typing import Any

from psycopg import Connection

from app.db import connect


@dataclass(frozen=True)
class CacheKey:
    repo_id: int
    # Goes up each time the repo is ingested. An answer about the old code can be
    # saved just after the cache was cleared, and this stops it from being used.
    repo_version: int
    question: str
    search_method: str
    top_k: int
    model: str

    def values(self) -> dict[str, Any]:
        # Postgres can't index very long texts, so it looks up this hash instead.
        question_hash = hashlib.sha256(self.question.encode()).hexdigest()
        return asdict(self) | {"question_hash": question_hash}


def load(key: CacheKey) -> dict[str, Any] | None:
    """Return the saved answer, or None if there isn't one that is still good."""
    with connect() as conn:
        row = conn.execute(
            """
            SELECT answer FROM answer_cache
            WHERE repo_id = %(repo_id)s
                AND question_hash = %(question_hash)s
                AND search_method = %(search_method)s
                AND top_k = %(top_k)s
                AND model = %(model)s
                AND repo_version = %(repo_version)s
                AND created_at > now() - interval '24 hours'
            """,
            key.values(),
        ).fetchone()
    return row[0] if row else None


def save(key: CacheKey, answer: dict[str, Any]) -> None:
    # Postgres can't store the \0 character.
    text = json.dumps(answer).replace("\\u0000", "")
    with connect() as conn:
        conn.execute(
            "DELETE FROM answer_cache WHERE created_at <= now() - interval '24 hours'"
        )
        conn.execute(
            """
            INSERT INTO answer_cache (
                repo_id, question_hash, search_method, top_k, model,
                repo_version, question, answer
            ) VALUES (
                %(repo_id)s, %(question_hash)s, %(search_method)s, %(top_k)s, %(model)s,
                %(repo_version)s, %(question)s, %(answer)s
            )
            ON CONFLICT (repo_id, question_hash, search_method, top_k, model)
            DO UPDATE SET
                repo_version = excluded.repo_version,
                answer = excluded.answer,
                created_at = now()
            """,
            key.values() | {"answer": text},
        )


def clear(conn: Connection, repo_id: int) -> None:
    """Forget all answers about one repo."""
    conn.execute("DELETE FROM answer_cache WHERE repo_id = %s", [repo_id])
