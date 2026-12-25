"""The list of ingested repos, for the web page."""

from dataclasses import dataclass
from typing import Literal

from psycopg.rows import class_row

from app.db import connect


@dataclass(frozen=True)
class Repo:
    id: int
    name: str
    git_url: str
    status: Literal["ingesting", "ready", "failed"]
    files: int
    # Functions, methods, classes and the code around them.
    chunks: int


def list_repos() -> list[Repo]:
    with connect() as conn, conn.cursor(row_factory=class_row(Repo)) as cur:
        return cur.execute(
            "SELECT r.id, r.name, r.git_url, r.status, "
            "count(DISTINCT c.file_path) AS files, count(c.id) AS chunks "
            "FROM repos r LEFT JOIN code_chunks c ON c.repo_id = r.id "
            "GROUP BY r.id ORDER BY r.id"
        ).fetchall()
