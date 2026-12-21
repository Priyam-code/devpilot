"""Find the code chunks closest in meaning to a question."""

from dataclasses import dataclass

from pgvector import Vector

from app import llm
from app.db import connect

TOP_CHUNKS = 8


@dataclass(frozen=True)
class SearchResult:
    file_path: str
    symbol_name: str
    start_line: int
    end_line: int
    code: str

    @property
    def label(self) -> str:
        return f"{self.file_path}:{self.start_line}-{self.end_line}"


def search(repo_id: int, question: str, limit: int = TOP_CHUNKS) -> list[SearchResult]:
    """Return a repo's closest chunks to the question, best match first."""
    [vector] = llm.embed([question])
    with connect() as conn:
        # <=> is pgvector's cosine distance: 0 means the same direction.
        rows = conn.execute(
            """
            SELECT file_path, symbol_name, start_line, end_line, code
            FROM code_chunks
            WHERE repo_id = %s
            ORDER BY embedding <=> %s, id
            LIMIT %s
            """,
            [repo_id, Vector(vector), limit],
        ).fetchall()
    return [SearchResult(*row) for row in rows]
