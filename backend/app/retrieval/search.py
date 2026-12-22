"""Find the code chunks that best match a question.

vector_search matches meaning, keyword_search matches words, and hybrid_search
combines the two.
"""

import hashlib
from dataclasses import dataclass

from pgvector import Vector

from app import llm
from app.config import get_settings
from app.db import connect

# How many results hybrid search takes from each of the other two.
HYBRID_CANDIDATES = 20

# Softens the gap between 1st place and the rest. 60 is the usual choice.
RRF_K = 60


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


def hybrid_search(
    repo_id: int, question: str, k: int
) -> list[SearchResult]:
    """Return the k best chunks by meaning and by words together."""
    rankings = [
        vector_search(repo_id, question, HYBRID_CANDIDATES),
        keyword_search(repo_id, question, HYBRID_CANDIDATES),
    ]
    return merge_rankings(rankings)[:k]


def merge_rankings(rankings: list[list[SearchResult]]) -> list[SearchResult]:
    """Merge ranked lists with reciprocal rank fusion (RRF).

    A chunk gets 1 / (60 + position) points from each list it's in, so chunks
    found by both searches rise to the top. Ties keep the first list's order.
    """
    points: dict[SearchResult, float] = {}
    for ranking in rankings:
        for position, chunk in enumerate(ranking, start=1):
            points[chunk] = points.get(chunk, 0) + 1 / (RRF_K + position)
    return sorted(points, key=points.get, reverse=True)


def vector_search(
    repo_id: int, question: str, k: int
) -> list[SearchResult]:
    """Return a repo's closest chunks to the question, best match first."""
    [vector] = embed_questions([question])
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
            [repo_id, vector, k],
        ).fetchall()
    return [SearchResult(*row) for row in rows]


def keyword_search(
    repo_id: int, question: str, k: int
) -> list[SearchResult]:
    """Return the chunks that best match the question's words, best match first."""
    with connect() as conn:
        # The query matches any of the question's words ("|" means "or"). The
        # english setting stems them and drops common ones like "how".
        rows = conn.execute(
            """
            WITH query AS (
                SELECT string_agg(quote_literal(lexeme), ' | ')::tsquery AS words
                FROM unnest(to_tsvector('english', split_identifiers(%s)))
            )
            SELECT file_path, symbol_name, start_line, end_line, code
            FROM code_chunks, query
            WHERE repo_id = %s AND keyword_stems @@ words
            ORDER BY ts_rank(keyword_stems, words) DESC, id
            LIMIT %s
            """,
            [question, repo_id, k],
        ).fetchall()
    return [SearchResult(*row) for row in rows]


def embed_questions(questions: list[str]) -> list[Vector]:
    """Return one vector per question, embedding only those not seen before."""
    model = get_settings().embed_model
    hashes = [hashlib.sha256(question.encode()).hexdigest() for question in questions]
    with connect() as conn:
        rows = conn.execute(
            """
            SELECT question_hash, embedding FROM query_embeddings
            WHERE model = %s AND question_hash = ANY(%s)
            """,
            [model, hashes],
        )
        vectors = dict(rows.fetchall())

        new = {h: q for h, q in zip(hashes, questions) if h not in vectors}
        if new:
            embedded = llm.embed(list(new.values()))
            for (question_hash, question), vector in zip(new.items(), embedded):
                vectors[question_hash] = Vector(vector)
                conn.execute(
                    """
                    INSERT INTO query_embeddings
                        (model, question_hash, question, embedding)
                    VALUES (%s, %s, %s, %s)
                    ON CONFLICT DO NOTHING
                    """,
                    [model, question_hash, question, vectors[question_hash]],
                )
    return [vectors[question_hash] for question_hash in hashes]
