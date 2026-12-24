"""Clone a git repo, chunk its Python files, embed the chunks and save them."""

import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

import psycopg
from pgvector import Vector

from app import llm
from app.db import connect
from app.ingest.chunker import Chunk, chunk_file
from app.retrieval import cache

REPOS_DIR = Path("/data/repos")
SKIP_DIRS = {"tests", "venv", ".venv", ".git"}
CLONE_TIMEOUT_SECONDS = 300

# The embedding model reads about 2,048 tokens. Longer chunks are embedded by
# their first part, but always saved in full.
MAX_EMBED_CHARS = 6000


class InvalidGitUrl(ValueError):
    """The git URL is not one we accept."""


class CloneError(Exception):
    """git could not clone the repo."""


class RepoBusy(Exception):
    """The repo is already being ingested."""


@dataclass(frozen=True)
class IngestResult:
    repo_id: int
    files: int
    chunks: int
    embedded: int
    skipped: int


def ingest_repo(git_url: str) -> IngestResult:
    """Ingest a repo, or bring an already ingested one up to date."""
    git_url = clean_git_url(git_url)
    with connect() as conn:
        repo_id = _get_or_create_repo(conn, git_url)
        # The lock is released when the connection closes, even after a crash.
        [locked] = conn.execute(
            "SELECT pg_try_advisory_lock(%s)", [repo_id]
        ).fetchone()
        if not locked:
            raise RepoBusy("This repo is already being ingested")
        _set_status(conn, repo_id, "ingesting")
        try:
            return _ingest(conn, repo_id, git_url)
        except Exception:
            _set_status(conn, repo_id, "failed")
            raise


def _ingest(conn: psycopg.Connection, repo_id: int, git_url: str) -> IngestResult:
    folder = REPOS_DIR / str(repo_id)
    clone_repo(git_url, folder)

    files = 0
    chunks: list[Chunk] = []
    for path in find_python_files(folder):
        file_chunks = chunk_file(path, path.relative_to(folder).as_posix())
        if file_chunks is not None:
            files += 1
            chunks += file_chunks

    embeddings = _load_embeddings(conn, repo_id)
    # Keyed by hash, so the same code twice in one file is embedded once.
    new = {c.content_hash: c for c in chunks if c.content_hash not in embeddings}
    new_chunks = list(new.values())

    for start in range(0, len(new_chunks), llm.EMBED_BATCH_SIZE):
        batch = new_chunks[start : start + llm.EMBED_BATCH_SIZE]
        vectors = llm.embed([chunk.embed_text[:MAX_EMBED_CHARS] for chunk in batch])
        for chunk, vector in zip(batch, vectors, strict=True):
            embeddings[chunk.content_hash] = Vector(vector)
        # Save now, so a later failure doesn't lose this batch's embeddings.
        with conn.transaction():
            _insert_chunks(conn, repo_id, batch, embeddings)

    # Replace every row, so moved code gets its new line numbers and deleted
    # code disappears. Readers see either the old rows or the new ones.
    with conn.transaction():
        conn.execute("DELETE FROM code_chunks WHERE repo_id = %s", [repo_id])
        _insert_chunks(conn, repo_id, chunks, embeddings)
        conn.execute("UPDATE repos SET version = version + 1 WHERE id = %s", [repo_id])
        cache.clear(conn, repo_id)
        _set_status(conn, repo_id, "ready")

    return IngestResult(
        repo_id=repo_id,
        files=files,
        chunks=len(chunks),
        embedded=len(new_chunks),
        skipped=len(chunks) - len(new_chunks),
    )


def clean_git_url(git_url: str) -> str:
    """Check a git URL and return it in one standard form."""
    try:
        parts = urlsplit(git_url.strip())
    except ValueError as exc:
        raise InvalidGitUrl("That is not a valid URL") from exc
    if parts.scheme != "https" or not parts.hostname:
        raise InvalidGitUrl("The git URL must start with https://")
    if "@" in parts.netloc:
        raise InvalidGitUrl("The git URL must not contain a login or token")
    path = parts.path.rstrip("/").removesuffix(".git")
    if not path.strip("/") or parts.query or parts.fragment:
        raise InvalidGitUrl("The git URL must look like https://github.com/owner/repo")
    return f"https://{parts.netloc.lower()}{path}"


def clone_repo(git_url: str, folder: Path) -> None:
    """Clone only the latest version of a repo, replacing any earlier clone."""
    if folder.exists():
        shutil.rmtree(folder)
    folder.parent.mkdir(parents=True, exist_ok=True)
    try:
        subprocess.run(
            ["git", "clone", "--depth", "1", "--", git_url, str(folder)],
            check=True,
            capture_output=True,
            text=True,
            timeout=CLONE_TIMEOUT_SECONDS,
            # Fail instead of asking for a login, and never leave https.
            env=os.environ
            | {"GIT_TERMINAL_PROMPT": "0", "GIT_ALLOW_PROTOCOL": "https"},
        )
    except subprocess.TimeoutExpired as exc:
        raise CloneError(
            f"Cloning took longer than {CLONE_TIMEOUT_SECONDS} seconds"
        ) from exc
    except subprocess.CalledProcessError as exc:
        raise CloneError(f"Could not clone the repo: {exc.stderr.strip()}") from exc


def find_python_files(folder: Path) -> list[Path]:
    """List the .py files to ingest, in a stable order."""
    found: list[Path] = []
    for parent, dirs, names in os.walk(folder):
        # Editing dirs in place stops os.walk from entering the skipped ones.
        dirs[:] = [name for name in dirs if name not in SKIP_DIRS]
        found += [Path(parent, name) for name in names if name.endswith(".py")]
    # A symlink could point at a file outside the repo.
    return sorted(path for path in found if not path.is_symlink())


def _get_or_create_repo(conn: psycopg.Connection, git_url: str) -> int:
    # The DO UPDATE changes nothing, but makes RETURNING work for existing rows.
    [repo_id] = conn.execute(
        """
        INSERT INTO repos (git_url, name, status) VALUES (%s, %s, 'ingesting')
        ON CONFLICT (git_url) DO UPDATE SET git_url = EXCLUDED.git_url
        RETURNING id
        """,
        [git_url, git_url.rsplit("/", 1)[-1]],
    ).fetchone()
    return repo_id


def _set_status(conn: psycopg.Connection, repo_id: int, status: str) -> None:
    conn.execute("UPDATE repos SET status = %s WHERE id = %s", [status, repo_id])


def _load_embeddings(conn: psycopg.Connection, repo_id: int) -> dict[str, Vector]:
    rows = conn.execute(
        """
        SELECT DISTINCT ON (content_hash) content_hash, embedding
        FROM code_chunks WHERE repo_id = %s
        """,
        [repo_id],
    )
    return dict(rows.fetchall())


def _insert_chunks(
    conn: psycopg.Connection,
    repo_id: int,
    chunks: list[Chunk],
    embeddings: dict[str, Vector],
) -> None:
    with conn.cursor() as cursor:
        cursor.executemany(
            """
            INSERT INTO code_chunks (
                repo_id, file_path, symbol_name, symbol_type,
                start_line, end_line, code, content_hash, embedding
            ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
            """,
            [
                (
                    repo_id,
                    chunk.file_path,
                    chunk.symbol_name,
                    chunk.symbol_type,
                    chunk.start_line,
                    chunk.end_line,
                    chunk.code,
                    chunk.content_hash,
                    embeddings[chunk.content_hash],
                )
                for chunk in chunks
            ],
        )
