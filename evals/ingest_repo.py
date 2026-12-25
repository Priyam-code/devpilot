"""Ingest a repo without starting the web server: on GitHub, or for the online demo.

    python ingest_repo.py https://github.com/pallets/itsdangerous
"""

import subprocess
import sys
import tempfile
from pathlib import Path

from openai import OpenAIError

from app.db import init_db
from app.ingest import ingest
from app.llm import LLMError, safe_message


def main(git_url: str) -> None:
    init_db()
    # Not in /data/repos: with another database, the same number is another repo.
    with tempfile.TemporaryDirectory() as folder:
        ingest.REPOS_DIR = Path(folder)
        _ingest(git_url)


def _ingest(git_url: str) -> None:
    try:
        result = ingest.ingest_repo(git_url)
    except (
        ingest.CloneError,
        ingest.InvalidGitUrl,
        ingest.RepoBusy,
        OpenAIError,
        LLMError,
    ) as exc:
        sys.exit(f"Error: {safe_message(exc)}")
    print(f"This is repo_id {result.repo_id}")
    counts = f"{result.files} files, {result.chunks} chunks, {result.embedded} embedded"
    print(counts, flush=True)
    # Always the newest code, so a different score can also come from a new version.
    subprocess.run(
        ["git", "log", "-1", "--format=Commit %h from %cs"],
        cwd=ingest.REPOS_DIR / str(result.repo_id),
        check=True,
    )


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage: python ingest_repo.py <git url>")
    main(sys.argv[1])
