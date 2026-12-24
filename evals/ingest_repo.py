"""Ingest a repo without starting the web server, such as on GitHub.

    python ingest_repo.py https://github.com/pallets/itsdangerous
"""

import subprocess
import sys

from openai import OpenAIError

from app.db import init_db
from app.ingest import ingest
from app.llm import LLMError, safe_message


def main(git_url: str) -> None:
    init_db()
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
