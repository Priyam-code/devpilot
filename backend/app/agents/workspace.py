"""A temporary copy of one branch, and the helpers' tools that look at it.

It remembers every line, commit and failing test that a helper saw. The report may
only use those, so the agents can't make up evidence.

All tools only read. Problems are raised as ToolProblem, so the model can react.
"""

import json
import os
import re
import shutil
import subprocess
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from openai import OpenAIError

from app import tracing
from app.config import get_settings
from app.db import connect
from app.ingest.chunker import Chunk, chunk_file
from app.ingest.ingest import MAX_EMBED_CHARS, find_python_files
from app.llm import EMBED_BATCH_SIZE, LLMError, embed, safe_message
from app.retrieval.search import embed_questions
from app.sandbox import SandboxError, SandboxResult, run_tests

# Repos on this computer, as owner/name. Used before GitHub. See docker-compose.yml.
LOCAL_REPOS_DIR = Path("/local-repos")
GIT_TIMEOUT_SECONDS = 120

# history_checker sees only the newest commits, and only one at a time.
MAX_COMMITS = 5

SEARCH_RESULTS = 4
MAX_CHUNK_CHARS = 1_200
MAX_FILE_LINES = 120
MAX_TOOL_CHARS = 5_500


class BranchUnavailable(Exception):
    """The repo or branch could not be copied."""


class ToolProblem(Exception):
    """A tool can't do what the model asked. The message goes back to the model."""


class Workspace:
    def __init__(self, folder: Path, commits: int = MAX_COMMITS):
        self.folder = folder
        # What the helpers saw. Only this can be used in the report.
        self.lines_seen: dict[str, set[int]] = {}
        self.commits_opened: set[str] = set()
        self.tests_failed: list[str] = []
        # The first run of all tests, to compare a fix with.
        self.baseline: SandboxResult | None = None
        self._commits = min(commits, MAX_COMMITS)
        self._index: list[tuple[Chunk, list[float]]] | None = None

    # code_searcher

    def search_code(self, query: str) -> str:
        """Search the Python code by meaning. Returns the best matching functions and
        classes, with line numbers. Tests are not included.

        Args:
            query: What the code does, or the name of a function or class.
        """
        if not query.strip():
            raise ToolProblem("query must be some text to search for")
        try:
            [question] = embed_questions([query.strip()])
            index = self._load_index()
        except (OpenAIError, LLMError) as exc:
            raise ToolProblem(f"Search failed: {safe_message(exc)}") from exc
        question = question.to_list()
        # The vectors have length 1, so this is the cosine similarity.
        ranked = sorted(
            index,
            key=lambda item: -sum(a * b for a, b in zip(item[1], question)),
        )
        blocks = [
            f"{chunk.file_path} {chunk.symbol_name}\n"
            + self._show(chunk.file_path, chunk.start_line, chunk.end_line, MAX_CHUNK_CHARS)
            for chunk, _ in ranked[:SEARCH_RESULTS]
        ]
        return "\n\n".join(blocks) or "No code found"

    def get_file(self, path: str, start_line: int = 1, end_line: int | None = None) -> str:
        """Read a file, or some of its lines. Shows at most 120 lines at a time.

        Args:
            path: The full path in the repo, for example src/app/main.py
            start_line: The first line to show.
            end_line: The last line to show.
        """
        path = self.find_file(path)
        total = len(self.read_lines(path))
        if start_line < 1 or start_line > max(total, 1):
            raise ToolProblem(f"{path} has {total} lines")
        last = min(end_line or total, total, start_line + MAX_FILE_LINES - 1)
        if last < start_line:
            raise ToolProblem("end_line must not be before start_line")
        shown = self._show(path, start_line, last, MAX_TOOL_CHARS)
        return f"{path} ({total} lines)\n{shown}"

    # history_checker

    def git_log(self) -> str:
        """List the newest commits of this branch, newest first, with their files."""
        entries = []
        for commit in self.recent_commits():
            subject, *files = self._git(
                "show", "--format=%s", "--name-only", commit
            ).split("\n")
            names = [name for name in files if name]
            more = f" and {len(names) - 5} more" if len(names) > 5 else ""
            entries.append(f"{commit} {subject}\n  files: {', '.join(names[:5])}{more}")
        return "\n".join(entries)

    def git_diff(self, commit: str) -> str:
        """Show what one commit from git_log changed.

        Args:
            commit: The id of the commit, as git_log shows it.
        """
        recent = self.recent_commits()
        is_id = re.fullmatch(r"[0-9a-f]{7,40}", commit.strip())
        found = [c for c in recent if is_id and commit.strip().startswith(c)]
        if not found:
            # Ranges and older commits are refused too.
            raise ToolProblem(f"Give one commit id from git_log: {', '.join(recent)}")
        diff = self._git("show", "--format=%h %s", "--no-ext-diff", "--no-textconv", found[0])
        self.commits_opened.add(found[0])
        return _cut(diff)

    # test_runner

    def run_tests(self, test_path: str | None = None) -> str:
        """Run the repo's tests with pytest, and show which ones fail and why.

        Args:
            test_path: A file, folder or test, such as tests/test_a.py::test_b.
                Leave it out to run all tests.
        """
        result = _run_tests(self.folder, test_path)
        if not test_path and self.baseline is None:
            self.baseline = result
        for test in result.failed_tests:
            if test not in self.tests_failed:
                self.tests_failed.append(test)
        return (
            f"{result.status}: {result.passed} passed, {result.failed} failed, "
            f"{result.errors} errors\n{result.output}"
        ).strip()

    # used by our own code, not by the models

    def recent_changes(self, limit: int) -> str:
        """Show the newest commits and what each one changed, without the tests."""
        commits = self.recent_commits()
        shown = []
        for commit in commits:
            diff = self._git(
                "show", "--format=%h %s", "--unified=1", "--no-ext-diff",
                "--no-textconv", commit, "--", ".", ":!tests",
            )  # fmt: skip
            size = limit // len(commits)
            if not diff:
                diff = f"{commit} changed only tests, or nothing"
            elif len(diff) > size:
                diff = f"{diff[:size]}\n[cut: history_checker can read the rest]"
            else:
                self.commits_opened.add(commit)
            shown.append(diff)
        return "\n\n".join(shown)

    def test_with(self, files: dict[str, str]) -> SandboxResult:
        """Run all tests on another copy, in which these files have new text."""
        with tempfile.TemporaryDirectory(prefix="investigate_fix_") as parent:
            copy = Path(parent, "repo")
            shutil.copytree(self.folder, copy, ignore=shutil.ignore_patterns(".git"))
            for name, text in files.items():
                (copy / name).write_text(text, "utf-8", newline="\n")
            return _run_tests(copy)

    def recent_commits(self) -> list[str]:
        return self._git("log", f"-{self._commits}", "--format=%h").split()

    def find_file(self, path: str) -> str:
        """Return the repo's own path for a file, or raise ToolProblem."""
        files = self.files()
        path = path.strip().removeprefix("./").removeprefix("/")
        if path in files:
            return path
        # Models often leave out the first folder.
        fits = [file for file in files if path and file.endswith(f"/{path}")]
        if len(fits) == 1:
            return fits[0]
        code = [file for file in files if file.endswith(".py")]
        raise ToolProblem(f"There is no file {path}. Python files: {', '.join(code[:40])}")

    def files(self) -> list[str]:
        """List the files in git, so nothing outside the repo can be opened."""
        listed = self._git("ls-files", "-z").split("\0")
        return [
            file
            for file in listed
            if (self.folder / file).is_file() and not (self.folder / file).is_symlink()
        ]

    def read_lines(self, path: str) -> list[str]:
        text = (self.folder / path).read_bytes().decode("utf-8", "replace")
        return text.replace("\r\n", "\n").removesuffix("\n").split("\n")

    def _show(self, path: str, start: int, end: int, limit: int) -> str:
        """Return numbered lines, and remember exactly the ones that were shown."""
        shown: list[str] = []
        size = 0
        for number, line in enumerate(self.read_lines(path)[start - 1 : end], start):
            text = f"{number}: {line[:500]}"
            size += len(text) + 1
            if size > limit and shown:
                shown.append(f"[cut: read on with get_file, from line {number}]")
                break
            shown.append(text)
            self.lines_seen.setdefault(path, set()).add(number)
        return "\n".join(shown)

    def _load_index(self) -> list[tuple[Chunk, list[float]]]:
        """Embed the branch's code. Code that was embedded before is not sent again."""
        if self._index is not None:
            return self._index
        chunks: list[Chunk] = []
        for path in find_python_files(self.folder):
            name = path.relative_to(self.folder).as_posix()
            chunks += chunk_file(path, name) or []
        self._index = list(zip(chunks, _embed_chunks(chunks), strict=True))
        return self._index

    def _git(self, *args: str) -> str:
        return _git(*args, folder=self.folder)


@contextmanager
def open_workspace(
    repo: str, branch: str, commits: int = MAX_COMMITS
) -> Iterator[Workspace]:
    """Copy one branch to a temporary folder, and delete it afterwards."""
    local = LOCAL_REPOS_DIR / repo
    if (local / ".git").exists():
        source, protocol = f"file://{local}", "file"
    else:
        source, protocol = f"https://github.com/{repo}", "https"
    with tempfile.TemporaryDirectory(prefix="investigate_") as parent:
        folder = Path(parent, "repo")
        try:
            with tracing.span("copy branch"):
                _git(
                    "clone",
                    "--quiet",
                    # Only this branch, so the names of other branches never show up.
                    "--single-branch",
                    "--no-tags",
                    f"--branch={branch}",
                    # One more than is shown, so the oldest one still has a diff.
                    f"--depth={MAX_COMMITS + 1}",
                    # Links become plain files, so they can't point outside the repo.
                    "--config=core.symlinks=false",
                    "--",
                    source,
                    str(folder),
                    protocol=protocol,
                )
        except subprocess.CalledProcessError as exc:
            raise BranchUnavailable(
                f"Could not copy branch {branch} of {repo}: {exc.stderr.strip()[-300:]}"
            ) from exc
        except subprocess.TimeoutExpired as exc:
            raise BranchUnavailable(f"Copying {repo} took too long") from exc
        yield Workspace(folder, commits)


def _git(*args: str, folder: Path | None = None, protocol: str = "none") -> str:
    done = subprocess.run(
        ["git", *args],
        cwd=folder,
        check=True,
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        timeout=GIT_TIMEOUT_SECONDS,
        env=os.environ | {"GIT_TERMINAL_PROMPT": "0", "GIT_ALLOW_PROTOCOL": protocol},
    )
    return done.stdout.strip("\n")


def _run_tests(folder: Path, test_path: str | None = None) -> SandboxResult:
    try:
        return run_tests(folder, test_path)
    except SandboxError as exc:
        raise ToolProblem(str(exc)) from exc


def _embed_chunks(chunks: list[Chunk]) -> list[list[float]]:
    """Return one vector per chunk, using saved ones for code that didn't change."""
    model = get_settings().embed_model
    texts = {chunk.content_hash: chunk.embed_text[:MAX_EMBED_CHARS] for chunk in chunks}
    with connect() as conn:
        # code_chunks has the vectors of ingested repos, often of the same code.
        rows = conn.execute(
            """
            SELECT content_hash, embedding::text FROM code_chunks
            WHERE content_hash = ANY(%(hashes)s)
            UNION ALL
            SELECT content_hash, embedding::text FROM branch_embeddings
            WHERE content_hash = ANY(%(hashes)s) AND model = %(model)s
            """,
            {"hashes": list(texts), "model": model},
        )
        vectors = {row[0]: json.loads(row[1]) for row in rows}
        new = [content_hash for content_hash in texts if content_hash not in vectors]
        for start in range(0, len(new), EMBED_BATCH_SIZE):
            batch = new[start : start + EMBED_BATCH_SIZE]
            for content_hash, vector in zip(batch, embed([texts[h] for h in batch])):
                vectors[content_hash] = vector
                conn.execute(
                    "INSERT INTO branch_embeddings (model, content_hash, embedding) "
                    "VALUES (%s, %s, %s::vector) ON CONFLICT DO NOTHING",
                    [model, content_hash, json.dumps(vector)],
                )
    return [vectors[chunk.content_hash] for chunk in chunks]


def _cut(text: str) -> str:
    if len(text) <= MAX_TOOL_CHARS:
        return text
    return f"{text[:MAX_TOOL_CHARS]}\n[cut: {len(text) - MAX_TOOL_CHARS:,} more characters]"
