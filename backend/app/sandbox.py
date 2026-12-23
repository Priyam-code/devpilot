"""Run a repo's tests in the sandbox: a new container with no network and no keys.

A copy of the code is sent to the sandbox service, which starts the container (see
sandbox/server.py). This app has no access to Docker itself.

A pass is not proof. The code under test could fake its own results, so a person
must still review every change.
"""

import io
import os
import re
import tarfile
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import httpx2
from pydantic import BaseModel, ValidationError

from app.config import get_settings

TIMEOUT_SECONDS = 60
# Starting the container, and waiting for other runs to finish.
EXTRA_SECONDS = 180

MAX_CODE_BYTES = 45_000_000
MAX_OUTPUT_CHARS = 4_000

# Never copied. Names that start with ".env" are left out too.
SKIPPED = {".git", ".venv", "venv", "node_modules", "__pycache__", ".pytest_cache"}

# entry.py in the test image puts this before its report.
MARKER = "DEVPILOT-REPORT "

NO_TESTS = 5  # pytest's exit code when it finds none.
KILLED = -9


class SandboxError(Exception):
    """The tests could not be started. This says nothing about the code."""


@dataclass(frozen=True)
class SandboxResult:
    # "error" means that pytest could not finish, for example on a bad import.
    status: Literal["passed", "failed", "error", "timed_out"]
    passed: int
    failed: int
    errors: int
    skipped: int
    # What went wrong, shortened. Empty if everything passed.
    output: str
    # The names that pytest accepts, such as tests/test_a.py::test_b.
    failed_tests: tuple[str, ...] = ()


class Failure(BaseModel):
    test: str
    text: str


class Report(BaseModel):
    exit_code: int | None = None
    timed_out: bool = False
    passed: int = 0
    failed: int = 0
    errors: int = 0
    skipped: int = 0
    # The first 20, with what went wrong
    failures: list[Failure] = []
    # The names of all of them, unless there are very many
    failed_tests: list[str] = []


def run_tests(repo_path: str | Path, test_path: str | None = None) -> SandboxResult:
    """Run pytest on a copy of a repo, in a new container that is deleted after.

    test_path is a file, folder or test inside the repo, such as
    tests/test_a.py::test_b. Without it, all tests run.

    repo_path must come from our own code, never from a model.
    """
    repo = Path(repo_path).resolve()
    if not repo.is_dir():
        raise SandboxError(f"There is no folder at {repo_path}")
    params = {"seconds": TIMEOUT_SECONDS}
    if test_path:
        _check_test_path(repo, test_path)
        params["test_path"] = test_path
    try:
        response = httpx2.post(
            f"{get_settings().sandbox_url}/run",
            params=params,
            content=pack(repo),
            timeout=TIMEOUT_SECONDS + EXTRA_SECONDS,
        )
    except httpx2.ConnectError as exc:
        raise SandboxError(
            "The sandbox is not running. Start it with: docker compose up -d"
        ) from exc
    except httpx2.HTTPError as exc:
        raise SandboxError(f"No answer from the sandbox ({type(exc).__name__})") from exc
    if not response.is_success:
        raise SandboxError(f"The sandbox could not run the tests: {response.text[:300]}")
    return read_output(response.json()["output"], repo)


def pack(repo: Path) -> bytes:
    """Copy the code into a tar archive, without git history, secrets or links."""
    archive = io.BytesIO()
    total = 0
    with tarfile.open(fileobj=archive, mode="w") as tar:
        # Links are skipped, because they could point to files outside the repo.
        for folder, names, files in os.walk(repo, followlinks=False):
            names[:] = sorted(name for name in names if not _is_skipped(name))
            for name in sorted(files):
                path = Path(folder, name)
                if _is_skipped(name) or path.is_symlink() or not path.is_file():
                    continue
                content = path.read_bytes()
                total += len(content)
                if total > MAX_CODE_BYTES:
                    raise SandboxError("The repo is too big for the sandbox")
                info = tarfile.TarInfo(path.relative_to(repo).as_posix())
                info.size = len(content)
                tar.addfile(info, io.BytesIO(content))
    return archive.getvalue()


def read_output(output: str, repo: Path | None = None) -> SandboxResult:
    """Turn what the container printed into a short result."""
    printed, found, line = output.rpartition(f"\n{MARKER}")
    try:
        report = Report.model_validate_json(line.split("\n")[0]) if found else None
    except ValidationError:
        report = None
    if report is None:
        text = "The tests stopped without a report. The last output:\n"
        return SandboxResult("error", 0, 0, 0, 0, text + _end(output))

    if repo:
        for failure in report.failures:
            failure.test = _pytest_name(repo, failure.test)
        report.failed_tests = [_pytest_name(repo, name) for name in report.failed_tests]
    status = "error"
    if report.timed_out:
        status = "timed_out"
        text = f"Stopped after {TIMEOUT_SECONDS} seconds. The last output:\n"
        text += _end(printed)
    elif report.exit_code == 0:
        status, text = "passed", ""
    elif report.exit_code == KILLED:
        text = "The tests were killed, most likely for using too much memory (512 MB)"
    elif report.exit_code == NO_TESTS:
        text = "No tests were found"
    elif report.failures:
        # Exit code 1 means the tests ran. Others mean that pytest gave up.
        status = "failed" if report.exit_code == 1 else "error"
        text = _failures(report)
    else:
        text = f"pytest could not run. The last output:\n{_end(printed)}"
    return SandboxResult(
        status,
        report.passed,
        report.failed,
        report.errors,
        report.skipped,
        text,
        tuple(report.failed_tests),
    )


def _pytest_name(repo: Path, name: str) -> str:
    """Turn tests.test_a.TestB::test_c into tests/test_a.py::TestB::test_c."""
    dotted, *test = name.split("::", 1)
    parts = dotted.split(".")
    for end in range(len(parts), 0, -1):
        file = "/".join(parts[:end]) + ".py"
        if (repo / file).is_file():
            return "::".join([file, *parts[end:], *test])
    return name


def _failures(report: Report) -> str:
    """Write up the failures, sharing the space between them."""
    text = ""
    missing = {
        name
        for failure in report.failures
        for name in re.findall(r"No module named '([\w.]+)'", failure.text)
    }
    if missing:
        text = (
            f"Could not import: {', '.join(sorted(missing))[:200]}. A package must be "
            "added to sandbox/test-image/Dockerfile\n\n"
        )
    total = report.failed + report.errors
    space = MAX_OUTPUT_CHARS - len(text) - 50
    share = max(space // len(report.failures), 700)
    shown = 0
    for failure in report.failures:
        part = _shorten(f"{failure.test}\n{failure.text.strip()}", share - 2) + "\n\n"
        if len(part) > space:
            break
        text += part
        space -= len(part)
        shown += 1
    if total > shown:
        text += f"... and {total - shown} more"
    return text.strip()


def _shorten(text: str, limit: int) -> str:
    """Cut out the middle: the start names the test, the end says what went wrong."""
    if len(text) <= limit:
        return text
    cut = "\n[...]\n"
    start = limit // 4
    return text[:start] + cut + text[-(limit - start - len(cut)) :]


def _end(text: str) -> str:
    return text.strip()[-1_500:]


def _is_skipped(name: str) -> bool:
    return name in SKIPPED or name.startswith(".env")


def _check_test_path(repo: Path, test_path: str) -> None:
    """Allow only something inside the repo, and never an option for pytest."""
    file = test_path.split("::")[0]
    if not file or file.startswith("-") or "\0" in test_path:
        raise SandboxError(f"Not a test path: {test_path!r}")
    path = (repo / file).resolve()
    if not path.is_relative_to(repo) or not path.exists():
        raise SandboxError(f"There is no {file} in the repo")
