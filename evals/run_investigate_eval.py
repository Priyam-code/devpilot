"""Measure how well the bug investigator does on bugs that we planted ourselves.

    docker compose exec api python /evals/run_investigate_eval.py --bugs bug-2,bug-3

Each bug takes up to 25 Groq calls, so all 5 can use a day's free quota. Results are
saved after every bug. If the quota runs out, add --resume <results file> to do only
the bugs that are left.

Add --no-commits to hide the history: the lead isn't shown the newest commits, and
there is no history_checker. This measures how much the agent finds by itself.

The agent gets the repo, the branch and the bug report. It never gets the rest of
the dataset line.

Scores, each counted on its own:
  cause: right file       the root cause is in the file with the real bug
  cause: right function   ... and in the right function. The report names one place.
  fix passes tests        all tests pass with the suggested fix
  fix: right function     the fix changes the function with the real bug. A fix can
                          pass all tests in a place that only hides the bug.
  failing test            it named the test from the dataset, with any parameters
  a test that fails       it named any test that fails. The code had no failing tests
                          before the bug, so each of them shows the bug.
  right commit            it named the commit that added the bug
Failed runs count as wrong, and so does anything missing from a report.

"High" confidence is right if the fix passes all tests. Our code already demands
almost that before it says "high", so this mostly checks our code. Whether "high"
also means the right function says more about the agent.

The time includes waiting for Groq's limit per minute.
"""

import argparse
import json
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from openai import APIConnectionError, RateLimitError

from app.agents.investigate import MAX_CALLS, InvestigationFailed, investigate
from app.agents.workspace import BranchUnavailable
from app.config import get_settings
from app.llm import safe_message

DATASETS_DIR = Path(__file__).parent / "datasets"
RESULTS_DIR = Path(__file__).parent / "results"


class EvalError(Exception):
    """The eval can't run, for example because the dataset has a mistake."""


@dataclass(frozen=True)
class PlantedBug:
    repo: str
    branch: str
    report: str
    # Where the bug really is, such as src/a.py and Reader.load
    file: str
    function: str
    failing_test: str
    bug_commit: str
    # The clean commit is just below these, so the agent may not see more.
    branch_commits: int


def load_dataset(path: Path) -> list[PlantedBug]:
    if not path.exists():
        raise EvalError(f"There is no dataset at {path}")
    bugs = []
    for number, line in enumerate(path.read_text("utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            bugs.append(PlantedBug(**json.loads(line)))
        except (TypeError, ValueError) as exc:
            raise EvalError(f"{path.name} line {number}: {exc}") from exc
    return bugs


def pick(bugs: list[PlantedBug], branches: list[str] | None) -> list[PlantedBug]:
    """Return the chosen bugs in the order asked for, or all of them."""
    if branches is None:
        return bugs
    by_branch = {bug.branch: bug for bug in bugs}
    if unknown := [branch for branch in branches if branch not in by_branch]:
        raise EvalError(f"Not in the dataset: {unknown}")
    return [by_branch[branch] for branch in dict.fromkeys(branches)]


def run_bug(bug: PlantedBug, show_commits: bool = True) -> dict:
    """Run the agent on one bug, and compare its report with what we planted.

    Raises InvestigationFailed or BranchUnavailable if the run says nothing about
    the agent, because Groq's quota ran out or a service couldn't be reached.
    """
    result = {
        "branch": bug.branch,
        "expected_function": f"{bug.file}::{bug.function}",
        "expected_commit": bug.bug_commit[:7],
        "expected_test": bug.failing_test,
        "cause": None,
        "cause_in_right_file": False,
        "cause_in_right_function": False,
        "has_fix": False,
        "fix_passes_tests": False,
        "failed_with_fix": None,
        "fix_in_right_function": False,
        "functions_changed": [],
        "failing_test": None,
        "found_failing_test": False,
        "found_any_failing_test": False,
        "suspect_commit": None,
        # It can't be found if the commits are hidden.
        "right_commit": False if show_commits else None,
        "confidence": None,
        # Only set if the confidence is high.
        "high_was_right": None,
        "root_cause": None,
        "model_calls": None,
        "seconds": None,
        "error": None,
    }
    started = time.monotonic()
    try:
        done = investigate(
            bug.repo, bug.branch, bug.report, bug.branch_commits, show_commits
        )
    except InvestigationFailed as exc:
        if isinstance(exc.__cause__, (RateLimitError, APIConnectionError)):
            raise
        return result | {
            "investigation_id": exc.investigation_id,
            "seconds": round(time.monotonic() - started, 1),
            "error": str(exc),
        }
    seconds = round(time.monotonic() - started, 1)
    report = done.report
    tested = report.fix_test
    if report.fix and tested is None:
        raise EvalError(f"The sandbox could not test the fix for {bug.branch}")
    place = f"{bug.file}::{bug.function}"
    passes = bool(tested and tested.all_passed)
    commit = report.suspect_commit
    return result | {
        # The full report and its steps are in the investigations tables.
        "investigation_id": done.investigation_id,
        "cause": report.cause,
        "cause_in_right_file": (report.cause or "").split("::")[0] == bug.file,
        "cause_in_right_function": report.cause == place,
        "has_fix": bool(report.fix),
        # All tests, not only the one that the agent named.
        "fix_passes_tests": passes,
        "failed_with_fix": tested.failed_after if tested else None,
        "fix_in_right_function": place in report.fix_changes,
        "functions_changed": report.fix_changes,
        "failing_test": report.failing_test,
        "found_failing_test": _same_test(report.failing_test, bug.failing_test),
        # The report only has a test if it really failed in the sandbox.
        "found_any_failing_test": bool(report.failing_test),
        "suspect_commit": commit,
        "right_commit": (
            bool(commit and bug.bug_commit.startswith(commit)) if show_commits else None
        ),
        "confidence": report.confidence,
        "high_was_right": passes if report.confidence == "high" else None,
        "root_cause": report.root_cause,
        "model_calls": done.model_calls,
        "seconds": seconds,
    }


def _same_test(found: str | None, expected: str) -> bool:
    # test_a[1] and test_a[2] are runs of the same test.
    return bool(found) and found.split("[")[0] == expected.split("[")[0]


# The yes/no scores: key, name in the summary, name in the table.
SCORES = (
    ("cause_in_right_file", "cause: right file", "cause file"),
    ("cause_in_right_function", "cause: right function", "cause func"),
    ("fix_passes_tests", "fix passes tests", "fix passes"),
    ("fix_in_right_function", "fix: right function", "fix func"),
    ("found_failing_test", "failing test", "test"),
    ("found_any_failing_test", "a test that fails", "any test"),
    ("right_commit", "right commit", "commit"),
)


YES_NO = {True: "yes", False: "no", None: "-"}


def score(results: list[dict]) -> dict:
    def share(key: str) -> float | None:
        if all(r[key] is None for r in results):
            return None
        return round(sum(bool(r[key]) for r in results) / len(results), 3)

    def average(numbers: list[float]) -> float | None:
        numbers = [number for number in numbers if number is not None]
        return round(sum(numbers) / len(numbers), 2) if numbers else None

    def branches(keep) -> list[str]:
        return [r["branch"] for r in results if keep(r)]

    high = [r for r in results if r["confidence"] == "high"]
    return {
        "bugs": len(results),
        **{
            key: share(key) for key, _, _ in SCORES
        },
        "confidence": {
            level: sum(r["confidence"] == level for r in results)
            for level in ("high", "medium", "low")
        },
        # Out of the bugs with high confidence
        "high_and_fix_passes_tests": sum(r["fix_passes_tests"] for r in high),
        "high_and_right_function": sum(r["fix_in_right_function"] for r in high),
        # Changing every function would always hit the right one.
        "average_functions_changed": average(
            [len(r["functions_changed"]) for r in results if r["has_fix"]]
        ),
        "average_calls": average([r["model_calls"] for r in results]),
        "average_seconds": average([r["seconds"] for r in results]),
        # Where the scores disagree
        "passes_but_wrong_function": branches(
            lambda r: r["fix_passes_tests"] and not r["fix_in_right_function"]
        ),
        "right_function_but_fails": branches(
            lambda r: r["fix_in_right_function"] and not r["fix_passes_tests"]
        ),
        "high_but_fix_fails": branches(lambda r: r["high_was_right"] is False),
        "high_but_wrong_function": branches(
            lambda r: r["confidence"] == "high" and not r["fix_in_right_function"]
        ),
        "not_high_but_fix_passes": branches(
            lambda r: r["fix_passes_tests"] and r["confidence"] != "high"
        ),
        "no_fix": branches(lambda r: not r["has_fix"] and not r["error"]),
        "failed": branches(lambda r: r["error"]),
    }


def print_report(run: dict) -> None:
    results, scores = run["results"], run["scores"]
    print(f"\n{run['dataset']}, lead: {run['model']}, helpers: {run['subagent_model']}")
    print(f"Commits: {'shown' if run.get('show_commits', True) else 'hidden'}\n")

    rows = [["bug", *(short for _, _, short in SCORES), "confidence", "calls", "time"]]
    for r in results:
        confidence = r["confidence"] or "failed"
        if r["high_was_right"] is not None:
            confidence += " (right)" if r["high_was_right"] else " (WRONG)"
        rows.append(
            [
                r["branch"],
                *(YES_NO[r[key]] for key, _, _ in SCORES),
                confidence,
                str(r["model_calls"] or "-"),
                _minutes(r["seconds"]),
            ]
        )
    count = len(results)
    rows.append(
        [
            "all",
            *(
                "-" if scores[key] is None else f"{sum(r[key] for r in results)}/{count}"
                for key, _, _ in SCORES
            ),
            f"{scores['confidence']['high']} high",
            f"{scores['average_calls'] or '-'}",
            _minutes(scores["average_seconds"]),
        ]
    )
    widths = [max(map(len, column)) + 2 for column in zip(*rows)]
    for number, row in enumerate(rows):
        if number in (1, len(rows) - 1):
            print("-" * sum(widths))
        print("".join(cell.ljust(width) for cell, width in zip(row, widths)).rstrip())
    print("Calls and time in the last row are averages.")

    print(f"\n{'score':<26}share of {count} bugs")
    for key, name, _ in SCORES:
        print(f"{name:<26}{'-' if scores[key] is None else f'{scores[key]:.3f}'}")
    high = scores["confidence"]["high"]
    print(
        f"\nHigh confidence: {high} of {count}. The fix passes the tests in "
        f"{scores['high_and_fix_passes_tests']} of {high}, and is in the right "
        f"function in {scores['high_and_right_function']} of {high}"
    )
    print(f"Functions changed per fix: {scores['average_functions_changed'] or '-'}")
    print(f"Calls allowed per bug: {MAX_CALLS}\n")
    for name, key in (
        ("Fix passes, but in another function", "passes_but_wrong_function"),
        ("Fix in the right function, but tests fail", "right_function_but_fails"),
        ("High confidence, but the fix fails", "high_but_fix_fails"),
        ("High confidence, but another function", "high_but_wrong_function"),
        ("Fix passes, but confidence is not high", "not_high_but_fix_passes"),
        ("No fix", "no_fix"),
        ("Failed", "failed"),
    ):
        print(f"{name}: {', '.join(scores[key]) or 'none'}")

    print("\nWhere it said the bug is, and what its fix changes:")
    for r in results:
        changes = ", ".join(r["functions_changed"]) or "nothing"
        print(f"  {r['branch']}: really in {r['expected_function']}")
        print(f"    said {r['cause'] or 'nothing'}, fix changes {changes}")


def _minutes(seconds: float | None) -> str:
    if seconds is None:
        return "-"
    return f"{int(seconds) // 60}m {int(seconds) % 60:02d}s"


def run_eval(
    dataset: str,
    branches: list[str] | None = None,
    resume: str | None = None,
    show_commits: bool = True,
) -> Path:
    """Run the agent on each bug, and return the path of the saved results."""
    bugs = pick(load_dataset(DATASETS_DIR / f"{dataset}.jsonl"), branches)
    settings = get_settings()
    used = {
        "dataset": dataset,
        "model": settings.chat_model,
        "subagent_model": settings.subagent_model,
        "show_commits": show_commits,
    }
    now = datetime.now(timezone.utc)
    path = RESULTS_DIR / f"{now:%Y-%m-%d_%H%M%S}_investigate.json"
    run = {
        "created_at": now.isoformat(timespec="seconds"),
        **used,
        "scores": {},
        "results": [],
    }
    if resume:
        path = RESULTS_DIR / Path(resume).name
        if not path.exists():
            raise EvalError(f"There are no results at {path}")
        # The first results were saved before this setting existed.
        run = {"show_commits": True} | json.loads(path.read_text("utf-8"))
        if any(run[key] != value for key, value in used.items()):
            raise EvalError(f"{path.name} used another dataset, model or --no-commits")

    done = {result["branch"] for result in run["results"]}
    RESULTS_DIR.mkdir(exist_ok=True)
    for bug in bugs:
        if bug.branch in done:
            continue
        print(f"Running {bug.branch}...", flush=True)
        try:
            result = run_bug(bug, show_commits)
        except (InvestigationFailed, BranchUnavailable, EvalError) as exc:
            saved = f"--resume {path.name}" if run["results"] else "the same command"
            if run["results"] and not show_commits:
                saved += " --no-commits"
            raise EvalError(
                f"Stopped at {bug.branch}: {safe_message(exc)}\nContinue later with {saved}"
            ) from exc
        run["results"].append(result)
        run["scores"] = score(run["results"])
        path.write_text(json.dumps(run, indent=2) + "\n", "utf-8")

    print_report(run)
    print(f"\nSaved {path}")
    return path


def main(args: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Measure the bug investigator.")
    parser.add_argument("--dataset", default="planted_bugs", help="a file in evals/datasets")
    parser.add_argument(
        "--bugs", type=lambda text: text.split(","), help="only these, for example bug-2,bug-3"
    )
    parser.add_argument("--resume", help="a results file to add the missing bugs to")
    parser.add_argument(
        "--no-commits", action="store_true", help="hide the git history from the agent"
    )
    options = parser.parse_args(args)
    try:
        run_eval(
            options.dataset, options.bugs, options.resume, not options.no_commits
        )
    except EvalError as exc:
        sys.exit(f"Error: {exc}")


if __name__ == "__main__":
    main()
