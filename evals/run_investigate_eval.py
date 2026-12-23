"""Measure how well the bug investigator does on bugs that we planted ourselves.

    docker compose exec api python /evals/run_investigate_eval.py --bugs bug-2,bug-3

Each bug takes up to 25 Groq calls, so all 5 can use a day's free quota. Results are
saved after every bug. If the quota runs out, add --resume <results file> to do only
the bugs that are left.

The agent gets the repo, the branch and the bug report. It never gets the rest of
the dataset line.

Two scores are kept apart on purpose, because a fix can pass all tests in a place
that only hides the bug:
  fix passes tests   the share of bugs where all tests pass with the suggested fix
  right function     the share where the fix changes the function with the real bug
Also shown:
  right commit       the share where it named the commit that added the bug
  functions changed  the average per fix. Changing everything would always hit.
  calls used         the average number of model calls, out of 25
Failed runs, and reports without a fix, count as wrong.
"""

import argparse
import json
import sys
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


def run_bug(bug: PlantedBug) -> dict:
    """Run the agent on one bug, and compare its report with what we planted.

    Raises InvestigationFailed or BranchUnavailable if the run says nothing about
    the agent, because Groq's quota ran out or a service couldn't be reached.
    """
    result = {
        "branch": bug.branch,
        "expected_function": f"{bug.file}::{bug.function}",
        "expected_commit": bug.bug_commit[:7],
        "has_fix": False,
        "fix_passes_tests": False,
        "failed_with_fix": None,
        "fix_in_right_function": False,
        "functions_changed": [],
        "suspect_commit": None,
        "right_commit": False,
        "confidence": None,
        "root_cause": None,
        "model_calls": None,
        "error": None,
    }
    try:
        done = investigate(bug.repo, bug.branch, bug.report, bug.branch_commits)
    except InvestigationFailed as exc:
        if isinstance(exc.__cause__, (RateLimitError, APIConnectionError)):
            raise
        return result | {"investigation_id": exc.investigation_id, "error": str(exc)}
    report = done.report
    tested = report.fix_test
    if report.fix and tested is None:
        raise EvalError(f"The sandbox could not test the fix for {bug.branch}")
    return result | {
        # The full report and its steps are in the investigations tables.
        "investigation_id": done.investigation_id,
        "has_fix": bool(report.fix),
        # All tests, not only the one that the agent named.
        "fix_passes_tests": bool(tested and tested.all_passed),
        "failed_with_fix": tested.failed_after if tested else None,
        "fix_in_right_function": f"{bug.file}::{bug.function}" in report.fix_changes,
        "functions_changed": report.fix_changes,
        "suspect_commit": report.suspect_commit,
        "right_commit": bool(
            report.suspect_commit and bug.bug_commit.startswith(report.suspect_commit)
        ),
        "confidence": report.confidence,
        "root_cause": report.root_cause,
        "model_calls": done.model_calls,
    }


def score(results: list[dict]) -> dict:
    total = len(results)

    def share(key: str) -> float:
        return round(sum(r[key] for r in results) / total, 3)

    def average(numbers: list[int]) -> float | None:
        return round(sum(numbers) / len(numbers), 2) if numbers else None

    def branches(passes: bool, right_place: bool) -> list[str]:
        return [
            r["branch"]
            for r in results
            if r["has_fix"]
            and (r["fix_passes_tests"], r["fix_in_right_function"]) == (passes, right_place)
        ]

    return {
        "bugs": total,
        "fix_passes_tests": share("fix_passes_tests"),
        "fix_in_right_function": share("fix_in_right_function"),
        "right_commit": share("right_commit"),
        "average_functions_changed": average(
            [len(r["functions_changed"]) for r in results if r["has_fix"]]
        ),
        "average_calls": average(
            [r["model_calls"] for r in results if r["model_calls"] is not None]
        ),
        # Where the two scores disagree.
        "passes_but_wrong_function": branches(True, False),
        "right_function_but_fails": branches(False, True),
        "high_confidence_but_wrong_function": [
            r["branch"]
            for r in results
            if r["confidence"] == "high" and not r["fix_in_right_function"]
        ],
        "no_fix": [r["branch"] for r in results if not r["has_fix"] and not r["error"]],
        "failed": [r["branch"] for r in results if r["error"]],
    }


def print_report(run: dict) -> None:
    def yes(value: bool) -> str:
        return "yes" if value else "no"

    print(f"\n{run['dataset']}, lead: {run['model']}, helpers: {run['subagent_model']}\n")
    print(
        f"{'bug':<8}{'fix passes tests':<18}{'right function':<16}"
        f"{'right commit':<14}{'confidence':<12}{'calls':<7}functions changed"
    )
    for r in run["results"]:
        passes = yes(r["fix_passes_tests"]) if r["has_fix"] else "no fix"
        if r["failed_with_fix"]:
            passes += f" ({r['failed_with_fix']} fail)"
        print(
            f"{r['branch']:<8}{passes:<18}{yes(r['fix_in_right_function']):<16}"
            f"{yes(r['right_commit']):<14}{r['confidence'] or 'failed':<12}"
            f"{r['model_calls'] or '-':<7}{', '.join(r['functions_changed']) or 'none'}"
        )

    scores = run["scores"]
    print(f"\n{scores['bugs']} bugs")
    for name, key in (
        ("fix passes tests", "fix_passes_tests"),
        ("fix in right function", "fix_in_right_function"),
        ("right commit", "right_commit"),
    ):
        print(f"{name:<24}{scores[key]:.3f}")
    print(f"{'functions changed':<24}{scores['average_functions_changed'] or '-'}")
    print(f"{'calls used':<24}{scores['average_calls'] or '-'} of {MAX_CALLS}")
    print()
    for name, key in (
        ("Passes the tests, but in another function", "passes_but_wrong_function"),
        ("Right function, but tests fail", "right_function_but_fails"),
        ("High confidence, but not the right function", "high_confidence_but_wrong_function"),
        ("No fix", "no_fix"),
        ("Failed", "failed"),
    ):
        print(f"{name}: {', '.join(scores[key]) or 'none'}")


def run_eval(
    dataset: str, branches: list[str] | None = None, resume: str | None = None
) -> Path:
    """Run the agent on each bug, and return the path of the saved results."""
    bugs = pick(load_dataset(DATASETS_DIR / f"{dataset}.jsonl"), branches)
    settings = get_settings()
    used = {
        "dataset": dataset,
        "model": settings.chat_model,
        "subagent_model": settings.subagent_model,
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
        run = json.loads(path.read_text("utf-8"))
        if any(run.get(key) != value for key, value in used.items()):
            raise EvalError(f"{path.name} used another dataset or model")

    done = {result["branch"] for result in run["results"]}
    RESULTS_DIR.mkdir(exist_ok=True)
    for bug in bugs:
        if bug.branch in done:
            continue
        print(f"Running {bug.branch}...", flush=True)
        try:
            result = run_bug(bug)
        except (InvestigationFailed, BranchUnavailable, EvalError) as exc:
            saved = f"--resume {path.name}" if run["results"] else "the same command"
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
    options = parser.parse_args(args)
    try:
        run_eval(options.dataset, options.bugs, options.resume)
    except EvalError as exc:
        sys.exit(f"Error: {exc}")


if __name__ == "__main__":
    main()
