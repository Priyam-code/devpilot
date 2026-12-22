"""Measure how well the triage agent does on issues whose fix is known.

    docker compose exec api python /evals/run_triage_eval.py --issues 375,150,74

Each issue takes up to 8 Groq calls, so all 10 can use most of a day's free quota.
Results are saved after every issue. If the quota runs out, add
--resume <results file> to do only the issues that are left.

The agent sees today's code, where these issues are already fixed. So this tests
if it finds the right place, not if it can spot a live bug.

Scores:
  label accuracy    the share of issues with the right label
  found fixed file  the share where it listed at least one file the fix changed
  files listed      the average per issue. Listing every file would always find one.
  steps used        the average number of chat model calls, out of 8
Failed runs count as wrong. The baselines show what guessing would score.
"""

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

from openai import APIConnectionError, RateLimitError

from app.agents.runs import Step
from app.agents.triage import (
    MAX_STEPS,
    IssueUnavailable,
    TriageFailed,
    find_repo,
    triage,
)
from app.config import get_settings
from app.db import connect
from app.llm import safe_message
from app.retrieval.answer import RepoNotFound, RepoNotReady

DATASETS_DIR = Path(__file__).parent / "datasets"
RESULTS_DIR = Path(__file__).parent / "results"

LABELS = ("bug", "feature", "question", "docs")

# What you'd score by giving the same answer for every issue.
BASELINE_LABEL = "feature"
BASELINE_FILES = ["src/itsdangerous/serializer.py", "src/itsdangerous/timed.py"]

MAX_SHOWN_CHARS = 700


class EvalError(Exception):
    """The eval can't run, for example because the dataset has a mistake."""


@dataclass(frozen=True)
class KnownIssue:
    repo: str
    issue_number: int
    title: str
    label: str
    # Source files the fix changed, without tests, docs and changelogs.
    fixed_files: list[str]
    pull_request: int


def load_dataset(path: Path) -> list[KnownIssue]:
    if not path.exists():
        raise EvalError(f"There is no dataset at {path}")
    issues = []
    for number, line in enumerate(path.read_text("utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            issue = KnownIssue(**json.loads(line))
        except (TypeError, ValueError) as exc:
            raise EvalError(f"{path.name} line {number}: {exc}") from exc
        if issue.label not in LABELS:
            raise EvalError(f"{path.name} line {number}: unknown label {issue.label}")
        if not issue.fixed_files:
            raise EvalError(f"{path.name} line {number}: fixed_files is empty")
        issues.append(issue)
    return issues


def check_files_exist(issues: list[KnownIssue]) -> None:
    """Without this, a typo in the dataset would look like the agent's mistake."""
    problems = []
    for repo in {issue.repo for issue in issues}:
        try:
            repo_id = find_repo(repo)
        except (RepoNotFound, RepoNotReady) as exc:
            raise EvalError(str(exc)) from exc
        with connect() as conn:
            rows = conn.execute(
                "SELECT DISTINCT file_path FROM code_chunks WHERE repo_id = %s",
                [repo_id],
            ).fetchall()
        files = {file_path for (file_path,) in rows}
        problems += [
            f"no file {file} (for issue {issue.issue_number})"
            for issue in issues
            if issue.repo == repo
            for file in issue.fixed_files
            if file not in files
        ]
    if problems:
        raise EvalError("Not in the ingested repo:\n  " + "\n  ".join(problems))


def pick(issues: list[KnownIssue], numbers: list[int] | None) -> list[KnownIssue]:
    """Return the chosen issues in the order asked for, or all of them."""
    if numbers is None:
        return issues
    by_number = {issue.issue_number: issue for issue in issues}
    if unknown := [number for number in numbers if number not in by_number]:
        raise EvalError(f"Not in the dataset: {unknown}")
    return [by_number[number] for number in dict.fromkeys(numbers)]


def run_issue(issue: KnownIssue) -> tuple[dict, list[Step]]:
    """Run the agent on one issue, and compare its answer with the known one.

    Raises TriageFailed or IssueUnavailable if the run says nothing about the
    agent, because Groq's quota ran out or a service couldn't be reached.
    """
    answer = {"label": None, "relevant_files": [], "confidence": None, "summary": None}
    error = None
    try:
        done = triage(issue.repo, issue.issue_number)
        run_id, steps = done.run_id, done.steps
        answer = done.result.model_dump()
    except TriageFailed as exc:
        if isinstance(exc.__cause__, (RateLimitError, APIConnectionError)):
            raise
        run_id, steps, error = exc.run_id, exc.steps, str(exc)
    result = {
        "issue_number": issue.issue_number,
        "title": issue.title,
        "expected_label": issue.label,
        "label": answer["label"],
        "fixed_files": issue.fixed_files,
        "relevant_files": answer["relevant_files"],
        "found": [f for f in answer["relevant_files"] if f in issue.fixed_files],
        "confidence": answer["confidence"],
        "summary": answer["summary"],
        "steps_used": max(step.step for step in steps),
        "error": error,
        # Its steps are in the triage_steps table.
        "run_id": run_id,
    }
    return result, steps


def score(results: list[dict]) -> dict:
    total = len(results)

    def share(matches: list[bool]) -> float:
        return round(sum(matches) / total, 3)

    return {
        "issues": total,
        "label_accuracy": share([r["label"] == r["expected_label"] for r in results]),
        "found_fixed_file": share([bool(r["found"]) for r in results]),
        "average_files_listed": round(
            sum(len(r["relevant_files"]) for r in results) / total, 2
        ),
        "average_steps": round(sum(r["steps_used"] for r in results) / total, 2),
        "hit_step_limit": [
            r["issue_number"] for r in results if r["steps_used"] == MAX_STEPS
        ],
        "failed": [r["issue_number"] for r in results if r["error"]],
        "baselines": {
            "label": BASELINE_LABEL,
            "label_accuracy": share(
                [r["expected_label"] == BASELINE_LABEL for r in results]
            ),
            "files": BASELINE_FILES,
            "found_fixed_file": share(
                [bool(set(BASELINE_FILES) & set(r["fixed_files"])) for r in results]
            ),
        },
    }


def print_steps(issue: KnownIssue, result: dict, steps: list[Step]) -> None:
    print(f"\n{'=' * 78}\nIssue {issue.issue_number}: {issue.title}")
    for step in steps:
        text = step.content
        if len(text) > MAX_SHOWN_CHARS:
            left = len(text) - MAX_SHOWN_CHARS
            text = f"{text[:MAX_SHOWN_CHARS]}\n[... {left:,} more characters]"
        print(f"\n[step {step.step}] {step.kind} {step.tool or ''}\n{text}")
    if result["error"]:
        print(f"\n{result['error']}")


def print_report(run: dict) -> None:
    print(f"\n{run['dataset']}, model: {run['model']}\n")
    print(f"{'issue':<7}{'label':<10}{'expected':<10}{'found file':<12}{'steps':<7}files")
    for r in run["results"]:
        files = ", ".join(r["relevant_files"]) or "none"
        found = "yes" if r["found"] else "no"
        print(
            f"{r['issue_number']:<7}{r['label'] or 'failed':<10}"
            f"{r['expected_label']:<10}{found:<12}{r['steps_used']:<7}{files}"
        )

    scores, guess = run["scores"], run["scores"]["baselines"]
    print(f"\n{scores['issues']:>2} issues{'':<11}{'agent':>7}{'guessing':>10}")
    for name, key in (
        ("label accuracy", "label_accuracy"),
        ("found fixed file", "found_fixed_file"),
    ):
        print(f"{name:<20}{scores[key]:>7.3f}{guess[key]:>10.3f}")
    files = len(guess["files"])
    print(f"{'files listed':<20}{scores['average_files_listed']:>7.2f}{files:>10.2f}")
    print(f"{'steps used':<20}{scores['average_steps']:>7.2f}")
    print(f"\nHit the {MAX_STEPS}-step limit: {scores['hit_step_limit'] or 'none'}")
    print(f"Failed: {scores['failed'] or 'none'}")
    print(f"Guessing means always {guess['label']}, and {' and '.join(guess['files'])}")


def run_eval(
    dataset: str,
    numbers: list[int] | None = None,
    resume: str | None = None,
    show_steps: bool = False,
) -> Path:
    """Run the agent on each issue, and return the path of the saved results."""
    issues = pick(load_dataset(DATASETS_DIR / f"{dataset}.jsonl"), numbers)
    check_files_exist(issues)

    model = get_settings().chat_model
    now = datetime.now(timezone.utc)
    path = RESULTS_DIR / f"{now:%Y-%m-%d_%H%M%S}_triage.json"
    run = {
        "created_at": now.isoformat(timespec="seconds"),
        "model": model,
        "dataset": dataset,
        "scores": {},
        "results": [],
    }
    if resume:
        path = RESULTS_DIR / Path(resume).name
        if not path.exists():
            raise EvalError(f"There are no results at {path}")
        run = json.loads(path.read_text("utf-8"))
        if (run["dataset"], run["model"]) != (dataset, model):
            raise EvalError(f"{path.name} used another dataset or model")

    done = {result["issue_number"] for result in run["results"]}
    RESULTS_DIR.mkdir(exist_ok=True)
    for issue in issues:
        if issue.issue_number in done:
            continue
        print(f"Running issue {issue.issue_number}...", flush=True)
        try:
            result, steps = run_issue(issue)
        except (TriageFailed, IssueUnavailable) as exc:
            saved = f"--resume {path.name}" if run["results"] else "the same command"
            raise EvalError(
                f"Stopped at issue {issue.issue_number}: {safe_message(exc)}\n"
                f"Continue later with {saved}"
            ) from exc
        run["results"].append(result)
        run["scores"] = score(run["results"])
        path.write_text(json.dumps(run, indent=2) + "\n", "utf-8")
        if show_steps:
            print_steps(issue, result, steps)

    print_report(run)
    print(f"Saved {path}")
    return path


def issue_numbers(text: str) -> list[int]:
    return [int(number) for number in text.split(",")]


def main(args: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Measure the triage agent.")
    parser.add_argument(
        "--dataset",
        default="itsdangerous_triage",
        help="a file in evals/datasets",
    )
    parser.add_argument(
        "--issues", type=issue_numbers, help="only these, for example 375,150,74"
    )
    parser.add_argument("--resume", help="a results file to add the missing issues to")
    parser.add_argument("--show-steps", action="store_true")
    options = parser.parse_args(args)
    try:
        run_eval(options.dataset, options.issues, options.resume, options.show_steps)
    except EvalError as exc:
        sys.exit(f"Error: {exc}")


if __name__ == "__main__":
    main()
