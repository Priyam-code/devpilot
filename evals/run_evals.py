"""Measure how well retrieval finds the right code. Makes no chat calls.

    docker compose exec api python /evals/run_evals.py --method vector --split tune

Use the tune questions while changing retrieval. Keep the test questions for the
final comparison: tuning against them would make their scores too good.

--min-hit-at-8 and --min-mrr make the run fail if the symbol scores are lower.
The weekly run on GitHub uses them, see .github/workflows/eval.yml.

Scores, over the questions that have an answer in the repo:
  hit@k  the share of questions with the right code in the top k chunks
  MRR    the average of 1/rank for the right code, or 0 if it isn't in the top 10
"""

import argparse
import json
import re
import sys
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import psycopg
from openai import OpenAIError

from app.db import connect
from app.llm import LLMError, safe_message
from app.retrieval.search import (
    SearchResult,
    embed_questions,
    hybrid_search,
    keyword_search,
    vector_search,
)

DATASETS_DIR = Path(__file__).parent / "datasets"
RESULTS_DIR = Path(__file__).parent / "results"

HIT_LEVELS = (1, 5, 8, 10)
TOP_K = max(HIT_LEVELS)
KINDS = ("name", "behaviour", "unanswerable")
SPLITS = ("tune", "test")

# An @overload stub has the same name as the real function but none of its code,
# so finding one doesn't count as finding the symbol.
OVERLOAD_STUB = re.compile(r"\s*@(\w+\.)?overload\b")


class EvalError(Exception):
    """The eval can't run, for example because the dataset has a mistake."""


@dataclass(frozen=True)
class Question:
    split: str
    kind: str
    question: str
    expected_file: str | None
    # Any one of these counts as the right answer.
    expected_symbols: list[str]


# Each method returns the top k chunks for a question, best match first.
# Add new ones here to compare them with --method.
METHODS: dict[str, Callable[[int, str, int], list[SearchResult]]] = {
    "vector": vector_search,
    "keyword": keyword_search,
    "hybrid": hybrid_search,
}


def load_dataset(path: Path) -> list[Question]:
    if not path.exists():
        raise EvalError(f"There is no dataset at {path}")
    questions = []
    for number, line in enumerate(path.read_text("utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            question = Question(**json.loads(line))
        except (TypeError, ValueError) as exc:
            raise EvalError(f"{path.name} line {number}: {exc}") from exc
        if question.kind not in KINDS:
            raise EvalError(f"{path.name} line {number}: unknown kind {question.kind}")
        if question.split not in SPLITS:
            raise EvalError(
                f"{path.name} line {number}: unknown split {question.split}"
            )
        if (question.expected_file is None) != (question.kind == "unanswerable"):
            raise EvalError(
                f"{path.name} line {number}: every question needs an expected_file, "
                "except unanswerable ones"
            )
        questions.append(question)
    return questions


def find_repo(conn: psycopg.Connection, name: str) -> int:
    rows = conn.execute(
        "SELECT id FROM repos WHERE name = %s AND status = 'ready'", [name]
    ).fetchall()
    if len(rows) != 1:
        raise EvalError(f"Expected 1 ready repo named {name}, found {len(rows)}")
    return rows[0][0]


def check_dataset(
    conn: psycopg.Connection, repo_id: int, questions: list[Question]
) -> int:
    """Check the expected code exists, and return the repo's number of chunks.

    Without this, a typo in the dataset would look like a retrieval miss.
    """
    rows = conn.execute(
        "SELECT file_path, symbol_name FROM code_chunks WHERE repo_id = %s", [repo_id]
    ).fetchall()
    files = {file_path for file_path, _ in rows}
    problems = []
    for q in questions:
        if q.expected_file and q.expected_file not in files:
            problems.append(f"no file {q.expected_file} (for: {q.question})")
            continue
        for symbol in q.expected_symbols:
            if (q.expected_file, symbol) not in rows:
                problems.append(f"no {symbol} in {q.expected_file} (for: {q.question})")
    if problems:
        raise EvalError("Not in the ingested repo:\n  " + "\n  ".join(problems))
    return len(rows)


def judge(question: Question, chunks: list[SearchResult]) -> dict:
    """Record where the expected file and the first right symbol came."""
    in_file = [chunk.file_path == question.expected_file for chunk in chunks]
    is_symbol = [
        right_file
        and chunk.symbol_name in question.expected_symbols
        and not OVERLOAD_STUB.match(chunk.code)
        for right_file, chunk in zip(in_file, chunks)
    ]
    return {
        "kind": question.kind,
        "question": question.question,
        "expected_file": question.expected_file,
        "expected_symbol": " or ".join(question.expected_symbols) or None,
        "file_rank": first_rank(in_file),
        "symbol_rank": first_rank(is_symbol),
        "found": [f"{chunk.label} {chunk.symbol_name}" for chunk in chunks],
    }


def first_rank(matches: list[bool]) -> int | None:
    """The position of the first match, counting from 1, or None."""
    return matches.index(True) + 1 if True in matches else None


def score(ranks: list[int | None]) -> dict:
    found = [rank for rank in ranks if rank is not None]
    total = len(ranks)
    scores = {"questions": total}
    for level in HIT_LEVELS:
        hits = sum(rank <= level for rank in found)
        scores[f"hit@{level}"] = round(hits / total, 3) if total else None
    scores["mrr"] = round(sum(1 / rank for rank in found) / total, 3) if total else None
    return scores


def score_all(results: list[dict]) -> dict:
    """Score files and symbols, for all answerable questions and for each kind."""
    scores = {}
    for target in ("file", "symbol"):
        scored = [result for result in results if result[f"expected_{target}"]]
        groups = {"all": scored}
        for kind in KINDS[:2]:
            groups[kind] = [result for result in scored if result["kind"] == kind]
        scores[target] = {
            group: score([result[f"{target}_rank"] for result in members])
            for group, members in groups.items()
        }
    return scores


def print_report(run: dict) -> None:
    print(
        f"\n{run['dataset']}, {run['split']} questions, method: {run['method']}, "
        f"{run['chunks']} chunks\n"
    )
    columns = [f"hit@{level}" for level in HIT_LEVELS] + ["mrr"]
    print(f"{'':<18}{'questions':>10}" + "".join(f"{c:>8}" for c in columns))
    for target, groups in run["scores"].items():
        for group, scores in groups.items():
            numbers = "".join(
                f"{'-':>8}" if scores[c] is None else f"{scores[c]:>8.3f}"
                for c in columns
            )
            print(f"{target + ', ' + group:<18}{scores['questions']:>10}{numbers}")

    for target in ("file", "symbol"):
        print(f"\nQuestions where the expected {target} wasn't 1st:")
        misses = [
            result
            for result in run["results"]
            if result[f"expected_{target}"] and result[f"{target}_rank"] != 1
        ]
        for result in misses:
            rank = result[f"{target}_rank"]
            place = f"rank {rank}" if rank else f"not in top {TOP_K}"
            print(f"  {place:<14}{result['question']}")
            print(f"  {'':<14}expected {result[f'expected_{target}']}")
            print(f"  {'':<14}1st was  {next(iter(result['found']), 'nothing')}")
        if not misses:
            print("  none")

    skipped = sum(result["kind"] == "unanswerable" for result in run["results"])
    print(f"\nNot scored: {skipped} questions the repo can't answer")


def check_limits(run: dict, limits: dict[str, float | None]) -> None:
    """Raise EvalError if a symbol score is below its limit. None means no limit."""
    scores = run["scores"]["symbol"]["all"]
    problems = []
    for name, limit in limits.items():
        if limit is None:
            continue
        if scores[name] is None:
            problems.append(f"there are no questions to measure symbol {name}")
        elif scores[name] < limit:
            problems.append(
                f"symbol {name} is {scores[name]}, but must be at least {limit}"
            )
    if problems:
        raise EvalError("The scores are too low:\n  " + "\n  ".join(problems))


def run_eval(
    method: str, dataset: str, split: str, save_to: Path | None = None
) -> Path:
    """Run one eval, print the report and return the path of the saved results."""
    questions = load_dataset(DATASETS_DIR / f"{dataset}.jsonl")
    with connect() as conn:
        repo_id = find_repo(conn, dataset)
        chunk_count = check_dataset(conn, repo_id, questions)
    questions = [question for question in questions if question.split == split]

    texts = [question.question for question in questions]
    if method != "keyword":
        embed_questions(texts)  # One batch, which the searches then reuse.
    found = [METHODS[method](repo_id, text, TOP_K) for text in texts]
    results = [
        judge(question, chunks)
        for question, chunks in zip(questions, found, strict=True)
    ]
    now = datetime.now(timezone.utc)
    run = {
        "created_at": now.isoformat(timespec="seconds"),
        "method": method,
        "dataset": dataset,
        "split": split,
        "chunks": chunk_count,
        "scores": score_all(results),
        "results": results,
    }
    print_report(run)

    folder = save_to or RESULTS_DIR
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{now:%Y-%m-%d_%H%M%S}_{method}_{split}.json"
    path.write_text(json.dumps(run, indent=2) + "\n", "utf-8")
    print(f"Saved {path}")
    return path


def main(args: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Measure retrieval quality.")
    parser.add_argument("--method", choices=METHODS, default="vector")
    parser.add_argument(
        "--dataset",
        default="itsdangerous",
        help="a file in evals/datasets, named after the ingested repo it tests",
    )
    parser.add_argument("--split", choices=SPLITS, default="tune")
    parser.add_argument("--min-hit-at-8", type=float, help="fail below this score")
    parser.add_argument("--min-mrr", type=float, help="fail below this score")
    parser.add_argument(
        "--save-to", type=Path, help="a folder for the results file, not evals/results"
    )
    options = parser.parse_args(args)
    try:
        path = run_eval(
            options.method, options.dataset, options.split, options.save_to
        )
        # After saving, so the results of a bad run can still be read.
        check_limits(
            json.loads(path.read_text("utf-8")),
            {"hit@8": options.min_hit_at_8, "mrr": options.min_mrr},
        )
    except EvalError as exc:
        sys.exit(f"Error: {exc}")
    except (OpenAIError, LLMError) as exc:
        sys.exit(f"Error: embedding failed: {safe_message(exc)}")


if __name__ == "__main__":
    main()
