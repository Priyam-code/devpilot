"""Compare how well different models answer the same questions with /ask.

    docker compose exec api python /evals/run_answer_eval.py --dry-run

--dry-run checks the dataset and counts the calls, without making any. Leave it out
to run the eval. Each model makes one Groq call per question, and saved answers are
not used. By default it compares CHAT_MODEL with SUBAGENT_MODEL.

The scores are simple text checks, so no other model is needed:
  cited file  the share of answers that cite the expected file, in any form that
              /ask understands
  exact form  the same, but only if the label was copied exactly
  key facts   the share of key facts that were mentioned
  all right   the share of answers with the cited file and every key fact

A fact has several spellings, and any of them counts. A right answer in other words
can still be missed, so read the answers behind the misses that the report shows.
"""

import argparse
import json
import re
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from openai import OpenAIError
from run_evals import DATASETS_DIR, RESULTS_DIR, EvalError, find_repo

from app import usage
from app.config import get_settings
from app.db import connect
from app.llm import LLMError, safe_message
from app.retrieval.answer import Answer, ask, has_exact_label
from app.retrieval.search import embed_questions

# The name of these calls in GET /usage.
ENDPOINT = "answer_eval"

# Groq's limit per minute only fits about one question.
MAX_WAIT_SECONDS = 65


@dataclass(frozen=True)
class Question:
    question: str
    expected_file: str
    # Each fact is a list of spellings.
    facts: list[list[str]]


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
        if not question.facts or not all(question.facts):
            raise EvalError(f"{path.name} line {number}: every question needs key facts")
        for fact in question.facts:
            # Repeating the question would then be enough for a point.
            if mentions(question.question, fact):
                raise EvalError(
                    f"{path.name} line {number}: the question already says {fact}"
                )
        questions.append(question)
    return questions


def check_dataset(repo_id: int, questions: list[Question]) -> None:
    """Check that the files and facts exist in the repo, to catch typos."""
    with connect() as conn:
        rows = conn.execute(
            "SELECT file_path, code FROM code_chunks WHERE repo_id = %s", [repo_id]
        ).fetchall()
    files = {file for file, _ in rows}
    code = "\n".join(text for _, text in rows)
    problems = [f"no file {q.expected_file}" for q in questions if q.expected_file not in files]
    problems += [
        f"no {fact} in the code (for: {q.question})"
        for q in questions
        for fact in q.facts
        if not mentions(code, fact)
    ]
    if problems:
        raise EvalError("Not in the ingested repo:\n  " + "\n  ".join(problems))


def mentions(text: str, fact: list[str]) -> bool:
    return any(simplify(spelling) in simplify(text) for spelling in fact)


def simplify(text: str) -> str:
    """Ignore capitals, markdown and the special dashes and spaces models like."""
    text = re.sub("[\u2010-\u2015\u2212]", "-", text.lower())
    return re.sub(r"\s+", " ", re.sub("[`*]", "", text))


def judge(question: Question, answer: Answer) -> dict:
    cited = sorted({source.file_path for source in answer.sources if source.cited})
    return {
        "cited_expected_file": question.expected_file in cited,
        "cited_in_exact_form": any(
            source.file_path == question.expected_file
            and has_exact_label(source, answer.answer)
            for source in answer.sources
        ),
        "cited_files": cited,
        "facts_found": [mentions(answer.answer, fact) for fact in question.facts],
        "answer": answer.answer,
    }


def run_question(repo_id: int, question: Question, model: str) -> dict:
    """Ask one model one question, and read what the call used from llm_calls."""
    wait_for_the_next_minute(model)
    # Only changes this program. The app keeps its own setting.
    get_settings().ask_model = model
    with connect() as conn:
        [last] = conn.execute("SELECT coalesce(max(id), 0) FROM llm_calls").fetchone()
    try:
        judged = judge(question, ask(repo_id, question.question, use_cache=False))
        error = None
    except LLMError as exc:  # Such as an empty answer, which is the model's fault.
        judged = judge(question, Answer("", []))
        error = safe_message(exc)
    with connect() as conn:
        calls = conn.execute(
            "SELECT status, tokens, seconds FROM llm_calls "
            "WHERE id > %s AND endpoint = %s AND model = %s ORDER BY id",
            [last, ENDPOINT, model],
        ).fetchall()
    worked = [(tokens, seconds) for status, tokens, seconds in calls if status == 200]
    tokens, seconds = worked[-1] if worked else (None, None)
    return {
        "model": model,
        "question": question.question,
        "expected_file": question.expected_file,
        "facts": question.facts,
        **judged,
        "error": error,
        "tokens": tokens,
        "seconds": round(seconds, 2) if seconds is not None else None,
        "tries": len(calls),
    }


def wait_for_the_next_minute(model: str) -> None:
    """Wait until Groq has room for a whole question again, instead of getting a 429."""
    with connect() as conn:
        row = conn.execute(
            "SELECT minute_tokens_reset_at FROM groq_limits WHERE model = %s", [model]
        ).fetchone()
    if row and row[0]:
        wait = (row[0] - datetime.now(timezone.utc)).total_seconds() + 1
        time.sleep(min(max(wait, 0), MAX_WAIT_SECONDS))


def score(results: list[dict]) -> dict:
    """Add up the results of one model."""

    def average(values: list) -> float | None:
        values = [value for value in values if value is not None]
        return round(sum(values) / len(values), 3) if values else None

    facts = [found for result in results for found in result["facts_found"]]
    return {
        "questions": len(results),
        "cited_file": average([result["cited_expected_file"] for result in results]),
        "exact_form": average([result["cited_in_exact_form"] for result in results]),
        "key_facts": average(facts),
        "all_right": average([is_all_right(result) for result in results]),
        "average_tokens": average([result["tokens"] for result in results]),
        "average_seconds": average([result["seconds"] for result in results]),
        "slowest_seconds": max(
            (result["seconds"] for result in results if result["seconds"]), default=None
        ),
        "calls": sum(result["tries"] for result in results),
    }


def is_all_right(result: dict) -> bool:
    return result["cited_expected_file"] and all(result["facts_found"])


def print_report(run: dict) -> None:
    models = run["models"]
    width = max(20, *(len(model) + 2 for model in models))
    print(f"\n{run['dataset']}, {run['search_method']} search, top_k {run['top_k']}\n")
    print(f"{'':<18}" + "".join(f"{model:>{width}}" for model in models))
    for name, key in (
        ("cited file", "cited_file"),
        ("  in exact form", "exact_form"),
        ("key facts", "key_facts"),
        ("all right", "all_right"),
        ("tokens, average", "average_tokens"),
        ("seconds, average", "average_seconds"),
        ("seconds, slowest", "slowest_seconds"),
        ("Groq calls", "calls"),
    ):
        values = [run["scores"][model][key] for model in models if model in run["scores"]]
        print(f"{name:<18}" + "".join(f"{format_number(v):>{width}}" for v in values))

    print("\nWhat was missed. Read the answer, because the checks are simple:")
    misses = [result for result in run["results"] if not is_all_right(result)]
    for result in misses:
        print(f"\n  {result['model']}: {result['question']}")
        if result["error"]:
            print(f"    error: {result['error']}")
        if not result["cited_expected_file"]:
            cited = ", ".join(result["cited_files"]) or "nothing"
            print(f"    should cite {result['expected_file']}, but cited {cited}")
        for fact, found in zip(result["facts"], result["facts_found"]):
            if not found:
                print(f"    didn't mention {' or '.join(fact)}")
        print("    answer: " + " ".join(result["answer"].split()))
    if not misses:
        print("  nothing")


def format_number(value: float | None) -> str:
    if value is None:
        return "-"
    return f"{value:,}" if isinstance(value, int) else f"{value:,.3f}".rstrip("0").rstrip(".")


def run_eval(
    dataset: str,
    repo: str,
    models: list[str] | None = None,
    resume: str | None = None,
    dry_run: bool = False,
) -> Path | None:
    """Ask every model every question, and return the path of the saved results."""
    settings = get_settings()
    models = models or [settings.chat_model, settings.subagent_model]
    models = list(dict.fromkeys(models))
    questions = load_dataset(DATASETS_DIR / f"{dataset}.jsonl")
    with connect() as conn:
        repo_id = find_repo(conn, repo)
    check_dataset(repo_id, questions)

    now = datetime.now(timezone.utc)
    path = RESULTS_DIR / f"{now:%Y-%m-%d_%H%M%S}_answers.json"
    run = {
        "created_at": now.isoformat(timespec="seconds"),
        "dataset": dataset,
        "models": models,
        "search_method": settings.search_method,
        "top_k": settings.top_k,
        "scores": {},
        "results": [],
    }
    if resume:
        path = RESULTS_DIR / Path(resume).name
        if not path.exists():
            raise EvalError(f"There are no results at {path}")
        saved = json.loads(path.read_text("utf-8"))
        same = ("dataset", "models", "search_method", "top_k")
        if any(saved[name] != run[name] for name in same):
            raise EvalError(f"{path.name} used other models or settings")
        run = saved

    done = {(result["model"], result["question"]) for result in run["results"]}
    # One question at a time for all models, so a slow moment at Groq hits them all.
    todo = [(q, m) for q in questions for m in models if (m, q.question) not in done]
    print(f"This makes {len(todo)} Groq calls:")
    for model in models:
        print(f"  {sum(m == model for _, m in todo)} to {model}")
    if dry_run:
        return None

    usage.endpoint.set(ENDPOINT)
    embed_questions([question.question for question in questions])
    RESULTS_DIR.mkdir(exist_ok=True)
    for question, model in todo:
        print(f"{model}: {question.question}", flush=True)
        try:
            run["results"].append(run_question(repo_id, question, model))
        except OpenAIError as exc:
            again = f"--resume {path.name}" if run["results"] else "the same command"
            raise EvalError(
                f"Stopped: {safe_message(exc)}\nContinue later with {again}"
            ) from exc
        run["scores"] = {
            m: score([result for result in run["results"] if result["model"] == m])
            for m in models
        }
        path.write_text(json.dumps(run, indent=2) + "\n", "utf-8")

    print_report(run)
    print(f"\nSaved {path}")
    return path


def main(args: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Compare models on answer quality.")
    parser.add_argument(
        "--dataset", default="itsdangerous_answers", help="a file in evals/datasets"
    )
    parser.add_argument("--repo", default="itsdangerous", help="the ingested repo")
    parser.add_argument(
        "--models", type=lambda text: text.split(","), help="separated by commas"
    )
    parser.add_argument("--resume", help="a results file to add the missing answers to")
    parser.add_argument("--dry-run", action="store_true", help="only count the calls")
    options = parser.parse_args(args)
    try:
        run_eval(
            options.dataset, options.repo, options.models, options.resume, options.dry_run
        )
    except EvalError as exc:
        sys.exit(f"Error: {exc}")
    except (OpenAIError, LLMError) as exc:
        sys.exit(f"Error: {safe_message(exc)}")


if __name__ == "__main__":
    main()
