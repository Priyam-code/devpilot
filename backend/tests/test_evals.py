"""Tests for the retrieval eval. llm.embed is mocked, and the SQL runs for real."""

import json
import re
import subprocess
from collections import Counter
from types import SimpleNamespace
from unittest.mock import MagicMock

import ingest_repo
import pytest
import run_evals
from fakes import KEY
from pydantic import SecretStr

from app import llm
from app.ingest import ingest
from app.retrieval.search import SearchResult

DATASET = [
    {
        "split": "tune",
        "kind": "name",
        "question": "What does near do?",
        "expected_file": "a.py",
        "expected_symbols": ["near"],
    },
    {
        "split": "tune",
        "kind": "behaviour",
        "question": "How does it go far?",
        "expected_file": "b.py",
        "expected_symbols": ["far"],
    },
    {
        "split": "tune",
        "kind": "unanswerable",
        "question": "Does it use Redis?",
        "expected_file": None,
        "expected_symbols": [],
    },
]


@pytest.fixture(autouse=True)
def embed(monkeypatch):
    # Every question gets the same vector, so the closest chunk always wins.
    mock = MagicMock(side_effect=lambda texts: [[1.0] + [0.0] * 767 for _ in texts])
    monkeypatch.setattr(llm, "embed", mock)
    return mock


@pytest.fixture
def write_dataset(tmp_path, monkeypatch):
    monkeypatch.setattr(run_evals, "DATASETS_DIR", tmp_path)
    monkeypatch.setattr(run_evals, "RESULTS_DIR", tmp_path / "results")

    def write(rows):
        path = tmp_path / "demo.jsonl"
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        return path

    return write


@pytest.fixture
def demo_repo(add_repo):
    return add_repo(
        chunks=[
            ("a.py", "near", 1, 2, "def near(): ...", 9.0),
            ("a.py", "other", 4, 5, "def other(): ...", 5.0),
            ("b.py", "far", 1, 2, "def far(): ...", 0.1),
        ]
    )


# scores


def test_score():
    assert run_evals.score([1, 2, 6, None]) == {
        "questions": 4,
        "hit@1": 0.25,
        "hit@5": 0.5,
        "hit@8": 0.75,
        "hit@10": 0.75,
        "mrr": 0.417,  # (1 + 1/2 + 1/6 + 0) / 4
    }


def test_score_of_nothing():
    assert run_evals.score([])["mrr"] is None


def test_judge_finds_the_first_match():
    chunks = [
        SearchResult("b.py", "near", 1, 2, ""),  # right name, wrong file
        SearchResult("a.py", "other", 1, 2, ""),
        SearchResult("a.py", "near", 4, 5, ""),
        SearchResult("a.py", "near", 7, 8, ""),
    ]

    result = run_evals.judge(run_evals.Question(**DATASET[0]), chunks)

    assert (result["file_rank"], result["symbol_rank"]) == (2, 3)


def test_judge_accepts_any_of_the_expected_symbols():
    question = run_evals.Question(**DATASET[0] | {"expected_symbols": ["A.f", "A"]})
    chunks = [SearchResult("a.py", name, 1, 9, "") for name in ("B", "A", "A.f")]

    assert run_evals.judge(question, chunks)["symbol_rank"] == 2


def test_judge_ignores_overload_stubs():
    chunks = [
        SearchResult("a.py", "near", 1, 2, "    @t.overload\n    def near(): ..."),
        SearchResult("a.py", "near", 4, 5, "    def near():\n        return 1"),
    ]

    result = run_evals.judge(run_evals.Question(**DATASET[0]), chunks)

    assert (result["file_rank"], result["symbol_rank"]) == (1, 2)


# the full run


def test_full_run(conn, demo_repo, write_dataset, capsys):
    write_dataset(DATASET)

    run_evals.main(["--method", "vector", "--dataset", "demo"])

    [path] = run_evals.RESULTS_DIR.iterdir()
    assert path.name.endswith("_vector_tune.json")
    run = json.loads(path.read_text())
    assert (run["method"], run["dataset"], run["chunks"]) == ("vector", "demo", 3)
    # Ranks are 1 and 3. The unanswerable question isn't scored.
    expected = {
        "questions": 2,
        "hit@1": 0.5,
        "hit@5": 1,
        "hit@8": 1,
        "hit@10": 1,
        "mrr": 0.667,
    }
    assert run["scores"]["file"]["all"] == expected
    assert run["scores"]["symbol"]["all"] == expected
    assert run["scores"]["file"]["name"]["mrr"] == 1
    assert run["scores"]["file"]["behaviour"]["mrr"] == 0.333
    assert run["results"][1]["found"] == ["a.py:1-2 near", "a.py:4-5 other", "b.py:1-2 far"]

    output = capsys.readouterr().out
    assert "rank 3        How does it go far?" in output
    assert "What does near do?" not in output
    assert "Not scored: 1 questions" in output


def test_only_the_chosen_split_is_used(conn, demo_repo, write_dataset, embed):
    write_dataset([DATASET[0], DATASET[1] | {"split": "test"}])

    path = run_evals.run_eval("vector", "demo", "test")

    embed.assert_called_once_with([DATASET[1]["question"]])
    [result] = json.loads(path.read_text())["results"]
    assert result["question"] == DATASET[1]["question"]


def test_questions_are_embedded_in_one_batch_and_only_once(
    conn, demo_repo, write_dataset, embed
):
    write_dataset(DATASET)

    run_evals.run_eval("vector", "demo", "tune")
    embed.assert_called_once_with([row["question"] for row in DATASET])

    embed.reset_mock()
    run_evals.run_eval("vector", "demo", "tune")
    embed.assert_not_called()


# limits, for the weekly run on GitHub


def test_scores_at_the_limit_pass(conn, demo_repo, write_dataset, tmp_path):
    write_dataset(DATASET)
    folder = tmp_path / "somewhere" / "else"

    limits = ["--min-hit-at-8", "1", "--min-mrr", "0.667"]
    run_evals.main(["--dataset", "demo", "--save-to", str(folder), *limits])

    assert len(list(folder.iterdir())) == 1
    assert not run_evals.RESULTS_DIR.exists()


def test_scores_below_a_limit_fail_but_are_saved(conn, demo_repo, write_dataset):
    write_dataset(DATASET)

    with pytest.raises(SystemExit) as stopped:
        run_evals.main(["--dataset", "demo", "--min-hit-at-8", "0.9", "--min-mrr", "0.67"])

    # A text instead of a number makes the exit code 1, so GitHub sees a failure.
    assert stopped.value.code == (
        "Error: The scores are too low:\n"
        "  symbol mrr is 0.667, but must be at least 0.67"
    )
    assert len(list(run_evals.RESULTS_DIR.iterdir())) == 1


def test_no_questions_to_score_is_a_failure(conn, demo_repo, write_dataset):
    write_dataset([DATASET[2]])
    with pytest.raises(SystemExit, match="no questions to measure symbol hit@8"):
        run_evals.main(["--dataset", "demo", "--min-hit-at-8", "0.9"])


# the ingest command


@pytest.fixture
def clone(monkeypatch, tmp_path):
    """Makes a real git repo instead of cloning one from GitHub."""

    def fake_clone(git_url, folder):
        folder.mkdir(parents=True)
        (folder / "a.py").write_text("def near():\n    return 1\n")
        for command in (
            ["init", "-q"],
            ["add", "."],
            ["-c", "user.name=a", "-c", "user.email=a@b", "commit", "-q", "-m", "x"],
        ):
            subprocess.run(["git", *command], cwd=folder, check=True)

    monkeypatch.setattr(ingest, "REPOS_DIR", tmp_path / "repos")
    monkeypatch.setattr(ingest, "clone_repo", fake_clone)


def test_ingest_command(conn, clone, capfd, tmp_path):
    ingest_repo.main("https://github.com/ada/demo")

    output = capfd.readouterr().out
    assert "1 files, 1 chunks, 1 embedded" in output
    assert f"This is repo_id {run_evals.find_repo(conn, 'demo')}" in output
    assert re.search(r"Commit \w+ from \d{4}-\d\d-\d\d", output)
    # The clones that the app itself uses are left alone.
    assert not (tmp_path / "repos").exists()


def test_ingest_command_never_shows_the_key(conn, clone, embed, monkeypatch):
    settings = SimpleNamespace(
        groq_api_key=SecretStr("other-key"), gemini_api_key=SecretStr(KEY)
    )
    monkeypatch.setattr(llm, "get_settings", lambda: settings)
    embed.side_effect = llm.LLMError(f"Bad key {KEY}")

    with pytest.raises(SystemExit) as stopped:
        ingest_repo.main("https://github.com/ada/demo")

    assert stopped.value.code == "Error: Bad key [key removed]"


# mistakes in the dataset


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"expected_file": "typo.py"}, "no file typo.py"),
        ({"expected_symbols": ["near", "typo"]}, "no typo in a.py"),
        ({"expected_file": None}, "line 1: every question needs an expected_file"),
        ({"kind": "typo"}, "line 1: unknown kind typo"),
        ({"split": "typo"}, "line 1: unknown split typo"),
        ({"extra": 1}, "line 1"),
    ],
)
def test_dataset_mistakes_stop_the_run(
    conn, demo_repo, write_dataset, embed, change, message
):
    write_dataset([DATASET[0] | change])

    with pytest.raises(SystemExit, match=message):
        run_evals.main(["--dataset", "demo"])
    embed.assert_not_called()


def test_keyword_method_does_not_embed(conn, demo_repo, write_dataset, embed):
    write_dataset(DATASET)

    path = run_evals.run_eval("keyword", "demo", "tune")

    embed.assert_not_called()
    assert json.loads(path.read_text())["results"][0]["found"] == ["a.py:1-2 near"]


def test_hybrid_method(conn, demo_repo, write_dataset):
    write_dataset(DATASET)

    path = run_evals.run_eval("hybrid", "demo", "tune")

    # Vector search puts "far" last, but it matches a word in the question.
    assert json.loads(path.read_text())["results"][1]["symbol_rank"] == 1


def test_repo_must_be_ingested(conn, write_dataset):
    write_dataset(DATASET)

    with pytest.raises(SystemExit, match="Expected 1 ready repo named demo, found 0"):
        run_evals.main(["--dataset", "demo"])


def test_unknown_method(capsys):
    with pytest.raises(SystemExit):
        run_evals.main(["--method", "typo"])
    assert "invalid choice: 'typo'" in capsys.readouterr().err


def test_itsdangerous_dataset():
    path = run_evals.DATASETS_DIR / "itsdangerous.jsonl"
    questions = run_evals.load_dataset(path)

    assert Counter((q.split, q.kind) for q in questions) == {
        ("tune", "name"): 11,
        ("tune", "behaviour"): 11,
        ("tune", "unanswerable"): 3,
        ("test", "name"): 1,
        ("test", "behaviour"): 14,
    }
    assert len({q.question for q in questions}) == 40
