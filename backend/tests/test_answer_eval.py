"""Tests for the answer eval. Groq is a small web server on this machine."""

import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import run_answer_eval as evals
import run_evals
from fakes import KEY, VECTOR, error, says

from app import llm, usage
from app.retrieval import answer, search

CODE = "def load():\n    return parse(text)"
ROW = {
    "question": "How is it read?",
    "expected_file": "app/a.py",
    "facts": [["parse"], ["load", "loader"]],
}
GOOD = "`load` calls parse. [app/a.py:1-2]"


@pytest.fixture(autouse=True)
def settings(monkeypatch, models, tmp_path):
    fake = llm.get_settings()
    vars(fake).update(
        chat_model="big",
        subagent_model="small",
        ask_model="big",
        groq_daily_calls=100,
        groq_daily_tokens=200_000,
        gemini_daily_calls=None,
    )
    for module in (evals, usage, answer, search):
        monkeypatch.setattr(module, "get_settings", lambda: fake, raising=False)
    monkeypatch.setattr(evals, "DATASETS_DIR", tmp_path)
    monkeypatch.setattr(evals, "RESULTS_DIR", tmp_path / "results")
    return fake


@pytest.fixture(autouse=True)
def sleep(monkeypatch):
    mock = MagicMock()
    monkeypatch.setattr(evals.time, "sleep", mock)
    return mock


@pytest.fixture(autouse=True)
def keep_endpoint():
    """The eval sets this for its whole process, which here is all the tests."""
    token = usage.endpoint.set("script")
    yield
    usage.endpoint.reset(token)


@pytest.fixture
def dataset(tmp_path, add_repo):
    add_repo(chunks=[("app/a.py", "load", 1, 2, CODE, 9.0), ("b.py", "x", 1, 1, "x", 1.0)])

    def write(*rows):
        text = "".join(json.dumps(ROW | row) + "\n" for row in rows)
        (tmp_path / "answers.jsonl").write_text(text)

    write({})
    return write


def run(**options):
    return evals.run_eval("answers", "demo", **options)


def saved(path):
    return json.loads(path.read_text())


def models_asked(groq):
    return [request["model"] for request in groq.requests if "messages" in request]


# a whole run


def test_compares_two_models(dataset, models, capsys):
    dataset({}, {"question": "What else?"})
    wrong = "No idea. [b.py:1-1]"
    models.replies = [VECTOR_FOR_2, says(GOOD), says(wrong), says(GOOD), says(GOOD)]

    result = saved(run())

    # The models take turns, and nothing comes from the cache.
    assert models_asked(models) == ["big", "small", "big", "small"]
    big, small = result["scores"]["big"], result["scores"]["small"]
    assert (big["cited_file"], big["key_facts"], big["all_right"]) == (1.0, 1.0, 1.0)
    assert (small["cited_file"], small["key_facts"], small["all_right"]) == (0.5, 0.5, 0.5)
    assert (big["average_tokens"], big["calls"]) == (120, 2)
    assert big["average_seconds"] is not None
    report = capsys.readouterr().out
    assert "This makes 4 Groq calls:\n  2 to big\n  2 to small" in report
    assert "should cite app/a.py, but cited b.py" in report
    assert "didn't mention load or loader" in report
    assert "answer: No idea. [b.py:1-1]" in report


VECTOR_FOR_2 = (
    200,
    VECTOR[1] | {"data": [VECTOR[1]["data"][0] | {"index": n} for n in range(2)]},
)


def test_saved_answers_are_not_used_and_none_are_saved(dataset, models, conn, settings):
    models.replies = [VECTOR, says("Old answer"), says(GOOD), says(GOOD)]
    [repo_id] = conn.execute("SELECT id FROM repos").fetchone()
    answer.ask(repo_id, ROW["question"])

    results = saved(run())["results"]

    assert [row["answer"] for row in results] == [GOOD, GOOD]
    assert conn.execute("SELECT model, answer->>'answer' FROM answer_cache").fetchall() == [
        ("big", "Old answer")
    ]


def test_shows_if_the_form_was_exact(dataset, models, capsys):
    models.replies = [VECTOR, says(GOOD), says("`load` calls parse. [a.py:1-2]")]

    scores = saved(run())["scores"]

    assert (scores["big"]["cited_file"], scores["big"]["exact_form"]) == (1.0, 1.0)
    assert (scores["small"]["cited_file"], scores["small"]["exact_form"]) == (1.0, 0.0)
    assert scores["small"]["all_right"] == 1.0
    assert "in exact form" in capsys.readouterr().out


def test_dry_run_makes_no_calls(dataset, models, capsys):
    assert run(dry_run=True) is None
    assert models.requests == []
    assert "This makes 2 Groq calls" in capsys.readouterr().out


def test_calls_have_their_own_name_in_usage(dataset, models, conn):
    models.replies = [VECTOR, says(GOOD)]
    run()
    names = conn.execute("SELECT DISTINCT endpoint FROM llm_calls").fetchall()
    assert names == [("answer_eval",)]


def test_waits_until_groq_has_room_again(dataset, models, sleep, conn):
    models.replies = [VECTOR, says(GOOD)]
    reset = datetime.now(timezone.utc) + timedelta(seconds=40)
    conn.execute(
        "INSERT INTO groq_limits VALUES ('big', 100, 50, now(), 8000, 100, %s, now())",
        [reset],
    )

    run()

    [wait] = [call.args[0] for call in sleep.call_args_list if call.args[0] > 5]
    assert 38 < wait <= 41


def test_a_refused_try_is_not_part_of_the_time(dataset, models):
    models.replies = [VECTOR, error(429, "rate_limit_exceeded"), says(GOOD)]
    first = saved(run())["results"][0]
    assert (first["tries"], first["tokens"]) == (2, 120)
    assert first["cited_expected_file"] is True


def test_an_empty_answer_gets_no_points(dataset, models):
    models.replies = [VECTOR, says(""), says(GOOD)]
    result = saved(run())
    assert result["scores"]["big"]["all_right"] == 0
    assert "empty answer" in result["results"][0]["error"]
    assert result["scores"]["small"]["all_right"] == 1


def test_stops_at_the_daily_limit_and_continues_later(dataset, models):
    models.replies = [VECTOR, says(GOOD), error(429, "rate_limit_exceeded")]
    with pytest.raises(evals.EvalError, match="Continue later with --resume") as stopped:
        run()
    assert KEY not in str(stopped.value)

    models.replies = [says(GOOD)]
    models.requests.clear()
    [file] = evals.RESULTS_DIR.iterdir()
    result = saved(run(resume=file.name))

    assert models_asked(models) == ["small"]
    assert len(result["results"]) == 2
    with pytest.raises(evals.EvalError, match="other models"):
        run(resume=file.name, models=["big"])


# scoring


@pytest.mark.parametrize(
    "text",
    ["Uses django-concat", "uses `Django\u2011concat`", "**django-concat** is used"],
)
def test_ignores_capitals_markdown_and_dashes(text):
    assert evals.mentions(text, ["django-concat"])


def test_a_longer_name_is_not_the_same_fact():
    assert not evals.mentions("Call loads_unsafe()", ["load_unsafe"])


def test_only_a_real_citation_counts():
    source = SimpleNamespace(file_path="app/a.py", label="app/a.py:1-2", cited=False)
    answered = SimpleNamespace(answer="See app/a.py: parse", sources=[source])
    judged = evals.judge(evals.Question(**ROW), answered)
    assert judged["cited_expected_file"] is False
    assert judged["facts_found"] == [True, False]


# the dataset


@pytest.mark.parametrize(
    "change, message",
    [
        ({"facts": [["read"]]}, "the question already says"),
        ({"facts": []}, "needs key facts"),
        ({"facts": [["typo_name"]]}, "no \\['typo_name'\\] in the code"),
        ({"expected_file": "nope.py"}, "no file nope.py"),
    ],
)
def test_mistakes_in_the_dataset(dataset, models, change, message):
    dataset(change)
    with pytest.raises(evals.EvalError, match=message):
        run()
    assert models.requests == []


def test_the_real_dataset_comes_from_the_phase_2_test_set():
    folder = run_evals.DATASETS_DIR
    rows = evals.load_dataset(folder / "itsdangerous_answers.jsonl")
    phase_2 = {
        q.question: q.expected_file
        for q in run_evals.load_dataset(folder / "itsdangerous.jsonl")
        if q.split == "test"
    }
    assert len(rows) == 10
    assert all(phase_2[row.question] == row.expected_file for row in rows)
    assert all(1 <= len(row.facts) <= 2 for row in rows)
