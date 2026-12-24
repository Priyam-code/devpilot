"""Tests for the saved answers of /ask. llm.embed and llm.chat are mocked."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from app import llm, usage
from app.ingest import ingest
from app.main import app
from app.retrieval import answer

QUESTION = "What does near do?"
URL = "https://github.com/ada/demo"


@pytest.fixture(autouse=True)
def embed(monkeypatch):
    mock = MagicMock(side_effect=lambda texts: [[1.0] + [0.0] * 767 for _ in texts])
    monkeypatch.setattr(llm, "embed", mock)
    return mock


@pytest.fixture(autouse=True)
def chat(monkeypatch):
    """Gives a different answer each time, so a reused one is easy to spot."""
    answers = (f"Answer {n} [app/a.py:1-2]" for n in range(1, 100))
    mock = MagicMock(side_effect=lambda messages: next(answers))
    monkeypatch.setattr(llm, "chat", mock)
    return mock


@pytest.fixture(autouse=True)
def settings(monkeypatch):
    fake = SimpleNamespace(
        search_method="vector",
        top_k=10,
        chat_model="agent-model",
        ask_model="ask-model",
        subagent_model="helper-model",
        embed_model="embed-model",
        groq_daily_calls=100,
        groq_daily_tokens=200_000,
        gemini_daily_calls=None,
    )
    monkeypatch.setattr(answer, "get_settings", lambda: fake)
    monkeypatch.setattr(usage, "get_settings", lambda: fake)
    return fake


@pytest.fixture
def repo_id(add_repo):
    return add_repo(
        chunks=[("app/a.py", "near", 1, 2, "def near():\n    return 'near'", 9.0)]
    )


@pytest.fixture
def ingest_again(conn, monkeypatch, tmp_path):
    """Ingest the repo with POST /repos. The clone is a folder with one file."""

    def fake_clone(git_url, folder):
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "new.py").write_text("def new():\n    return 1\n")

    monkeypatch.setattr(ingest, "REPOS_DIR", tmp_path)
    monkeypatch.setattr(ingest, "clone_repo", fake_clone)
    return lambda: TestClient(app, raise_server_exceptions=False).post(
        "/repos", json={"git_url": URL}
    )


def ask(repo_id, question=QUESTION):
    body = {"repo_id": repo_id, "question": question}
    return TestClient(app, raise_server_exceptions=False).post("/ask", json=body)


def test_a_repeated_question_makes_no_model_calls(repo_id, chat, embed):
    first = ask(repo_id).json()
    chat.reset_mock()
    embed.reset_mock()

    second = ask(repo_id).json()

    assert (first["cached"], second["cached"]) == (False, True)
    assert second == first | {"cached": True}
    assert second["sources"][0]["cited"] is True
    chat.assert_not_called()
    embed.assert_not_called()


def test_spaces_around_the_question_do_not_matter(repo_id):
    ask(repo_id)
    assert ask(repo_id, f"  {QUESTION} ").json()["cached"] is True


@pytest.mark.parametrize(
    "change", [{"search_method": "hybrid"}, {"top_k": 5}, {"ask_model": "other"}]
)
def test_another_setting_needs_a_new_answer(repo_id, settings, change):
    ask(repo_id)
    before = dict(vars(settings))

    vars(settings).update(change)
    assert ask(repo_id).json()["cached"] is False

    # The first answer is still there for the old setting.
    vars(settings).update(before)
    again = ask(repo_id).json()
    assert (again["cached"], again["answer"]) == (True, "Answer 1 [app/a.py:1-2]")


def test_another_question_or_repo_needs_a_new_answer(repo_id, add_repo):
    ask(repo_id)
    other = add_repo("other", chunks=[("b.py", "far", 1, 1, "pass", 1.0)])

    assert ask(repo_id, "Something else?").json()["cached"] is False
    assert ask(other).json()["cached"] is False


@pytest.mark.parametrize("hours, cached", [(23, True), (25, False)])
def test_answers_are_kept_for_24_hours(repo_id, conn, hours, cached):
    ask(repo_id)
    conn.execute(
        "UPDATE answer_cache SET created_at = now() - make_interval(hours => %s)", [hours]
    )

    assert ask(repo_id).json()["cached"] is cached
    # A new answer replaces the old one, and counts from now.
    assert ask(repo_id).json()["cached"] is True


def test_old_answers_are_deleted(repo_id, conn):
    ask(repo_id, "Old question?")
    conn.execute("UPDATE answer_cache SET created_at = now() - interval '25 hours'")

    ask(repo_id)

    assert conn.execute("SELECT question FROM answer_cache").fetchall() == [(QUESTION,)]


def test_a_very_long_question(repo_id):
    question = "".join(chr(0x4E00 + n) for n in range(2_000))
    ask(repo_id, question)
    assert ask(repo_id, question).json()["cached"] is True


def test_errors_are_not_saved(repo_id, chat):
    chat.side_effect = [llm.LLMError("quota used up"), "", "Fine now"]

    assert ask(repo_id).status_code == 502
    assert ask(repo_id).status_code == 502
    assert ask(repo_id).json()["answer"] == "Fine now"


def test_an_answer_with_a_character_that_postgres_refuses(repo_id, chat):
    chat.side_effect = ["a\0b"]
    assert ask(repo_id).status_code == 200
    assert ask(repo_id).json()["answer"] == "ab"


# ingesting again


def test_ingesting_again_clears_only_that_repo(repo_id, add_repo, ingest_again):
    other = add_repo("other", chunks=[("b.py", "far", 1, 1, "pass", 1.0)])
    ask(repo_id)
    ask(other)

    assert ingest_again().json()["repo_id"] == repo_id

    fresh = ask(repo_id).json()
    assert fresh["cached"] is False
    assert [source["symbol_name"] for source in fresh["sources"]] == ["new"]
    assert ask(other).json()["cached"] is True


def test_an_answer_that_was_on_its_way_during_an_ingest(repo_id, chat, ingest_again):
    def slow(messages):
        ingest_again()
        return "About the old code"

    chat.side_effect = slow
    assert ask(repo_id).json()["answer"] == "About the old code"

    chat.side_effect = ["About the new code"]
    later = ask(repo_id).json()
    assert (later["answer"], later["cached"]) == ("About the new code", False)


def test_no_old_answer_after_a_failed_ingest(repo_id, ingest_again, monkeypatch):
    ask(repo_id)
    failed = MagicMock(side_effect=ingest.CloneError("no network"))
    monkeypatch.setattr(ingest, "clone_repo", failed)
    ingest_again()

    assert ask(repo_id).status_code == 409


# GET /usage


def test_usage_shows_the_saved_calls(repo_id, conn):
    conn.execute(
        "INSERT INTO llm_calls (provider, model, endpoint, status, tokens, seconds) "
        "VALUES ('groq', 'ask-model', '/ask', 200, 500, 2.0)"
    )
    for _ in range(4):
        ask(repo_id)

    body = TestClient(app).get("/usage").json()

    [model] = [row for row in body["models"] if row["model"] == "ask-model"]
    assert model["saved_by_cache"] == 3
    # A reused answer isn't a call, an error or a very fast reply.
    assert (model["calls"]["used"], model["tokens"]["used"]) == (1, 500)
    assert (model["refused_429"], model["other_errors"]) == (0, 0)
    assert body["endpoints"] == [
        {"endpoint": "/ask", "calls": 1, "average_seconds": 2.0}
    ]


def test_a_hit_that_cannot_be_counted_is_still_answered(repo_id, monkeypatch, caplog):
    ask(repo_id)
    monkeypatch.setattr(usage, "connect", MagicMock(side_effect=RuntimeError("x")))

    assert ask(repo_id).json()["cached"] is True
    assert "Could not record a cache hit: RuntimeError" in caplog.text


# tracing


def test_trace_of_a_reused_answer(repo_id, langfuse):
    ask(repo_id)
    ask(repo_id)

    assert langfuse.tree == ["/ask", "  search", "/ask"]
    first, _, second = langfuse.spans
    assert first.data["observation.metadata.cached"] == "false"
    assert second.data["observation.metadata.cached"] == "true"
