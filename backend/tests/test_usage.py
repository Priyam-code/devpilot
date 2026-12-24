"""Tests for usage tracking. The rows are made up, and Groq and Gemini are fake."""

import logging
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest
from fakes import KEY, VECTOR, error, says
from fastapi.testclient import TestClient
from openai import APITimeoutError, OpenAIError
from pydantic import ValidationError

from app import llm, usage
from app.agents import model
from app.config import Settings
from app.main import app

LEAD, HELPER, EMBED = "lead-model", "helper-model", "embed-model"


@pytest.fixture(autouse=True)
def settings(monkeypatch):
    fake = SimpleNamespace(
        chat_model=LEAD,
        subagent_model=HELPER,
        ask_model=LEAD,
        embed_model=EMBED,
        groq_daily_calls=100,
        groq_daily_tokens=200_000,
        gemini_daily_calls=None,
    )
    monkeypatch.setattr(usage, "get_settings", lambda: fake)
    return fake


@pytest.fixture
def add(conn):
    """Add made-up calls to the table."""

    def add(count=1, name=LEAD, status=200, tokens=10, seconds=1.0, where="/ask", hours=0):
        provider = "gemini" if name == EMBED else "groq"
        for _ in range(count):
            conn.execute(
                "INSERT INTO llm_calls (created_at, provider, model, endpoint, status, "
                "tokens, seconds) VALUES (now() - make_interval(hours => %s), "
                "%s, %s, %s, %s, %s, %s)",
                [hours, provider, name, where, status, tokens, seconds],
            )

    return add


@pytest.fixture
def groq_says(conn):
    """Add made-up numbers from Groq."""

    def say(left, limit=100, name=LEAD, reset_in=3_600):
        now = datetime.now(timezone.utc)
        reset_at = now + timedelta(seconds=reset_in)
        conn.execute(
            "INSERT INTO groq_limits VALUES (%s, %s, %s, %s, 8000, 5000, %s, %s)",
            [name, limit, left, reset_at, reset_at, now],
        )

    return say


def rows(conn):
    return conn.execute(
        "SELECT provider, model, endpoint, status, tokens FROM llm_calls ORDER BY id"
    ).fetchall()


def get():
    response = TestClient(app).get("/usage")
    assert response.status_code == 200
    body = response.json()
    return SimpleNamespace(
        models={row["model"]: row for row in body["models"]},
        endpoints=body["endpoints"],
        hours=body["hours"],
    )


# recording


def test_records_a_chat_call(conn, models):
    models.replies = [says("hi")]

    llm.chat([{"role": "user", "content": f"private question {KEY}"}])

    assert rows(conn) == [("groq", LEAD, "script", 200, 120)]
    [everything] = conn.execute("SELECT llm_calls::text FROM llm_calls").fetchone()
    assert "private" not in everything and KEY not in everything


def test_records_an_embedding_call(conn, models):
    models.replies = [VECTOR]

    llm.embed(["code"])

    assert rows(conn) == [("gemini", EMBED, "script", 200, 7)]


def test_embedding_reply_without_tokens(conn, models):
    status, body = VECTOR
    models.replies = [(status, {k: v for k, v in body.items() if k != "usage"})]

    llm.embed(["code"])

    assert rows(conn) == [("gemini", EMBED, "script", 200, None)]


def test_records_retries_that_the_openai_package_hides(conn, models, monkeypatch):
    slow_down = error(429, "rate_limit_exceeded")
    models.replies = [slow_down, slow_down, says("hi")]
    monkeypatch.setattr(model, "get_settings", llm.get_settings)

    # The agents use another client than /ask, so this checks that one too.
    assert model.chat_model().invoke("hello").text == "hi"

    assert [row[3] for row in rows(conn)] == [429, 429, 200]
    lead = get().models[LEAD]
    assert (lead["calls"]["used"], lead["refused_429"]) == (1, 2)


def test_records_a_call_without_an_answer(conn, models, monkeypatch):
    def too_slow(*args):
        raise usage.httpx2.ReadTimeout("too slow")

    monkeypatch.setattr(usage.httpx2.HTTPTransport, "handle_request", too_slow)

    with pytest.raises(APITimeoutError):
        llm.chat([{"role": "user", "content": "hi"}])

    assert {row[3] for row in rows(conn)} == {None}
    assert get().models[LEAD]["other_errors"] == len(rows(conn)) > 0


def test_records_the_endpoint(add_repo, conn, models):
    repo_id = add_repo(chunks=[("app/a.py", "load", 1, 2, "def load():\n    pass", 9.0)])
    models.replies = [VECTOR, says("It loads.")]
    client = TestClient(app)

    client.post("/ask", json={"repo_id": repo_id, "question": "What is load?"})
    llm.chat([{"role": "user", "content": "hi"}])

    assert [row[2] for row in rows(conn)] == ["/ask", "/ask", "script"]


def test_a_failed_save_does_not_break_the_call(conn, models, monkeypatch, caplog):
    def broken():
        raise RuntimeError("secret text")

    monkeypatch.setattr(usage, "connect", broken)
    models.replies = [says("hi")]

    assert llm.chat([{"role": "user", "content": "hi"}]) == "hi"

    assert "Could not record a model call: RuntimeError" in caplog.text
    assert "secret text" not in caplog.text


# Groq's own numbers


HEADERS = {
    "x-ratelimit-limit-requests": "100",
    "x-ratelimit-remaining-requests": "58",
    "x-ratelimit-reset-requests": "10h4m48s",
    "x-ratelimit-limit-tokens": "8000",
    "x-ratelimit-remaining-tokens": "5200",
    "x-ratelimit-reset-tokens": "21s",
}


def test_shows_groqs_numbers_next_to_ours(conn, models):
    models.replies = [says("hi")]
    models.headers = HEADERS

    llm.chat([{"role": "user", "content": "hi"}])

    lead = get().models[LEAD]
    assert lead["calls"] == {"used": 1, "limit": 100, "percent": 1.0}
    says_groq = lead["groq_says"]
    assert says_groq["calls"] == {"used": 42, "limit": 100, "percent": 42.0}
    assert says_groq["tokens_left_this_minute"] == 5200
    assert says_groq["tokens_limit_per_minute"] == 8000
    as_of = datetime.fromisoformat(says_groq["as_of"])
    wait = datetime.fromisoformat(says_groq["calls_reset_at"]) - as_of
    assert wait == timedelta(hours=10, minutes=4, seconds=48)


def test_only_the_latest_numbers_are_kept(conn, models):
    models.replies = [says("hi")]
    for left in ("58", "57"):
        models.headers = HEADERS | {"x-ratelimit-remaining-requests": left}
        llm.chat([{"role": "user", "content": "hi"}])
    # An answer without the headers doesn't erase them.
    models.headers = {}
    llm.chat([{"role": "user", "content": "hi"}])

    assert get().models[LEAD]["groq_says"]["calls"]["used"] == 43


def test_refused_calls_update_groqs_numbers_too(conn, models):
    models.replies = [error(429, "rate_limit_exceeded")]
    models.headers = HEADERS | {"x-ratelimit-remaining-requests": "0"}

    with pytest.raises(OpenAIError):
        llm.chat([{"role": "user", "content": "hi"}])

    lead = get().models[LEAD]
    assert lead["calls"]["used"] == 0
    assert lead["groq_says"]["calls"]["used"] == 100
    assert "100 of 100 calls (Groq's count)" in lead["warning"]


@pytest.mark.parametrize(
    "text, seconds",
    [("2m59.56s", 179.56), ("120ms", 0.12), ("1h2m3s", 3723), ("1d", 86400), ("0s", 0)],
)
def test_reads_groqs_waiting_times(text, seconds):
    now = datetime.now(timezone.utc)
    assert usage._reset_time(text, now) == now + timedelta(seconds=seconds)


@pytest.mark.parametrize("text", [None, "", "soon", "5", "5s later"])
def test_unreadable_waiting_times(text):
    assert usage._reset_time(text, datetime.now(timezone.utc)) is None


# GET /usage


def test_adds_up_each_model(add):
    add(3, tokens=1_000)
    add(2, status=429, tokens=None)
    add(1, status=400, tokens=None)
    add(5, name=HELPER, tokens=100)

    found = get()

    assert found.hours == 24
    lead = found.models[LEAD]
    # A refused call isn't counted. Another failed call may have used the model.
    assert lead["calls"] == {"used": 4, "limit": 100, "percent": 4.0}
    assert lead["tokens"] == {"used": 3_000, "limit": 200_000, "percent": 1.5}
    assert (lead["refused_429"], lead["other_errors"]) == (2, 1)
    assert found.models[HELPER]["calls"]["used"] == 5
    assert lead["groq_says"] is None and lead["warning"] is None


def test_only_the_last_24_hours(add):
    add(2, hours=23)
    add(7, hours=25)

    found = get()

    assert found.models[LEAD]["calls"]["used"] == 2
    assert found.endpoints[0]["calls"] == 2


def test_nothing_used_yet(conn):
    found = get()

    assert list(found.models) == [LEAD, HELPER, EMBED]
    assert found.models[LEAD]["calls"] == {"used": 0, "limit": 100, "percent": 0.0}
    assert found.endpoints == []


def test_a_model_that_is_no_longer_in_the_settings(add):
    add(name="old-model")
    assert get().models["old-model"]["calls"]["used"] == 1


def test_average_time_per_endpoint(add):
    add(seconds=1.0)
    add(seconds=2.0)
    add(seconds=9.0, where="/investigate", name=HELPER)
    # Refused at once, so it would make /ask look faster than it is.
    add(4, seconds=0.01, status=429)

    assert get().endpoints == [
        {"endpoint": "/ask", "calls": 2, "average_seconds": 1.5},
        {"endpoint": "/investigate", "calls": 1, "average_seconds": 9.0},
    ]


def test_gemini_limit(add, settings):
    add(95, name=EMBED, tokens=None)
    embed = get().models[EMBED]
    assert embed["calls"] == {"used": 95, "limit": None, "percent": None}
    assert embed["warning"] is None

    settings.gemini_daily_calls = 100
    assert "95 of 100 calls (our count)" in get().models[EMBED]["warning"]


# the warning


@pytest.mark.parametrize("used, warned", [(90, False), (91, True)])
def test_warns_above_90_percent_of_the_calls(add, used, warned):
    add(used)
    expected = f"{LEAD} is close to its daily limit: {used} of 100 calls (our count)"
    assert get().models[LEAD]["warning"] == (expected if warned else None)


def test_warns_about_tokens(add, groq_says):
    add(2, tokens=95_000)
    groq_says(left=98)
    assert get().models[LEAD]["warning"] == (
        f"{LEAD} is close to its daily limit: 190,000 of 200,000 tokens (our count)"
    )


def test_trusts_groq_when_it_counts_more(add, groq_says):
    add(5)
    groq_says(left=4)
    assert "96 of 100 calls (Groq's count)" in get().models[LEAD]["warning"]


def test_trusts_groq_when_it_counts_less(add, groq_says):
    add(95)
    groq_says(left=60)
    assert get().models[LEAD]["warning"] is None


def test_uses_our_count_after_groqs_reset_time(add, groq_says):
    add(5)
    groq_says(left=0, reset_in=-1)
    assert get().models[LEAD]["warning"] is None


@pytest.mark.parametrize("before, warned", [(89, False), (90, True)])
def test_logs_the_warning_after_a_call(add, models, caplog, before, warned):
    add(before)
    add(95, name=HELPER)
    models.replies = [says("hi")]

    llm.chat([{"role": "user", "content": "hi"}])

    messages = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    # Only about the model that was just used.
    expected = f"{LEAD} is close to its daily limit: 91 of 100 calls (our count)"
    assert messages == ([expected] if warned else [])


# settings


def test_limits_in_the_settings(monkeypatch):
    for name in ("GROQ_DAILY_CALLS", "GROQ_DAILY_TOKENS", "GEMINI_DAILY_CALLS"):
        monkeypatch.delenv(name, raising=False)
    defaults = Settings()
    assert (defaults.groq_daily_calls, defaults.groq_daily_tokens) == (100, 200_000)
    assert defaults.gemini_daily_calls is None

    monkeypatch.setenv("GEMINI_DAILY_CALLS", "")
    assert Settings().gemini_daily_calls is None
    monkeypatch.setenv("GEMINI_DAILY_CALLS", "1000")
    assert Settings().gemini_daily_calls == 1000
    monkeypatch.setenv("GEMINI_DAILY_CALLS", "-1")
    with pytest.raises(ValidationError):
        Settings()
