"""Tests for the LLM layer. The openai client is always mocked."""

import math
from types import SimpleNamespace
from unittest.mock import MagicMock

import httpx2
import pytest
from fastapi.testclient import TestClient
from openai import AuthenticationError, RateLimitError
from pydantic import ValidationError

from app import llm
from app.config import Settings
from app.main import app

GROQ_KEY = "fake-groq-key"
GEMINI_KEY = "fake-gemini-key"
MESSAGES = [{"role": "user", "content": "hi"}]


def make_settings(**overrides):
    values = {
        "database_url": "postgresql://unused",
        "groq_api_key": GROQ_KEY,
        "groq_base_url": "https://groq.test",
        "chat_model": "chat-model",
        "ask_model": "",
        "subagent_model": "subagent-model",
        "gemini_api_key": GEMINI_KEY,
        "gemini_base_url": "https://gemini.test",
        "embed_model": "embed-model",
    }
    return Settings(**(values | overrides))


def clear_clients():
    llm._groq_client.cache_clear()
    llm._gemini_client.cache_clear()


@pytest.fixture(autouse=True)
def fake(monkeypatch):
    """Replace the OpenAI class, the settings and sleep for every test."""
    groq, gemini = MagicMock(), MagicMock()
    for client in (groq, gemini):
        client.with_options.return_value = client
    groq.chat.completions.create.return_value = chat_response("hello")
    gemini.embeddings.create.side_effect = embed_response

    openai_class = MagicMock(
        side_effect=lambda **kwargs: groq if "groq" in kwargs["base_url"] else gemini
    )
    sleep = MagicMock()
    monkeypatch.setattr(llm, "OpenAI", openai_class)
    monkeypatch.setattr(llm, "get_settings", make_settings)
    monkeypatch.setattr(llm.time, "sleep", sleep)
    monkeypatch.setattr(llm.random, "uniform", lambda low, high: 0)
    clear_clients()
    yield SimpleNamespace(
        groq=groq, gemini=gemini, openai_class=openai_class, sleep=sleep
    )
    clear_clients()


def chat_response(text):
    message = SimpleNamespace(content=text)
    return SimpleNamespace(choices=[SimpleNamespace(message=message)])


def embed_response(*, input, **kwargs):
    """Return a vector for "7" that points in a direction unique to 7."""
    data = [SimpleNamespace(embedding=[float(text), 1.0]) for text in input]
    return SimpleNamespace(data=data)


def api_error(cls, status, message="slow down", headers=None):
    request = httpx2.Request("POST", "https://provider.test")
    response = httpx2.Response(status, headers=headers, request=request)
    return cls(message, response=response, body=None)


def waits(fake):
    return [call.args[0] for call in fake.sleep.call_args_list]


# chat


def test_chat_returns_text(fake):
    assert llm.chat(MESSAGES) == "hello"

    fake.groq.chat.completions.create.assert_called_once_with(
        model="chat-model", messages=MESSAGES
    )
    kwargs = fake.openai_class.call_args.kwargs
    assert kwargs["api_key"] == GROQ_KEY
    assert kwargs["base_url"] == "https://groq.test"


# embed


def test_embed_sends_batches_of_50_and_keeps_order(fake):
    vectors = llm.embed([str(n) for n in range(120)])

    calls = fake.gemini.embeddings.create.call_args_list
    assert [len(call.kwargs["input"]) for call in calls] == [50, 50, 20]
    assert all(call.kwargs["model"] == "embed-model" for call in calls)
    assert all(call.kwargs["dimensions"] == 768 for call in calls)
    # Undo the scaling to recover each text's number.
    assert [round(x / y) for x, y in vectors] == list(range(120))


def test_embed_returns_vectors_of_length_one():
    for vector in llm.embed(["0", "3", "40"]):
        assert math.hypot(*vector) == pytest.approx(1)


def test_embed_nothing_makes_no_call(fake):
    assert llm.embed([]) == []
    fake.gemini.embeddings.create.assert_not_called()


def test_embed_rejects_a_missing_vector(fake):
    fake.gemini.embeddings.create.side_effect = None
    fake.gemini.embeddings.create.return_value = SimpleNamespace(data=[])

    with pytest.raises(llm.LLMError, match="Sent 1 texts but got 0 vectors"):
        llm.embed(["1"])


# retries


def test_429_is_retried_without_resending_finished_batches(fake):
    texts = [str(n) for n in range(60)]
    limited = api_error(RateLimitError, 429)
    fake.gemini.embeddings.create.side_effect = [
        embed_response(input=texts[:50]),
        limited,
        limited,
        embed_response(input=texts[50:]),
    ]

    assert len(llm.embed(texts)) == 60

    calls = fake.gemini.embeddings.create.call_args_list
    assert [len(call.kwargs["input"]) for call in calls] == [50, 10, 10, 10]
    assert waits(fake) == [4, 8]


def test_gives_up_after_five_tries(fake):
    fake.gemini.embeddings.create.side_effect = api_error(RateLimitError, 429)

    with pytest.raises(RateLimitError):
        llm.embed(["1"])

    assert fake.gemini.embeddings.create.call_count == 5
    assert waits(fake) == [4, 8, 16, 32]
    # The SDK must not add retries of its own.
    assert fake.openai_class.call_args.kwargs["max_retries"] == 0


@pytest.mark.parametrize(
    ("retry_after", "expected"),
    [("7", 7), ("500", 60), ("0", 4), ("Mon, 21 Dec 2026 10:00:00 GMT", 4)],
)
def test_retry_after_header(fake, retry_after, expected):
    fake.gemini.embeddings.create.side_effect = [
        api_error(RateLimitError, 429, headers={"retry-after": retry_after}),
        embed_response(input=["1"]),
    ]

    llm.embed(["1"])

    assert waits(fake) == [expected]


def test_other_errors_are_not_retried(fake):
    fake.gemini.embeddings.create.side_effect = api_error(AuthenticationError, 401)

    with pytest.raises(AuthenticationError):
        llm.embed(["1"])

    assert fake.gemini.embeddings.create.call_count == 1
    fake.sleep.assert_not_called()


# GET /health/llm


def get_health():
    response = TestClient(app).get("/health/llm")
    assert response.status_code == 200
    return response


def test_health_ok(fake):
    fake.gemini.embeddings.create.side_effect = None
    fake.gemini.embeddings.create.return_value = SimpleNamespace(
        data=[SimpleNamespace(embedding=[1.0] * 768)]
    )

    assert get_health().json() == {
        "groq": {"status": "ok"},
        "groq_subagent": {"status": "ok"},
        "gemini": {"status": "ok", "vector_size": 768},
    }
    calls = fake.groq.chat.completions.create.call_args_list
    assert [call.kwargs["model"] for call in calls] == ["chat-model", "subagent-model"]
    assert fake.gemini.embeddings.create.call_count == 1


def test_health_reports_errors_without_keys(fake):
    fake.groq.chat.completions.create.side_effect = api_error(
        AuthenticationError, 401, f"bad key {GROQ_KEY}"
    )
    fake.gemini.embeddings.create.side_effect = api_error(
        RateLimitError, 429, f"slow down {GEMINI_KEY}"
    )

    response = get_health()

    assert response.json() == {
        "groq": {"status": "error", "error": "bad key [key removed]"},
        "groq_subagent": {"status": "error", "error": "bad key [key removed]"},
        "gemini": {"status": "error", "error": "slow down [key removed]"},
    }
    # The health check tries each provider only once.
    assert fake.gemini.embeddings.create.call_count == 1
    fake.sleep.assert_not_called()


def test_health_when_only_the_subagent_model_fails(fake):
    def create(model, messages):
        if model == "subagent-model":
            raise api_error(RateLimitError, 429)
        return chat_response("ok")

    fake.groq.chat.completions.create.side_effect = create
    fake.gemini.embeddings.create.side_effect = lambda **_: embed_response(input=["1"])

    body = get_health().json()

    assert body["groq"] == {"status": "ok"}
    assert body["groq_subagent"] == {"status": "error", "error": "slow down"}


def test_health_names_missing_settings(fake, monkeypatch):
    blank = make_settings(chat_model="", subagent_model="", gemini_api_key="")
    monkeypatch.setattr(llm, "get_settings", lambda: blank)

    assert get_health().json() == {
        "groq": {"status": "error", "error": "CHAT_MODEL is not set in .env"},
        "groq_subagent": {
            "status": "error",
            "error": "SUBAGENT_MODEL is not set in .env",
        },
        "gemini": {"status": "error", "error": "GEMINI_API_KEY is not set in .env"},
    }
    fake.groq.chat.completions.create.assert_not_called()


def test_subagent_model_has_a_default(monkeypatch):
    monkeypatch.delenv("SUBAGENT_MODEL", raising=False)
    values = make_settings().model_dump(exclude={"subagent_model"})
    assert Settings(**values).subagent_model == "openai/gpt-oss-20b"


def test_ask_model_defaults_to_the_chat_model(fake, monkeypatch):
    assert make_settings().ask_model == "chat-model"

    monkeypatch.setattr(llm, "get_settings", lambda: make_settings(ask_model="fast"))
    llm.chat(MESSAGES)
    fake.groq.chat.completions.create.assert_called_once_with(
        model="fast", messages=MESSAGES
    )


@pytest.mark.parametrize("name", ["LANGFUSE_BASE_URL", "LANGFUSE_HOST"])
def test_both_names_for_the_langfuse_address(monkeypatch, name):
    for other in ("LANGFUSE_BASE_URL", "LANGFUSE_HOST"):
        monkeypatch.delenv(other)
    assert make_settings().langfuse_base_url == ""
    monkeypatch.setenv(name, "https://langfuse.test")
    assert make_settings().langfuse_base_url == "https://langfuse.test"


def test_search_settings(monkeypatch):
    monkeypatch.delenv("SEARCH_METHOD", raising=False)
    monkeypatch.delenv("TOP_K", raising=False)
    defaults = make_settings()
    assert (defaults.search_method, defaults.top_k) == ("vector", 10)

    monkeypatch.setenv("SEARCH_METHOD", "hybrid")
    monkeypatch.setenv("TOP_K", "5")
    changed = make_settings()
    assert (changed.search_method, changed.top_k) == ("hybrid", 5)

    for bad in ({"search_method": "typo"}, {"top_k": 0}):
        with pytest.raises(ValidationError):
            make_settings(**bad)


def test_settings_error_does_not_show_keys(monkeypatch):
    for name in Settings.model_fields:
        monkeypatch.delenv(name.upper(), raising=False)

    with pytest.raises(ValidationError) as error:
        Settings(groq_api_key=GROQ_KEY)

    assert "database_url" in str(error.value)
    assert GROQ_KEY not in str(error.value)
