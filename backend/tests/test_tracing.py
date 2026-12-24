"""Tests for tracing. A small web server on this machine plays the part of Langfuse."""

import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from fakes import KEY, error, says
from fastapi.testclient import TestClient
from openai import RateLimitError
from pydantic import SecretStr

from app import llm, tracing
from app.main import app
from app.retrieval import answer, search

VECTOR = 200, {
    "object": "list",
    "model": "embed-model",
    "data": [{"object": "embedding", "index": 0, "embedding": [1.0] + [0.0] * 767}],
    "usage": {"prompt_tokens": 7, "total_tokens": 7},
}


@pytest.fixture
def models(monkeypatch, groq):
    """The groq server also plays the part of Gemini."""
    fake = SimpleNamespace(
        groq_api_key=SecretStr(KEY),
        groq_base_url=groq.url,
        chat_model="lead-model",
        gemini_api_key=SecretStr("fake-gemini-key"),
        gemini_base_url=groq.url,
        embed_model="embed-model",
        search_method="vector",
        top_k=5,
    )
    for module in (llm, answer, search):
        monkeypatch.setattr(module, "get_settings", lambda: fake)
    monkeypatch.setattr(llm.time, "sleep", MagicMock())
    llm._groq_client.cache_clear()
    llm._gemini_client.cache_clear()
    yield groq
    llm._groq_client.cache_clear()
    llm._gemini_client.cache_clear()


# turned off


def test_tracing_is_off_in_tests():
    tracing._client.cache_clear()
    assert tracing._client() is None


@pytest.mark.parametrize("missing", ["public_key", "secret_key", "base_url"])
def test_a_missing_setting_turns_it_off(monkeypatch, caplog, missing):
    values = {
        "langfuse_public_key": SecretStr("pk-lf-fake"),
        "langfuse_secret_key": SecretStr("sk-lf-fake"),
        "langfuse_base_url": "http://127.0.0.1:9",
    }
    blank = "" if missing == "base_url" else SecretStr("")
    settings = SimpleNamespace(**values | {f"langfuse_{missing}": blank})
    monkeypatch.setattr(tracing, "get_settings", lambda: settings)
    tracing._client.cache_clear()
    not_needed = MagicMock()

    with tracing.trace("/ask", "ada/demo", ["chat_model"], input=not_needed) as step:
        step.update(output=not_needed)
    tracing.flush()

    not_needed.assert_not_called()
    assert caplog.text == ""
    tracing._client.cache_clear()


# problems never reach the app


def test_a_broken_langfuse_does_not_break_the_app(monkeypatch, caplog):
    broken = MagicMock()
    broken.start_as_current_observation.side_effect = RuntimeError("secret text")
    broken.flush.side_effect = RuntimeError("secret text")
    monkeypatch.setattr(tracing, "_client", lambda: broken)

    with tracing.span("step") as step:
        step.update(output="fine")
    tracing.flush()

    assert "Tracing problem: RuntimeError" in caplog.text
    assert "secret text" not in caplog.text


def test_a_value_that_cannot_be_read_does_not_break_the_app(langfuse):
    def bad():
        raise KeyError("oops")

    with tracing.span("step") as step:
        step.update(output=bad)

    assert langfuse.tree == ["step"]


def test_the_app_still_gets_its_own_error(langfuse):
    with pytest.raises(ValueError, match=KEY), tracing.span("step"):
        raise ValueError(f"bad key {KEY}")

    [step] = langfuse.spans
    assert step.data["observation.status_message"] == "ValueError: bad key [secret removed]"
    assert KEY not in langfuse.text
    # Langfuse would add this itself if it saw the exception.
    assert "Traceback" not in langfuse.text


# model calls


def test_chat_call(models, langfuse):
    models.replies = [says("hello")]

    assert llm.chat([{"role": "user", "content": f"hi {KEY}"}]) == "hello"

    [call] = langfuse.spans
    data = call.data
    assert (call.name, data["observation.type"]) == ("chat", "generation")
    assert data["observation.model.name"] == "lead-model"
    assert data["observation.output"] == "hello"
    assert json.loads(data["observation.input"]) == [
        {"role": "user", "content": "hi [secret removed]"}
    ]
    assert json.loads(data["observation.usage_details"]) == {
        "input": 100,
        "output": 20,
        "total": 120,
    }


def test_embed_call(models, langfuse):
    models.replies = [VECTOR]

    llm.embed(["some code"])

    [call] = langfuse.spans
    assert (call.name, call.data["observation.type"]) == ("embed", "embedding")
    assert call.data["observation.model.name"] == "embed-model"
    assert call.data["observation.output"] == "1 vectors"
    usage = json.loads(call.data["observation.usage_details"])
    assert usage == {"input": 7, "total": 7}


def test_failed_call(models, langfuse):
    models.replies = [error(429, "rate_limit_exceeded")]

    with pytest.raises(RateLimitError):
        llm.embed(["some code"])

    [call] = langfuse.spans
    assert call.data["observation.level"] == "ERROR"
    assert "RateLimitError" in call.data["observation.status_message"]
    assert KEY not in langfuse.text


# a whole /ask request


def ask(repo_id):
    client = TestClient(app, raise_server_exceptions=False)
    return client.post("/ask", json={"repo_id": repo_id, "question": "What is load?"})


def test_ask(add_repo, models, langfuse):
    repo_id = add_repo(chunks=[("app/a.py", "load", 1, 2, "def load():\n    pass", 9.0)])
    models.replies = [VECTOR, says("It loads. [app/a.py:1-2]")]

    assert ask(repo_id).status_code == 200

    assert langfuse.tree == ["/ask", "  search", "    embed", "  chat"]
    assert len({span.trace for span in langfuse.spans}) == 1
    root, found = langfuse.spans[0].data, langfuse.spans[1].data
    assert root["trace.name"] == "/ask"
    assert root["trace.tags"] == ["endpoint:/ask", "repo:ada/demo", "model:lead-model"]
    assert root["observation.input"] == "What is load?"
    assert root["observation.output"] == "It loads. [app/a.py:1-2]"
    assert json.loads(found["observation.output"]) == ["app/a.py:1-2"]
    # Every step has the tags, so filtering finds the steps too.
    assert all(span.data["trace.tags"] == root["trace.tags"] for span in langfuse.spans)


def test_two_requests_are_two_traces(add_repo, models, langfuse):
    repo_id = add_repo(chunks=[("app/a.py", "load", 1, 2, "def load():\n    pass", 9.0)])
    models.replies = [VECTOR, says("One"), says("Two")]

    ask(repo_id)
    ask(repo_id)

    assert langfuse.tree.count("/ask") == 2
    assert len({span.trace for span in langfuse.spans}) == 2
