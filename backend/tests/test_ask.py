"""Tests for question answering.

llm.embed and llm.chat are mocked. The search runs for real, in the test database.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from app import llm
from app.main import app
from app.retrieval import answer
from app.retrieval.search import SearchResult, vector_search

QUESTION = "How does it load settings?"


@pytest.fixture(autouse=True)
def embed(monkeypatch):
    mock = MagicMock(return_value=[[1.0] + [0.0] * 767])
    monkeypatch.setattr(llm, "embed", mock)
    return mock


@pytest.fixture(autouse=True)
def chat(monkeypatch):
    mock = MagicMock(return_value="It reads the environment [app/a.py:1-2].")
    monkeypatch.setattr(llm, "chat", mock)
    return mock


@pytest.fixture
def repo_id(add_repo):
    return add_repo(
        chunks=[
            ("app/b.py", "far", 5, 6, "def far():\n    return 'far'", 0.1),
            ("app/a.py", "near", 1, 2, "def near():\n    return 'near'", 9.0),
        ]
    )


@pytest.fixture(autouse=True)
def settings(monkeypatch):
    """The default search settings, whatever this computer's .env says."""
    fake = SimpleNamespace(search_method="vector", top_k=10, ask_model="ask-model")
    monkeypatch.setattr(answer, "get_settings", lambda: fake)
    return fake


def post_ask(repo_id, question=QUESTION):
    body = {"repo_id": repo_id, "question": question}
    return TestClient(app).post("/ask", json=body)


def result(code, start=1, end=None, path="app/a.py"):
    end = end or start + code.count("\n")
    return SearchResult(path, "name", start, end, code)


# vector search


def test_search_returns_closest_first(repo_id, embed):
    assert vector_search(repo_id, QUESTION, k=8) == [
        SearchResult("app/a.py", "near", 1, 2, "def near():\n    return 'near'"),
        SearchResult("app/b.py", "far", 5, 6, "def far():\n    return 'far'"),
    ]
    embed.assert_called_once_with([QUESTION])


def test_search_returns_the_best_8_from_this_repo_only(add_repo):
    chunks = [("a.py", f"f{n}", n, n, "pass", float(n)) for n in range(1, 11)]
    repo_id = add_repo("one", chunks=chunks)
    add_repo("two", chunks=[("other.py", "closest", 1, 1, "pass", 99.0)])

    names = [found.symbol_name for found in vector_search(repo_id, QUESTION, k=8)]

    assert names == [f"f{n}" for n in range(10, 2, -1)]


# POST /ask


def test_ask_returns_the_answer_and_sources(repo_id):
    response = post_ask(repo_id)

    assert response.status_code == 200
    assert response.json() == {
        "answer": "It reads the environment [app/a.py:1-2].",
        "sources": [
            {
                "file_path": "app/a.py",
                "symbol_name": "near",
                "start_line": 1,
                "end_line": 2,
                "code": "def near():\n    return 'near'",
                "cited": True,
            },
            {
                "file_path": "app/b.py",
                "symbol_name": "far",
                "start_line": 5,
                "end_line": 6,
                "code": "def far():\n    return 'far'",
                "cited": False,
            },
        ],
        "cached": False,
    }


def source_names(response):
    return [source["symbol_name"] for source in response.json()["sources"]]


def test_search_method_setting(repo_id, settings):
    # "far" is last by meaning, but the only chunk that matches the word.
    assert source_names(post_ask(repo_id, "far")) == ["near", "far"]

    settings.search_method = "hybrid"
    assert source_names(post_ask(repo_id, "far")) == ["far", "near"]


@pytest.mark.parametrize("method", ["vector", "hybrid"])
def test_top_k_setting(repo_id, settings, method):
    settings.search_method = method
    settings.top_k = 1

    assert len(source_names(post_ask(repo_id))) == 1


def test_prompt_contains_the_rules_chunks_and_question(repo_id, chat):
    post_ask(repo_id)

    [[system, user]] = chat.call_args.args
    assert system["role"] == "system"
    assert "Answer ONLY from the chunks" in system["content"]
    assert "I couldn't find this in the code" in system["content"]
    assert user == {
        "role": "user",
        "content": """<chunk label="app/a.py:1-2" symbol="near">
def near():
    return 'near'
</chunk>

<chunk label="app/b.py:5-6" symbol="far">
def far():
    return 'far'
</chunk>

Question: How does it load settings?""",
    }


def test_repo_without_chunks_is_not_sent_to_the_chat_model(add_repo, chat):
    response = post_ask(add_repo())

    assert response.json() == {
        "answer": "I couldn't find this in the code",
        "sources": [],
        "cached": False,
    }
    chat.assert_not_called()


def test_unknown_repo(conn, embed):
    response = post_ask(12345)

    assert response.status_code == 404
    embed.assert_not_called()


@pytest.mark.parametrize("status", ["ingesting", "failed"])
def test_repo_that_is_not_ready(add_repo, embed, status):
    response = post_ask(add_repo(status=status))

    assert response.status_code == 409
    assert status in response.json()["detail"]
    embed.assert_not_called()


def test_llm_error(repo_id, chat):
    chat.side_effect = llm.LLMError("quota used up")

    response = post_ask(repo_id)

    assert response.status_code == 502
    assert response.json()["detail"] == "Answering failed: quota used up"


def test_empty_answer_is_an_error(repo_id, chat):
    chat.return_value = ""

    assert post_ask(repo_id).status_code == 502


@pytest.mark.parametrize("question", ["", "   ", "x" * 2001])
def test_bad_question(question):
    assert post_ask(1, question).status_code == 422


# fitting chunks into the prompt


def test_chunks_that_fit_are_unchanged():
    chunks = [result("a = 1"), result("b = 2")]
    assert answer.fit_chunks(chunks) == chunks


def test_chunk_that_does_not_fit_is_cut_at_a_line_end(monkeypatch):
    monkeypatch.setattr(answer, "MAX_CODE_CHARS", 20)
    first = result("a = 1", start=1)
    second = result("line_10\nline_11\nline_12", start=10)
    third = result("x = 'too long for what is left'", start=20)

    # 15 characters are left for the second chunk: exactly two of its lines.
    assert answer.fit_chunks([first, second, third]) == [
        first,
        result("line_10\nline_11", start=10, end=11),
    ]


def test_cutting_a_chunk_with_left_out_lines_keeps_its_range(monkeypatch):
    monkeypatch.setattr(answer, "MAX_CODE_CHARS", 15)
    outline = result("class A:\n    def f(self):\n        ...", start=1, end=50)

    [cut] = answer.fit_chunks([outline])

    assert (cut.code, cut.start_line, cut.end_line) == ("class A:", 1, 50)


# matching citations


def cited_labels(chunks, text):
    return sorted(chunk.label for chunk in answer.find_cited(chunks, text))


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Yes [app/a.py:1-2].", True),
        ("Yes [app/b.py:5-6, app/a.py:1-2]", True),
        ("Yes 【app/a.py:1\u20112】", True),
        ("Yes [app/a.py:1-23]", False),
        ("Yes [backend/app/a.py:1-2]", False),
        ("Yes [app/a.py]", False),
    ],
)
def test_exact_citations(text, expected):
    chunk = result("a\nb")
    assert answer.has_exact_label(chunk, text) is expected
    assert cited_labels([chunk], text) == (["app/a.py:1-2"] if expected else [])


SIGNER = "src/itsdangerous/signer.py"
CHUNKS = [
    SearchResult(SIGNER, "Signer", 76, 266, "class Signer: ..."),
    SearchResult(SIGNER, "Signer.secret_key", 175, 180, "def secret_key(self): ..."),
    SearchResult(SIGNER, "Signer.derive_key", 182, 213, "def derive_key(self): ..."),
    SearchResult(SIGNER, "Signer.verify_signature", 227, 242, "def verify_signature..."),
    SearchResult("src/itsdangerous/timed.py", "TimedSerializer.loads", 185, 220, "def loads"),
]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # Real answers from the eval
        ("[itsdangerous/signer.py:182-213]", [f"{SIGNER}:182-213"]),
        (
            "[Signer.verify_signature:227-242] [Signer.secret_key:175-180]",
            [f"{SIGNER}:175-180", f"{SIGNER}:227-242"],
        ),
        (
            "[TimedSerializer.loads, lines 200\u2011205]",
            ["src/itsdangerous/timed.py:185-220"],
        ),
        # Other ways to write the same
        ("\u3010signer.py:182-213\u3011", [f"{SIGNER}:182-213"]),
        ("[Signer.derive_key line 190]", [f"{SIGNER}:182-213"]),
        ("[`Signer.derive_key:182-213`]", [f"{SIGNER}:182-213"]),
        # Also inside the class, but the method is the better match
        (f"[{SIGNER}:230-235]", [f"{SIGNER}:227-242"]),
        # Only the class has all of these lines
        (f"[{SIGNER}:180-230]", [f"{SIGNER}:76-266"]),
    ],
)
def test_near_misses_are_accepted(text, expected):
    assert cited_labels(CHUNKS, f"It is so. {text}") == expected
    assert not any(answer.has_exact_label(chunk, text) for chunk in CHUNKS)


@pytest.mark.parametrize(
    "text",
    [
        "Signer.derive_key:182-213",  # Not in brackets
        "[Signer.derive_key]",  # No lines
        "[Signer.derive_key:182-300]",  # More lines than any chunk has
        "[Signer.derive_key:213-182]",
        "[derive_key:182-213]",  # Could be a method of any class
        "[other/signer.py:182-213]",
        "[igner.py:182-213]",
        "[Signer.sign:222-225]",  # Real code, but it was not sent to the model
        "[182-213]",
        "x[182:213]",
    ],
)
def test_unclear_citations_are_refused(text):
    assert cited_labels(CHUNKS, text) == []


@pytest.mark.parametrize("lines", ["1-2", "1-1"])
def test_a_citation_that_fits_two_files_is_refused(lines):
    chunks = [result("a\nb", path="one/a.py"), result("a\nb", path="two/a.py")]
    assert cited_labels(chunks, f"[a.py:{lines}]") == []
    assert cited_labels(chunks, f"[one/a.py:{lines}]") == ["one/a.py:1-2"]


def test_ask_marks_a_near_miss_as_cited(repo_id, chat):
    chat.return_value = "It reads the environment [near, lines 1-2]."
    cited = {s["symbol_name"]: s["cited"] for s in post_ask(repo_id).json()["sources"]}
    assert cited == {"near": True, "far": False}
