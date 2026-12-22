"""Tests for keyword search, hybrid search and merging. llm.embed is mocked."""

from unittest.mock import MagicMock

import pytest

from app import llm
from app.retrieval.search import (
    SearchResult,
    hybrid_search,
    keyword_search,
    merge_rankings,
)


def names(chunks):
    return [chunk.symbol_name for chunk in chunks]


# merging with RRF, using fake ranked lists


def ranking(text):
    """ranking("a b") is a list with chunk a 1st and chunk b 2nd."""
    return [SearchResult("a.py", name, 1, 2, "") for name in text.split()]


@pytest.mark.parametrize(
    ("first", "second", "expected"),
    [
        # b is 2nd in both lists, which beats being 1st in only one.
        ("a b", "c b", "b a c"),
        # Both have two places, and a's are higher: 1st + 3rd against 2nd + 4th.
        ("a b x y", "z w a b", "a b z w x y"),
        # Equal points: the first list's chunk goes first.
        ("a", "b", "a b"),
        # One empty list changes nothing.
        ("a b c", "", "a b c"),
        ("", "a b c", "a b c"),
        ("", "", ""),
    ],
)
def test_merge_rankings(first, second, expected):
    merged = merge_rankings([ranking(first), ranking(second)])
    assert names(merged) == expected.split()


def test_same_name_in_different_places_is_not_merged():
    here = SearchResult("a.py", "f", 1, 2, "")
    there = SearchResult("b.py", "f", 1, 2, "")
    assert merge_rankings([[here], [there]]) == [here, there]


# splitting names into words


@pytest.mark.parametrize(
    ("text", "words"),
    [
        (
            "URLSafeTimedSerializer",
            {"urlsafetimedserializer", "url", "safe", "timed", "serializer"},
        ),
        ("sign_value", {"sign", "value"}),
        ("src/url_safe.py", {"src", "url", "safe", "py"}),
        ("__init__", {"init"}),
        ("sha256Hash", {"sha256hash", "sha256", "hash"}),
    ],
)
def test_names_are_split_into_words(conn, text, words):
    [found] = conn.execute(
        "SELECT tsvector_to_array(to_tsvector('simple', split_identifiers(%s)))",
        [text],
    ).fetchone()
    assert set(found) == words


# keyword search


@pytest.fixture
def repo_id(add_repo):
    return add_repo(
        chunks=[
            ("app/a.py", "TokenSigner", 1, 2, "class TokenSigner: ...", 9.0),
            ("app/b.py", "load_user", 1, 2, "def load_user(): ...", 5.0),
            ("app/c.py", "expire", 1, 2, "def expire(token): ...", 0.1),
        ]
    )


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("What does TokenSigner do?", ["TokenSigner", "expire"]),
        ("Where is the signer? How is it?", ["TokenSigner"]),
        ("How do I load a user?", ["load_user"]),
        ("What is in b.py?", ["load_user", "TokenSigner", "expire"]),
        # Different forms of the same word match.
        ("Loading users", ["load_user"]),
        ("Has it expired?", ["expire"]),
        ("How does it do that?", []),
        ("'; DROP TABLE repos; -- & | ! ( :*", []),
        ("", []),
    ],
)
def test_keyword_search(repo_id, question, expected):
    assert names(keyword_search(repo_id, question, k=8)) == expected


def test_keyword_search_stays_in_the_repo_and_respects_k(add_repo, repo_id):
    add_repo("other", chunks=[("a.py", "user_token", 1, 1, "token user", 1.0)])

    assert set(names(keyword_search(repo_id, "token user", k=8))) == {
        "TokenSigner",
        "load_user",
        "expire",
    }
    assert len(keyword_search(repo_id, "token user", k=2)) == 2


# hybrid search


def test_hybrid_search_combines_both(repo_id, monkeypatch):
    vector = [[1.0] + [0.0] * 767]
    monkeypatch.setattr(llm, "embed", MagicMock(return_value=vector))

    # By meaning "expire" is last, but it's the only chunk with that word.
    assert names(hybrid_search(repo_id, "expire", k=8)) == [
        "expire",
        "TokenSigner",
        "load_user",
    ]
    assert names(hybrid_search(repo_id, "expire", k=1)) == ["expire"]
