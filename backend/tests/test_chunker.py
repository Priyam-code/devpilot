"""Tests for the chunker, using tests/sample.py as input."""

from pathlib import Path

import pytest

from app.ingest.chunker import chunk_file, chunk_source

SAMPLE = Path(__file__).parent / "sample.py"


@pytest.fixture
def chunks():
    return {chunk.symbol_name: chunk for chunk in chunk_file(SAMPLE, "pkg/sample.py")}


def test_names_types_and_line_numbers(chunks):
    found = [
        (c.symbol_name, c.symbol_type, c.start_line, c.end_line)
        for c in chunks.values()
    ]
    assert found == [
        ("<module>", "module", 1, 41),
        ("load", "function", 9, 11),
        ("User", "class", 14, 33),
        ("User.label", "function", 22, 29),
        ("main", "function", 36, 37),
    ]
    assert {c.file_path for c in chunks.values()} == {"pkg/sample.py"}


def test_function_code_is_the_exact_lines_with_decorators(chunks):
    lines = SAMPLE.read_text().split("\n")
    for chunk in chunks.values():
        if chunk.symbol_type == "function":
            assert chunk.code.split("\n") == lines[chunk.start_line - 1 : chunk.end_line]
    assert chunks["load"].code.startswith("@cache\ndef load(name):")


def test_class_keeps_tiny_methods_whole_and_cuts_the_others(chunks):
    assert chunks["User"].code == '''class User(dict):
    """A user."""

    role = "admin"

    def __init__(self, name):
        self.name = name

    @property
    def label(
        self,
    ):
        ...

    def short(self): return self.name[:LIMIT]

    active = True'''


def test_module_chunk_holds_only_loose_statements(chunks):
    assert chunks["<module>"].code == '''"""Sample input for the chunker tests. Line numbers matter, so edit with care."""
import os
from functools import cache
LIMIT = 10
if __name__ == "__main__":
    main()'''


def test_headers(chunks):
    assert chunks["User.label"].header == """File: pkg/sample.py
Function: User.label
Class: User
Signature: def label(self)"""
    assert chunks["User"].header == """File: pkg/sample.py
Class: User
Signature: class User(dict)
About: A user."""
    assert chunks["main"].header.endswith("Signature: async def main()")
    assert chunks["<module>"].header == """File: pkg/sample.py
Module: sample
About: Sample input for the chunker tests. Line numbers matter, so edit with care."""


def test_header_joins_split_lines_and_keeps_only_the_first_paragraph():
    [chunk] = chunk_source(
        '''def f(
    a: int,
    *,
    b: str = "x",
) -> dict[str, int]:
    """Do one
    thing.

    More details.
    """
''',
        "a.py",
    )
    assert chunk.header.split("\n")[2:] == [
        "Signature: def f(a: int, *, b: str='x') -> dict[str, int]",
        "About: Do one thing.",
    ]
    assert chunk.embed_text == f"{chunk.header}\n\n{chunk.code}"
    assert "Signature:" not in chunk.code


@pytest.mark.parametrize(
    ("method", "has_own_chunk"),
    [
        ("    def m(self):\n        a = 1\n        b = 2\n        return a", False),
        ("    def m(self):\n        a = 1\n        b = 2\n\n        return a", True),
        # Decorator lines count too.
        ("    @x\n    def m(self):\n        a = 1\n        b = 2\n        return a", True),
        ("    @overload\n    def m(\n        self,\n        a,\n    ): ...", False),
        ("    @t.overload\n    def m(\n        self,\n        a,\n    ): ...", False),
    ],
)
def test_tiny_methods_and_overloads_stay_in_the_class(method, has_own_chunk):
    source = f"class A:\n{method}"

    chunks = chunk_source(source, "a.py")

    assert [c.symbol_name for c in chunks] == ["A", "A.m"][: 1 + has_own_chunk]
    if not has_own_chunk:
        assert chunks[0].code == source  # Nothing is lost.


def test_tiny_top_level_functions_keep_their_own_chunk():
    [chunk] = chunk_source("def f(): return 1", "a.py")
    assert chunk.symbol_name == "f"


def test_hash_ignores_the_line_number_but_covers_the_header():
    [first] = chunk_source("def f():\n    return 1", "a.py")
    [moved] = chunk_source("\n\ndef f():\n    return 1", "a.py")
    [changed] = chunk_source("def f():\n    return 2", "a.py")
    [other_file] = chunk_source("def f():\n    return 1", "b.py")

    assert moved.start_line == 3
    assert moved.content_hash == first.content_hash
    assert changed.content_hash != first.content_hash
    assert other_file.content_hash != first.content_hash


def test_empty_file_has_no_chunks():
    assert chunk_source("", "empty.py") == []


@pytest.mark.parametrize(
    "content", [b"def broken(:\n", b"x = 1\0", b"name = '\xff'\n"]
)
def test_unparseable_file_is_skipped_and_logged(tmp_path, caplog, content):
    path = tmp_path / "bad.py"
    path.write_bytes(content)

    assert chunk_file(path, "pkg/bad.py") is None
    assert "Skipped pkg/bad.py" in caplog.text
