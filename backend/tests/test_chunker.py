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
        ("User.__init__", "function", 19, 20),
        ("User.label", "function", 22, 29),
        ("User.short", "function", 31, 31),
        ("main", "function", 36, 37),
    ]
    assert {c.file_path for c in chunks.values()} == {"pkg/sample.py"}


def test_function_code_is_the_exact_lines_with_decorators(chunks):
    lines = SAMPLE.read_text().split("\n")
    for chunk in chunks.values():
        if chunk.symbol_type == "function":
            assert chunk.code.split("\n") == lines[chunk.start_line - 1 : chunk.end_line]
    assert chunks["load"].code.startswith("@cache\ndef load(name):")


def test_class_keeps_signatures_but_not_method_bodies(chunks):
    assert chunks["User"].code == '''class User(dict):
    """A user."""

    role = "admin"

    def __init__(self, name):
        ...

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


def test_same_code_has_the_same_hash_wherever_it_is():
    [first] = chunk_source("def f():\n    return 1", "a.py")
    [moved] = chunk_source("\n\ndef f():\n    return 1", "b.py")
    [changed] = chunk_source("def f():\n    return 2", "a.py")

    assert moved.start_line == 3
    assert moved.content_hash == first.content_hash
    assert changed.content_hash != first.content_hash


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
