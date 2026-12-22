"""Tests for ingestion.

llm.embed and the git clone are mocked. The SQL runs for real, in a separate
devpilot_test database that is emptied before each test (see conftest.py).
"""

import subprocess
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from app.ingest import ingest
from app.main import app

URL = "https://github.com/ada/demo"
FILES = {
    "app.py": "import os\n\ndef one():\n    return 1\n",
    "pkg/tools.py": "def two():\n    return 2\n",
}


@pytest.fixture
def embed(monkeypatch):
    mock = MagicMock(side_effect=lambda texts: [[float(len(t))] * 768 for t in texts])
    monkeypatch.setattr(ingest.llm, "embed", mock)
    return mock


@pytest.fixture
def repo_files(conn, embed, monkeypatch, tmp_path):
    """The files the fake clone writes. Tests edit this dict to change the repo."""
    files = dict(FILES)

    def fake_clone(git_url, folder):
        ingest.shutil.rmtree(folder, ignore_errors=True)
        for name, content in files.items():
            path = folder / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content)

    monkeypatch.setattr(ingest, "REPOS_DIR", tmp_path)
    monkeypatch.setattr(ingest, "clone_repo", fake_clone)
    return files


def counts(result):
    return (result.files, result.chunks, result.embedded, result.skipped)


def saved_chunks(conn):
    return conn.execute(
        "SELECT file_path, symbol_name, start_line, end_line FROM code_chunks "
        "ORDER BY file_path, start_line"
    ).fetchall()


def repo_status(conn):
    return conn.execute("SELECT name, status FROM repos").fetchall()


def test_first_run_embeds_and_saves_everything(conn, embed, repo_files):
    result = ingest.ingest_repo(URL)

    assert counts(result) == (2, 3, 3, 0)
    assert repo_status(conn) == [("demo", "ready")]
    assert saved_chunks(conn) == [
        ("app.py", "<module>", 1, 1),
        ("app.py", "one", 3, 4),
        ("pkg/tools.py", "two", 1, 2),
    ]
    # Each row has the vector made from its own header and code.
    rows = conn.execute("SELECT code, embedding::text FROM code_chunks").fetchall()
    [texts] = embed.call_args.args
    for code, vector in rows:
        [text] = [text for text in texts if text.endswith(f"\n\n{code}")]
        assert text.startswith("File: ")
        assert vector.startswith(f"[{len(text)},")
        assert vector.count(",") == 767


def test_second_run_embeds_nothing(conn, embed, repo_files):
    first = ingest.ingest_repo(URL)
    before = saved_chunks(conn)
    embed.reset_mock()

    # The same repo, written differently.
    second = ingest.ingest_repo(f"{URL}.git/")

    assert second.repo_id == first.repo_id
    assert counts(second) == (2, 3, 0, 3)
    embed.assert_not_called()
    assert saved_chunks(conn) == before


def test_rerun_updates_moved_changed_and_deleted_code(conn, embed, repo_files):
    ingest.ingest_repo(URL)
    embed.reset_mock()
    repo_files["app.py"] = "import os\n\n\n\ndef one():\n    return 1\n"  # moved
    repo_files["pkg/new.py"] = "def three():\n    return 3\n"
    del repo_files["pkg/tools.py"]

    assert counts(ingest.ingest_repo(URL)) == (2, 3, 1, 2)

    embed.assert_called_once()
    [[text]] = embed.call_args.args
    assert text.endswith("def three():\n    return 3")
    assert saved_chunks(conn) == [
        ("app.py", "<module>", 1, 1),
        ("app.py", "one", 5, 6),
        ("pkg/new.py", "three", 1, 2),
    ]


def test_identical_code_is_embedded_once_but_saved_twice(conn, embed, repo_files):
    repo_files["pkg/tools.py"] *= 2

    assert counts(ingest.ingest_repo(URL)) == (2, 4, 3, 1)

    lines = [row[2:] for row in saved_chunks(conn) if row[1] == "two"]
    assert lines == [(1, 2), (3, 4)]


def test_failure_keeps_finished_batches(conn, embed, repo_files):
    repo_files.clear()
    repo_files["many.py"] = "\n".join(f"def f{n}(): pass" for n in range(120))
    vectors = [[1.0] * 768] * 50
    embed.side_effect = [vectors, ingest.llm.LLMError("quota used up")]

    with pytest.raises(ingest.llm.LLMError):
        ingest.ingest_repo(URL)

    assert repo_status(conn) == [("demo", "failed")]
    assert len(saved_chunks(conn)) == 50

    embed.side_effect = lambda texts: [[1.0] * 768 for _ in texts]
    assert counts(ingest.ingest_repo(URL)) == (1, 120, 70, 50)
    assert repo_status(conn) == [("demo", "ready")]
    assert len(saved_chunks(conn)) == 120


def test_long_chunk_is_saved_whole_but_embedded_in_part(conn, embed, repo_files):
    repo_files.clear()
    repo_files["long.py"] = f"DATA = '{'x' * 10_000}'"

    ingest.ingest_repo(URL)

    [[text]] = [call.args[0] for call in embed.call_args_list]
    assert len(text) == ingest.MAX_EMBED_CHARS
    [saved] = conn.execute("SELECT code FROM code_chunks").fetchone()
    assert saved == repo_files["long.py"]


def test_a_repo_cannot_be_ingested_twice_at_once(conn, embed, repo_files):
    repo_id = ingest.ingest_repo(URL).repo_id
    conn.execute("SELECT pg_advisory_lock(%s)", [repo_id])

    with pytest.raises(ingest.RepoBusy):
        ingest.ingest_repo(URL)

    assert repo_status(conn) == [("demo", "ready")]


def test_find_python_files_skips_folders_and_symlinks(tmp_path):
    names = ["b.py", "a.py", "pkg/c.py", "notes.txt"]
    skipped = ["tests/t.py", "pkg/tests/t.py", "venv/v.py", ".venv/v.py", ".git/g.py"]
    for name in names + skipped:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    (tmp_path / "link.py").symlink_to(tmp_path / "notes.txt")

    found = ingest.find_python_files(tmp_path)

    assert [p.relative_to(tmp_path).as_posix() for p in found] == [
        "a.py",
        "b.py",
        "pkg/c.py",
    ]


@pytest.mark.parametrize(
    "bad_url",
    [
        "",
        "http://github.com/a/b",
        "file:///etc",
        "ext::sh -c whoami",
        "--upload-pack=whoami",
        "https://user:token@github.com/a/b",
        "https://github.com",
        "https://github.com/a/b?x=1",
        "https://[broken",
    ],
)
def test_bad_git_urls_are_rejected(bad_url):
    with pytest.raises(ingest.InvalidGitUrl):
        ingest.clean_git_url(bad_url)


def test_clone_is_shallow_and_replaces_the_old_clone(tmp_path, monkeypatch):
    run = MagicMock()
    monkeypatch.setattr(ingest.subprocess, "run", run)
    folder = tmp_path / "1"
    folder.mkdir()
    (folder / "old.py").touch()

    ingest.clone_repo(URL, folder)

    assert not folder.exists()
    assert run.call_args.args[0] == [
        "git", "clone", "--depth", "1", "--", URL, str(folder)
    ]


def test_clone_failure_reports_what_git_said(tmp_path, monkeypatch):
    error = subprocess.CalledProcessError(128, "git", stderr="repo not found\n")
    monkeypatch.setattr(ingest.subprocess, "run", MagicMock(side_effect=error))

    with pytest.raises(ingest.CloneError, match="repo not found"):
        ingest.clone_repo(URL, tmp_path / "1")


# POST /repos


def test_post_repos_returns_counts(conn, repo_files):
    response = TestClient(app).post("/repos", json={"git_url": URL})

    [repo_id] = conn.execute("SELECT id FROM repos").fetchone()
    assert response.status_code == 200
    assert response.json() == {
        "repo_id": repo_id,
        "files": 2,
        "chunks": 3,
        "embedded": 3,
        "skipped": 0,
    }


@pytest.mark.parametrize(
    ("error", "status"),
    [
        (ingest.InvalidGitUrl("bad url"), 400),
        (ingest.CloneError("not found"), 400),
        (ingest.RepoBusy("busy"), 409),
        (ingest.llm.LLMError("quota used up"), 502),
    ],
)
def test_post_repos_errors(monkeypatch, error, status):
    monkeypatch.setattr("app.main.ingest_repo", MagicMock(side_effect=error))

    response = TestClient(app).post("/repos", json={"git_url": URL})

    assert response.status_code == status
    assert str(error) in response.json()["detail"]
