"""Tests for the web page and the repo list it shows."""

import json
import re

import pytest
from fastapi.testclient import TestClient

from app import demo
from app.agents.investigate import InvestigationResult
from app.main import WEB_FOLDER, app
from pydantic import TypeAdapter

client = TestClient(app)

PAGE = (WEB_FOLDER / "index.html").read_text("utf-8")
STYLE = (WEB_FOLDER / "style.css").read_text("utf-8")
SCRIPT = (WEB_FOLDER / "app.js").read_text("utf-8")


def test_the_main_link_shows_the_page():
    response = client.get("/")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert "<title>DevPilot</title>" in response.text


@pytest.mark.parametrize("path", ["/", "/web/app.js", "/web/style.css"])
def test_the_page_only_runs_its_own_script(path):
    headers = client.get(path).headers
    rules = dict(r.strip().split(" ", 1) for r in headers["content-security-policy"].split(";"))
    assert rules["default-src"] == "'none'"
    assert rules["script-src"] == rules["connect-src"] == "'self'"
    assert rules["frame-ancestors"] == "'none'"
    assert headers["x-content-type-options"] == "nosniff"


def test_the_browser_blocks_nothing_the_page_needs():
    """Those rules also block scripts, styles and click handlers written in the HTML."""
    assert re.findall(r"<script[^>]*>", PAGE) == ['<script src="/web/app.js" defer>']
    assert not re.search(r"<style|\sstyle=|\son\w+=", PAGE)


def test_text_from_models_is_never_added_as_html():
    code = re.sub(r"//.*", "", SCRIPT)
    assert not re.search(r"innerHTML|outerHTML|insertAdjacentHTML|document\.write|\beval\(", code)


def test_every_file_and_drawing_the_page_uses_exists():
    for path in re.findall(r'(?:src|href)="(/web/[^"]+)"', PAGE):
        assert client.get(path).status_code == 200, path
    for path in re.findall(r'url\("(/web/[^"]+)"\)', STYLE):
        assert client.get(path).status_code == 200, path
    drawings = set(re.findall(r'<symbol id="d-(\w+)"', PAGE))
    assert set(re.findall(r'href="#d-(\w+)"', PAGE)) <= drawings
    assert set(re.findall(r'icon\("(\w+)"\)', SCRIPT)) <= drawings


def test_every_element_the_script_looks_up_exists():
    made_by_script = {"live-form"}
    used = set(re.findall(r'\$\("([\w-]+)"\)', SCRIPT)) - made_by_script
    assert used <= set(re.findall(r'\sid="([\w-]+)"', PAGE))


@pytest.mark.parametrize("path", ["/web/../main.py", "/web/%2e%2e/config.py", "/web/", "/web/no.js"])
def test_other_files_are_not_served(path):
    assert client.get(path).status_code == 404


def test_the_recorded_run_has_the_shape_of_a_real_one():
    run = json.loads((WEB_FOLDER / "recorded_run.json").read_text("utf-8"))
    TypeAdapter(InvestigationResult).validate_python({"report_md": "", **run})
    assert run["steps"] and run["bug_report"]
    assert run["report"]["fix_test"]["all_passed"]


def test_repos_are_listed_with_their_size(conn):
    add = "INSERT INTO repos (git_url, name, status) VALUES (%s, %s, %s) RETURNING id"
    [ready] = conn.execute(add, ["https://github.com/ada/demo", "demo", "ready"]).fetchone()
    [failed] = conn.execute(add, ["https://github.com/ada/no", "no", "failed"]).fetchone()
    for number, file in enumerate(["a.py", "a.py", "b.py"]):
        conn.execute(
            "INSERT INTO code_chunks (repo_id, file_path, symbol_name, symbol_type, "
            "start_line, end_line, code, content_hash, embedding) "
            "VALUES (%s, %s, 'f', 'function', %s, %s, 'x', %s, %s::vector)",
            [ready, file, number + 1, number + 1, f"h{number}", str([1.0] + [0.0] * 767)],
        )
    conn.commit()

    data = client.get("/repos").json()

    assert data["demo"] is False
    assert [(r["id"], r["name"], r["status"], r["files"], r["chunks"]) for r in data["repos"]] == [
        (ready, "demo", "ready", 2, 3),
        (failed, "no", "failed", 0, 0),
    ]


def test_the_page_knows_it_is_the_demo(conn, monkeypatch):
    monkeypatch.setattr(demo, "is_on", lambda: True)
    assert client.get("/repos").json()["demo"] is True
