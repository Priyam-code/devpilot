"""Tests for the approval queue.

The write server and its checks run for real, inside this process. Only GitHub
itself is faked.
"""

import time
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from types import SimpleNamespace

import httpx2
import pytest
from fastapi.testclient import TestClient
from mcp import Client
from pydantic import SecretStr

from app import approvals, main
from app.agents.runs import Step
from app.agents.triage import Triage, TriageFailed, TriageResult
from app.main import app
from github_mcp import write
from github_mcp.write_server import mcp as write_mcp

REPO = "ada/playground"
TOKEN = "fake-write-token"
RESULT = Triage(
    label="bug",
    relevant_files=["src/a.py", "src/b.py"],
    summary="It breaks.",
    reply="Thanks, you found a bug.",
    confidence="high",
)
COMMENT = """\
Thanks, you found a bug.

**Relevant files**
- `src/a.py`
- `src/b.py`

---
*Written by DevPilot, an AI assistant, and approved by a person.*"""

pytestmark = pytest.mark.usefixtures("conn")


@pytest.fixture(autouse=True)
def github(monkeypatch):
    """A fake GitHub that records writes. Set github.answer to change its reply."""
    fake = SimpleNamespace(answer=None, requests=[], started=[])

    def handle(request):
        fake.requests.append(request)
        time.sleep(0.05)  # Long enough for a second click to arrive.
        if isinstance(fake.answer, Exception):
            raise fake.answer
        if fake.answer:
            return fake.answer
        if request.url.path.endswith("/labels"):
            return httpx2.Response(200, json=[{"name": "bug"}])
        return httpx2.Response(201, json={"html_url": "https://github.test/c/1"})

    def start(server, **kwargs):
        fake.started.append(server)
        return Client(write_mcp)

    client = partial(httpx2.AsyncClient, transport=httpx2.MockTransport(handle))
    monkeypatch.setattr(write.httpx2, "AsyncClient", client)
    monkeypatch.setattr(approvals, "Client", start)
    settings = SimpleNamespace(
        github_write_token=SecretStr(TOKEN), write_allowed_repos=REPO
    )
    monkeypatch.setattr(approvals, "get_settings", lambda: settings)
    monkeypatch.setenv("GITHUB_WRITE_TOKEN", TOKEN)
    monkeypatch.setenv("WRITE_ALLOWED_REPOS", REPO)
    return fake


@pytest.fixture
def client():
    return TestClient(app, base_url="http://127.0.0.1:8000")


@pytest.fixture
def pending(conn):
    """Two pending actions: a label and a comment."""
    return approvals.propose(REPO, 7, RESULT, run_id=5)


def log(conn, action_id):
    return conn.execute(
        "SELECT event, details FROM audit_log WHERE action_id = %s ORDER BY id",
        [action_id],
    ).fetchall()


def statuses():
    return [action.status for action in approvals.list_actions()]


# proposing


def test_triage_only_proposes(client, conn, github, monkeypatch):
    done = TriageResult(5, RESULT, [Step(1, "answer", None, "{}")])
    monkeypatch.setattr(main, "triage", lambda repo, number: done)

    body = client.post("/triage", json={"repo": REPO, "issue_number": 7}).json()

    label, comment = body["actions"]
    assert (label["action"], label["details"]) == ("add_label", {"label": "bug"})
    assert (comment["action"], comment["details"]) == ("post_comment", {"text": COMMENT})
    for action in (label, comment):
        assert (action["repo"], action["issue_number"]) == (REPO, 7)
        assert action["reason"] == "It breaks. (confidence: high)"
        assert (action["status"], action["decided_at"]) == ("pending", None)
        assert log(conn, action["id"]) == [("proposed", "By triage run 5")]
    assert body["result"]["label"] == "bug" and body["steps"]
    assert github.started == github.requests == []


def test_failed_triage_proposes_nothing(client, monkeypatch):
    def fail(repo, number):
        raise TriageFailed("no quota", SimpleNamespace(id=5, steps=[]))

    monkeypatch.setattr(main, "triage", fail)
    response = client.post("/triage", json={"repo": REPO, "issue_number": 7})
    assert response.status_code == 502
    assert approvals.list_actions() == []


def test_newer_triage_replaces_pending_actions_of_that_issue(client, conn, pending):
    other = approvals.propose(REPO, 8, RESULT, run_id=6)
    approvals.approve(pending[0].id)

    approvals.propose("Ada/Playground", 7, RESULT, run_id=9)

    assert statuses() == ["done", "rejected", "pending", "pending", "pending", "pending"]
    assert log(conn, pending[1].id)[-1] == ("rejected", "Replaced by triage run 9")
    assert client.post(f"/actions/{pending[1].id}/approve").status_code == 409
    assert [action.id for action in other] == [a.id for a in approvals.list_actions()][2:4]


def test_comment_always_fits():
    long = RESULT.model_copy(
        update={"reply": "s" * 5_000, "relevant_files": ["f" * 90 + str(n) for n in range(50)]}
    )
    text = approvals.write_comment(long)
    assert len(text) == write.MAX_COMMENT_CHARS
    assert "sss...\n\n**Relevant files**" in text
    assert text.endswith(approvals.SIGNATURE)


def test_comment_without_files():
    text = approvals.write_comment(RESULT.model_copy(update={"relevant_files": []}))
    assert text == f"Thanks, you found a bug.\n\n---\n{approvals.SIGNATURE}"


def test_comment_uses_the_summary_if_there_is_no_reply():
    text = approvals.write_comment(RESULT.model_copy(update={"reply": " "}))
    assert text.startswith("It breaks.\n\n**Relevant files**")


def test_comment_does_not_notify_people():
    result = RESULT.model_copy(update={"reply": "@eve and @bob/team, 1 @ 2"})
    text = approvals.write_comment(result)
    assert text.startswith("@\u200beve and @\u200bbob/team, 1 @ 2")


# listing


def test_list_by_status(client, pending):
    approvals.reject(pending[0].id)

    def ids(query=""):
        return [action["id"] for action in client.get(f"/actions{query}").json()]

    assert ids() == [pending[0].id, pending[1].id]
    assert ids("?status=pending") == [pending[1].id]
    assert ids("?status=rejected") == [pending[0].id]
    assert ids("?status=done") == []
    assert client.get("/actions?status=typo").status_code == 422


# approving


def test_approve_runs_once(client, conn, github, pending):
    label, comment = pending

    response = client.post(f"/actions/{comment.id}/approve")

    assert response.status_code == 200
    body = response.json()
    assert body["action"]["status"] == "done"
    assert body["action"]["decided_at"]
    assert "https://github.test/c/1" in body["message"]
    [request] = github.requests
    assert request.url.path == f"/repos/{REPO}/issues/7/comments"
    assert request.headers["authorization"] == f"Bearer {TOKEN}"
    assert [event for event, _ in log(conn, comment.id)] == ["proposed", "approved", "done"]
    assert statuses() == ["pending", "done"]  # The label still waits.

    [server] = github.started
    assert server.args == ["-m", "github_mcp.write_server"]
    assert set(server.env) == {
        "GITHUB_WRITE_TOKEN",
        "WRITE_ALLOWED_REPOS",
        "DEPLOY_MODE",
        "PYTHONPATH",
    }


def test_what_you_approve_is_what_is_posted(client, github, pending):
    shown = client.get("/actions?status=pending").json()[1]["details"]["text"]
    client.post(f"/actions/{pending[1].id}/approve")
    assert httpx2.Response(200, content=github.requests[0].content).json() == {
        "body": shown
    }


def test_approving_twice_does_not_post_twice(client, conn, github, pending):
    url = f"/actions/{pending[1].id}/approve"
    assert client.post(url).status_code == 200

    again = client.post(url)

    assert again.status_code == 409
    assert "already decided. It is: done" in again.json()["detail"]
    assert len(github.requests) == 1
    assert len(log(conn, pending[1].id)) == 3


def test_approving_at_the_same_moment_posts_once(client, conn, github, pending):
    url = f"/actions/{pending[1].id}/approve"
    with ThreadPoolExecutor(8) as pool:
        codes = list(pool.map(lambda _: client.post(url).status_code, range(8)))
    assert sorted(codes) == [200] + [409] * 7
    assert len(github.requests) == 1
    assert [event for event, _ in log(conn, pending[1].id)] == [
        "proposed",
        "approved",
        "done",
    ]


@pytest.mark.parametrize(
    ("answer", "message"),
    [
        (httpx2.Response(403), "not allowed to write to this"),
        (httpx2.ReadTimeout("slow"), "may still have worked"),
    ],
)
def test_failed_action_is_not_run_again(client, conn, github, pending, answer, message):
    github.answer = answer
    url = f"/actions/{pending[0].id}/approve"

    body = client.post(url).json()

    assert body["action"]["status"] == "failed"
    assert message in body["message"]
    assert log(conn, pending[0].id)[-1] == ("failed", body["message"])
    assert client.post(url).status_code == 409
    assert len(github.requests) == 1


def test_crashed_write_tool_is_marked_failed(client, monkeypatch, pending):
    def crash(server, **kwargs):
        raise RuntimeError(f"broken {TOKEN}")

    monkeypatch.setattr(approvals, "Client", crash)
    body = client.post(f"/actions/{pending[0].id}/approve").json()
    assert body["action"]["status"] == "failed"
    assert "RuntimeError" in body["message"] and TOKEN not in body["message"]


def test_action_left_approved_by_a_crash_does_not_run(client, conn, github, pending):
    conn.execute("UPDATE proposed_actions SET status = 'approved'")
    assert client.post(f"/actions/{pending[0].id}/approve").status_code == 409
    assert client.post(f"/actions/{pending[0].id}/reject").status_code == 409
    assert github.requests == []


def test_repo_that_is_not_allowed_fails(client, github):
    [label, _] = approvals.propose("pallets/itsdangerous", 7, RESULT, run_id=5)
    body = client.post(f"/actions/{label.id}/approve").json()
    assert body["action"]["status"] == "failed"
    assert "not allowed" in body["message"]
    assert github.requests == []


# rejecting


def test_rejected_action_never_runs(client, conn, github, pending):
    action_id = pending[0].id

    body = client.post(f"/actions/{action_id}/reject").json()

    assert body["action"]["status"] == "rejected" and body["action"]["decided_at"]
    assert client.post(f"/actions/{action_id}/approve").status_code == 409
    assert client.post(f"/actions/{action_id}/reject").status_code == 409
    assert github.started == github.requests == []
    assert [event for event, _ in log(conn, action_id)] == ["proposed", "rejected"]


def test_unknown_action(client):
    assert client.post("/actions/999999/approve").status_code == 404
    assert client.post("/actions/999999/reject").status_code == 404


# other websites


@pytest.mark.parametrize(
    "headers",
    [
        {"origin": "https://evil.test"},
        {"origin": "null"},
        {"origin": "http://127.0.0.1:3000"},
        {"host": "evil.test:8000", "origin": "http://evil.test:8000"},
        {"host": "evil.test:8000"},
    ],
)
def test_other_websites_are_refused(client, github, pending, headers):
    for decision in ("approve", "reject"):
        url = f"/actions/{pending[0].id}/{decision}"
        assert client.post(url, headers=headers).status_code == 403
    assert client.get("/actions", headers=headers).status_code == 403
    assert statuses() == ["pending", "pending"]
    assert github.requests == []


@pytest.mark.parametrize("host", ["127.0.0.1:8000", "localhost:8000"])
def test_own_docs_page_is_allowed(client, pending, host):
    headers = {"host": host, "origin": f"http://{host}"}
    url = f"/actions/{pending[0].id}/approve"
    assert client.post(url, headers=headers).status_code == 200
