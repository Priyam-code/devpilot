"""Tests for demo mode: what is turned off, the API key and the limits."""

import os
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from fastapi import HTTPException
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient
from openai import OpenAIError
from pydantic import SecretStr, ValidationError

from app import approvals, demo, main
from app.agents.triage import IssueUnavailable, Triage, TriageFailed, TriageResult
from app.config import Settings
from app.main import app
from app.retrieval.answer import Answer, RepoNotFound
from github_mcp import write
from github_mcp.config import get_write_settings

KEY = "the-demo-key"

TRIAGE = Triage(
    label="bug", relevant_files=[], summary="It breaks.", reply="Thanks.", confidence="high"
)
TRIAGED = TriageResult(5, TRIAGE, [])

# What each route does in the demo. A new route has to be added here, so nobody can
# forget to decide. If a path has two methods with different rules, name the method.
ROUTES = {
    "/": "open",
    "/health": "open",
    "/health/llm": "off",
    "/usage": "key",
    "GET /repos": "open",
    "POST /repos": "off",
    "/ask": "key",
    "/triage": "key",
    "/investigate": "off",
    "/actions": "off",
    "/actions/{action_id}/approve": "off",
    "/actions/{action_id}/reject": "off",
}


@pytest.fixture
def settings(monkeypatch):
    fake = SimpleNamespace(
        deploy_mode="demo",
        demo_api_key=SecretStr(KEY),
        demo_hourly_requests=3,
        demo_daily_calls=20,
        visitor_ip_header="",
    )
    monkeypatch.setattr(demo, "get_settings", lambda: fake)
    return fake


@pytest.fixture(autouse=True)
def work(monkeypatch):
    """Replaces everything that would call a model, clone a repo or run code."""
    fake = SimpleNamespace(
        ask=MagicMock(return_value=Answer("It loads.", [])),
        triage=MagicMock(return_value=TRIAGED),
        investigate=MagicMock(),
        ingest_repo=MagicMock(),
        check_chat=MagicMock(return_value=None),
        check_subagent=MagicMock(return_value=None),
        check_embeddings=MagicMock(return_value=(768, None)),
    )
    for name, mock in vars(fake).items():
        monkeypatch.setattr(main, name, mock)
    return fake


def visit(method, path, key=KEY, ip="203.0.113.7", **options):
    if key is not None:
        options.setdefault("headers", {})["X-API-Key"] = key
    client = TestClient(
        app,
        base_url="http://127.0.0.1:8000",
        raise_server_exceptions=False,
        client=(ip, 50000),
    )
    return client.request(method, path.replace("{action_id}", "1"), **options)


def ask(**options):
    return visit("POST", "/ask", json={"repo_id": 1, "question": "Hi?"}, **options)


def triage(**options):
    body = {"repo": "ada/demo", "issue_number": 7}
    return visit("POST", "/triage", json=body, **options)


# what is turned off


def routes():
    found = [route for route in app.routes if isinstance(route, APIRoute)]
    pairs = [(method, route.path) for route in found for method in route.methods]
    used = {f"{m} {path}" if f"{m} {path}" in ROUTES else path for m, path in pairs}
    assert used == set(ROUTES)
    return pairs


def rule(method, path):
    return ROUTES.get(f"{method} {path}") or ROUTES[path]


def test_risky_routes_are_turned_off(settings, work):
    for method, path in routes():
        if rule(method, path) == "off":
            response = visit(method, path, json={})
            assert (response.status_code, response.json()["detail"]) == (
                403,
                demo.TURNED_OFF,
            ), path
    for mock in vars(work).values():
        mock.assert_not_called()


def test_local_mode_turns_nothing_off(settings, conn):
    settings.deploy_mode = "local"
    for method, path in routes():
        assert visit(method, path, json={}).status_code != 403, path


def test_triage_saves_no_proposals(settings, conn, monkeypatch):
    propose = MagicMock()
    monkeypatch.setattr(approvals, "propose", propose)

    response = triage()

    assert response.status_code == 200
    assert response.json()["actions"] == []
    propose.assert_not_called()


# the key


@pytest.mark.parametrize("key", [None, "", "wrong", KEY[:-1], KEY + "x", KEY.upper(), b"\xff"])
def test_wrong_keys_are_refused(settings, work, key):
    for method, path in routes():
        if rule(method, path) == "key":
            response = visit(method, path, key=key, json={})
            assert (response.status_code, response.json()["detail"]) == (
                401,
                demo.WRONG_KEY,
            ), path
    work.ask.assert_not_called()


def test_the_right_key_works(settings, conn):
    assert ask().json()["answer"] == "It loads."
    assert triage().status_code == 200
    assert visit("GET", "/usage").status_code == 200


def test_docs_page_has_an_authorize_button():
    docs = visit("GET", "/openapi.json", key=None).json()
    [(name, scheme)] = docs["components"]["securitySchemes"].items()
    assert (scheme["type"], scheme["in"], scheme["name"]) == ("apiKey", "header", "X-API-Key")
    protected = {
        path
        for path, methods in docs["paths"].items()
        for route in methods.values()
        if {name: []} in route.get("security", [])
    }
    assert protected == {path for path, rule in ROUTES.items() if rule == "key"}


def test_visitors_see_the_repos_without_a_key(settings, conn):
    assert visit("GET", "/repos", key=None).json() == {"demo": True, "repos": []}


def test_health_needs_no_key(settings, monkeypatch):
    monkeypatch.setattr(main, "check_database", lambda: True)
    assert visit("GET", "/health", key=None).status_code == 200


def test_local_mode_needs_no_key(settings, conn):
    settings.deploy_mode = "local"
    assert ask(key=None).status_code == 200


def test_demo_mode_does_not_start_without_a_key():
    with pytest.raises(ValidationError, match="DEMO_API_KEY must be set") as error:
        make_settings(deploy_mode="demo", demo_api_key="", groq_api_key="secret-groq-key")
    assert "secret-groq-key" not in str(error.value)


@pytest.mark.parametrize(
    "pasted", ["the-key\n", " the-key", "the-key\r\n\n", '"the-key"', "'the-key' ", "\ufeffthe-key\u200b"]
)
def test_a_key_pasted_with_extra_characters_still_works(monkeypatch, pasted):
    """On a host's website you can't see the empty line behind a key."""
    settings = make_settings(deploy_mode="demo", demo_api_key=pasted)
    monkeypatch.setattr(demo, "get_settings", lambda: settings)
    demo.require_key("the-key")
    with pytest.raises(HTTPException):
        demo.require_key("the-other-key")


@pytest.mark.parametrize("nothing", [" ", "\n", '""'])
def test_a_key_of_only_invisible_characters_is_no_key(nothing):
    with pytest.raises(ValidationError, match="DEMO_API_KEY must be set"):
        make_settings(deploy_mode="demo", demo_api_key=nothing)


# GitHub writing


def make_settings(**values):
    return Settings(
        **{
            "database_url": "postgresql://unused",
            "groq_api_key": "k",
            "groq_base_url": "https://groq.test",
            "chat_model": "m",
            "gemini_api_key": "k",
            "gemini_base_url": "https://gemini.test",
            "embed_model": "m",
            "demo_api_key": "demo-key",
        }
        | values
    )


def test_the_write_token_is_never_loaded(monkeypatch):
    monkeypatch.setenv("GITHUB_WRITE_TOKEN", "real-write-token")
    monkeypatch.setenv("WRITE_ALLOWED_REPOS", "ada/demo")
    assert make_settings().github_write_token.get_secret_value() == "real-write-token"

    loaded = make_settings(deploy_mode="demo")

    assert loaded.github_write_token.get_secret_value() == ""
    assert loaded.write_allowed_repos == ""
    # Programs that the app starts can't get it from here either.
    assert "GITHUB_WRITE_TOKEN" not in os.environ


def test_the_approval_code_refuses_by_itself(settings, monkeypatch):
    start = MagicMock()
    monkeypatch.setattr(approvals, "Client", start)
    action = SimpleNamespace(repo="ada/demo", issue_number=7, action="add_label", details={})

    worked, message = approvals.asyncio.run(approvals._run_write_tool(action))

    assert (worked, message) == (False, demo.TURNED_OFF)
    start.assert_not_called()


def test_the_write_tools_refuse_by_themselves(monkeypatch):
    monkeypatch.setenv("DEPLOY_MODE", "demo")
    monkeypatch.setenv("GITHUB_WRITE_TOKEN", "real-write-token")
    monkeypatch.setenv("WRITE_ALLOWED_REPOS", "ada/demo")
    client = MagicMock()
    monkeypatch.setattr(write.httpx2, "AsyncClient", client)

    for call in (
        write.add_label("ada/demo", 7, "bug"),
        write.post_comment("ada/demo", 7, "Hi"),
    ):
        with pytest.raises(write.ToolError, match="turned off in demo mode"):
            approvals.asyncio.run(call)
    client.assert_not_called()
    assert get_write_settings().github_write_token.get_secret_value() == ""


def test_a_typo_in_the_mode_stops_the_app():
    with pytest.raises(ValidationError, match="deploy_mode"):
        make_settings(deploy_mode="dmeo")


# the limits


def message(response):
    assert response.status_code == 429
    return response.json()["detail"]


def make_older(conn, minutes):
    conn.execute(
        "UPDATE demo_visits SET created_at = created_at - make_interval(mins => %s)",
        [minutes],
    )


def test_visitor_limit(settings, conn, work):
    for _ in range(3):
        assert ask().status_code == 200
        make_older(conn, 10)

    refused = ask()

    # The first request was 30 minutes ago, so there is room in 30 minutes.
    assert message(refused) == (
        "You've reached the limit of 3 requests an hour. Please try again in 30 minutes."
    )
    assert 1790 < int(refused.headers["retry-after"]) <= 1800
    assert work.ask.call_count == 3
    # Someone else can still ask.
    assert ask(ip="198.51.100.1").status_code == 200


def test_there_is_room_again_after_an_hour(settings, conn):
    for _ in range(3):
        ask()
        make_older(conn, 10)
    assert ask().status_code == 429

    # Being refused doesn't make the wait longer, and only the oldest is gone.
    make_older(conn, 31)
    assert ask().status_code == 200
    assert "in 9 minutes" in message(ask()) or "in 10 minutes" in message(ask())


def test_daily_cap_for_everyone(settings, conn, work):
    # A triage counts for 8 calls, so a third one doesn't fit into 20.
    assert triage(ip="1.1.1.1").status_code == 200
    make_older(conn, 120)
    assert triage(ip="2.2.2.2").status_code == 200

    refused = triage(ip="3.3.3.3")

    assert message(refused) == (
        "The demo doesn't have enough free AI calls left for this today. "
        "Please try again in about 22 hours."
    )
    assert work.triage.call_count == 2
    # There are 4 calls left, which is enough for questions.
    assert [ask(ip=f"4.4.4.{n}").status_code for n in range(5)] == [200] * 4 + [429]
    # The first triage stops counting after 24 hours.
    make_older(conn, 22 * 60 + 1)
    assert triage(ip="3.3.3.3").status_code == 200


def test_a_cap_that_is_too_small_for_a_triage(settings, conn, work):
    settings.demo_daily_calls = 5
    assert "about 24 hours" in message(triage())
    assert ask().status_code == 200
    work.triage.assert_not_called()


def test_requests_without_model_calls_do_not_use_the_daily_cap(settings, conn, work):
    settings.demo_daily_calls = 8
    work.ask.return_value = Answer("It loads.", [], cached=True)
    assert ask().json()["cached"] is True
    work.ask.side_effect = RepoNotFound("no repo")
    assert ask().status_code == 404
    work.triage.side_effect = IssueUnavailable("no issue")
    assert triage().status_code == 400

    [calls] = conn.execute("SELECT sum(calls) FROM demo_visits").fetchone()
    assert calls == 0
    # They do count for the visitor.
    assert "limit of 3 requests" in message(ask())


def test_a_failed_model_call_still_counts(settings, conn, work):
    work.ask.side_effect = OpenAIError("no answer")
    ask()
    assert conn.execute("SELECT calls FROM demo_visits").fetchall() == [(1,)]


def test_wrong_keys_and_bad_requests_are_not_counted(settings, conn):
    ask(key="wrong")
    visit("POST", "/ask", json={"repo_id": 1, "question": " "})
    assert conn.execute("SELECT count(*) FROM demo_visits").fetchone() == (0,)


def test_two_requests_cannot_both_take_the_last_place(settings, conn, work):
    def slow(*args):
        time.sleep(0.05)
        return Answer("It loads.", [])

    work.ask.side_effect = slow
    with ThreadPoolExecutor(8) as pool:
        codes = list(pool.map(lambda _: ask().status_code, range(8)))
    assert sorted(codes) == [200] * 3 + [429] * 5


def test_addresses(settings, conn):
    # The first two are the same home, because an IPv6 address changes often.
    for ip in ("2001:db8::1", "2001:db8::2", "2001:db8:0:1::1", "203.0.113.7", "strange"):
        ask(ip=ip)
    visitors = [row[0] for row in conn.execute("SELECT visitor FROM demo_visits ORDER BY id")]
    assert visitors[0] == visitors[1]
    assert len(set(visitors)) == 4
    assert not any("203" in visitor and "." in visitor for visitor in visitors)


def test_address_behind_a_proxy(settings, conn):
    # Everyone comes from the proxy's address, so only the header tells them apart.
    settings.visitor_ip_header = "CF-Connecting-IP"
    for ip in ("203.0.113.1", "203.0.113.2"):
        for n in range(3):
            # Visitors can fake this one, so it must not matter.
            headers = {"CF-Connecting-IP": ip, "X-Forwarded-For": f"9.9.9.{n}"}
            assert ask(ip="10.0.0.1", headers=headers).status_code == 200
        assert ask(ip="10.0.0.1", headers=headers).status_code == 429


def test_a_missing_address_header_does_not_remove_the_limit(settings, conn):
    settings.visitor_ip_header = "CF-Connecting-IP"
    codes = [ask(ip="10.0.0.1").status_code for _ in range(4)]
    assert codes == [200, 200, 200, 429]


def test_old_visits_are_deleted(settings, conn):
    ask()
    make_older(conn, 24 * 60 + 1)
    ask()
    assert conn.execute("SELECT count(*) FROM demo_visits").fetchone() == (1,)


def test_local_mode_has_no_limits(settings, conn):
    settings.deploy_mode = "local"
    assert [ask().status_code for _ in range(5)] == [200] * 5
    assert conn.execute("SELECT count(*) FROM demo_visits").fetchone() == (0,)


# errors


@pytest.mark.parametrize("mode", ["demo", "local"])
def test_visitors_do_not_see_model_errors(settings, conn, work, mode):
    settings.deploy_mode = mode
    work.ask.side_effect = OpenAIError("limit reached for organization org_123")
    work.triage.side_effect = TriageFailed("organization org_123", SimpleNamespace(id=5, steps=[]))

    for response in (ask(), triage()):
        if mode == "demo":
            assert (response.status_code, response.json()["detail"]) == (503, demo.BUSY)
        else:
            assert response.status_code == 502
            assert "org_123" in response.json()["detail"]
