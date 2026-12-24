"""Tests for the triage agent.

A small web server on this machine plays the part of Groq (see conftest.py), so
LangChain and LangGraph run for real. GitHub and the embeddings are mocked.
"""

import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from fakes import KEY, error, says
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from mcp import Client
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import SecretStr

from app import llm
from app.agents import model, tools, triage
from app.main import app
from github_mcp import github
from github_mcp.server import mcp

ANSWER = {
    "label": "bug",
    "relevant_files": ["app/a.py"],
    "summary": "It breaks. The code shows why.",
    "reply": "Thanks, you found a bug.",
}
# Our code adds the confidence. It's medium when the agent only searched.
RESULT = ANSWER | {"confidence": "medium"}


GARBLED = error(400, None, failed_generation="<|oops|>")


def final(**changes):
    return says(json.dumps(ANSWER | changes))


SEARCH = says(calls=[("search_code", {"query": "load"})])
OTHER_SEARCH = says(calls=[("search_code", {"query": "other"})])


@pytest.fixture(autouse=True)
def settings(monkeypatch, groq):
    fake = SimpleNamespace(
        groq_api_key=SecretStr(KEY),
        groq_base_url=groq.url,
        chat_model="chat-model",
        gemini_api_key=SecretStr("fake-gemini-key"),
        github_token=SecretStr(""),
    )
    for module in (model, tools, llm):
        monkeypatch.setattr(module, "get_settings", lambda: fake)
    return fake


@pytest.fixture(autouse=True)
def issue(monkeypatch):
    """GitHub has one issue, and one file."""
    found = github.Issue(
        number=7,
        title="Load breaks",
        state="open",
        author="ada",
        labels=[],
        created_at="2026-01-02T03:04:05Z",
        body="It breaks when I load.",
        comments=[],
        comments_left_out=0,
    )

    async def get_issue(repo, number):
        assert repo == "ada/demo"
        if number != 7:
            raise ToolError("Not found on GitHub.")
        return found

    async def get_file(repo, path):
        assert repo == "ada/demo"
        return github.RepoFile(path=path, text="x" * 20_000)

    monkeypatch.setattr(github, "get_issue", get_issue)
    monkeypatch.setattr(github, "get_file", get_file)
    return found


@pytest.fixture(autouse=True)
def github_server(monkeypatch):
    """Talk to the MCP server inside this process instead of starting it."""
    monkeypatch.setattr(tools, "Client", lambda server, **kwargs: Client(mcp))


@pytest.fixture(autouse=True)
def embed(monkeypatch):
    mock = MagicMock(return_value=[[1.0] + [0.0] * 767])
    monkeypatch.setattr(llm, "embed", mock)
    monkeypatch.setattr(
        "app.retrieval.search.get_settings", lambda: SimpleNamespace(embed_model="m")
    )
    return mock


@pytest.fixture
def repo_id(add_repo):
    return add_repo(chunks=[("app/a.py", "load", 1, 2, "def load():\n    pass", 9.0)])


def post(number=7, repo="ada/demo"):
    client = TestClient(app, raise_server_exceptions=False)
    return client.post("/triage", json={"repo": repo, "issue_number": number})


def steps_of(response):
    return [(s["step"], s["kind"], s["tool"]) for s in response.json()["steps"]]


# the whole agent


def test_triage(repo_id, conn, groq):
    groq.replies = [
        says(reasoning="Find load.", calls=[("search_code", {"query": "load"})]),
        says("load() does nothing.", reasoning="Clear now."),
        final(),
    ]

    response = post()

    assert response.status_code == 200
    body = response.json()
    assert body["result"] == RESULT
    assert steps_of(response) == [
        (0, "tool_call", "get_issue"),
        (0, "tool_result", "get_issue"),
        (1, "thought", None),
        (1, "tool_call", "search_code"),
        (1, "tool_result", "search_code"),
        (2, "thought", None),
        (3, "answer", None),
    ]
    assert body["steps"][2]["content"] == "Find load."
    assert json.loads(body["steps"][3]["content"]) == {"query": "load"}
    assert "[app/a.py:1-2] load\ndef load():" in body["steps"][4]["content"]
    assert body["steps"][5]["content"] == "Clear now.\n\nload() does nothing."

    # The same steps and answer are in the database.
    rows = conn.execute(
        "SELECT step, kind, tool, content FROM triage_steps "
        "WHERE run_id = %s ORDER BY id",
        [body["run_id"]],
    ).fetchall()
    assert rows == [tuple(step.values()) for step in body["steps"]]
    assert conn.execute(
        "SELECT repo_id, issue_number, status, label, relevant_files, confidence "
        "FROM triage_runs"
    ).fetchall() == [(repo_id, 7, "done", "bug", ["app/a.py"], "medium")]


def test_what_the_model_is_sent(repo_id, groq):
    groq.replies = [
        says("Hm.", reasoning="My plan", calls=[("search_code", {"query": "load"})]),
        says("Done."),
        final(),
    ]
    post()
    first, second, last = groq.requests

    assert first["model"] == "chat-model"
    assert "It breaks when I load." in first["messages"][1]["content"]
    offered = {tool["function"]["name"]: tool["function"] for tool in first["tools"]}
    assert set(offered) == {"list_issues", "get_issue", "get_file", "search_code"}
    for function in offered.values():
        assert "repo" not in function["parameters"]["properties"]
        assert "repo" not in function["parameters"]["required"]

    # Its notes and the tool result go back, followed by the turns it has left.
    assert first["messages"][-1]["content"].startswith("You have 7 turns left")
    notes, found, turns = second["messages"][2:]
    assert notes["content"] == "My plan\n\nHm."
    assert notes["tool_calls"][0]["function"]["name"] == "search_code"
    assert "def load()" in found["content"]
    assert turns["content"].startswith("You have 6 turns left")

    # Groq refuses tools together with a fixed answer format.
    assert "tools" not in last
    assert last["response_format"]["json_schema"]["strict"] is True
    # Our code decides the confidence, so the model isn't asked for it.
    schema = last["response_format"]["json_schema"]["schema"]
    assert set(schema["properties"]) == {"label", "relevant_files", "summary", "reply"}
    text = last["messages"][1]["content"]
    assert "It breaks when I load." in text and "def load()" in text
    assert "My plan" in text and "turns left" not in text
    assert text.endswith(triage.ANSWER_NOW)


def test_stops_after_8_model_calls(repo_id, groq):
    # A model that never stops asking for tools.
    searches = [says(calls=[("search_code", {"query": f"q{n}"})]) for n in range(7)]
    groq.replies = [*searches, final()]

    response = post()

    assert response.status_code == 200
    assert len(groq.requests) == 8
    assert steps_of(response)[-2:] == [
        (7, "tool_result", "search_code"),
        (8, "answer", None),
    ]
    assert "This is your last turn" in groq.requests[6]["messages"][-1]["content"]


def test_files_the_agent_never_saw_are_dropped(repo_id, groq):
    files = ["made/up.py", "app/a.py:1-2", "app/a.py", "src/b.py"]
    groq.replies = [
        says(calls=[("search_code", {"query": "x"}), ("get_file", {"path": "src/b.py"})]),
        says("Done."),
        final(relevant_files=files),
    ]
    assert post().json()["result"]["relevant_files"] == ["app/a.py", "src/b.py"]


def test_shortened_paths_are_completed():
    seen = {"src/app/a.py", "src/app/b.py", "tests/app/b.py", "a.py"}

    def keep(*files):
        return triage.keep_seen(list(files), seen)

    assert keep("app/a.py", "src/app/a.py:3") == ["src/app/a.py"]
    assert keep("a.py") == ["a.py"]  # An exact match wins.
    assert keep("app/b.py") == []  # It could be either of two files.
    assert keep("pp/a.py", "", "/") == []


@pytest.mark.parametrize(
    ("calls", "files", "expected"),
    [
        ([("get_file", {"path": "app/a.py"})], ["app/a.py"], "high"),
        ([("search_code", {"query": "x"})], ["app/a.py"], "medium"),
        # It opened a file, but not one that it lists.
        (
            [("search_code", {"query": "x"}), ("get_file", {"path": "z.py"})],
            ["app/a.py"],
            "medium",
        ),
        # Opening one of the listed files is enough.
        (
            [("search_code", {"query": "x"}), ("get_file", {"path": "z.py"})],
            ["app/a.py", "z.py"],
            "high",
        ),
        ([("search_code", {"query": "x"})], [], "low"),
        ([("search_code", {"query": "x"})], ["made/up.py"], "low"),
        ([], ["app/a.py"], "low"),
    ],
)
def test_confidence_comes_from_the_steps(repo_id, groq, calls, files, expected):
    groq.replies = [says("Hm.", calls=calls), says("Done."), final(relevant_files=files)]
    assert post().json()["result"]["confidence"] == expected


# when things go wrong


def test_tool_problems_go_back_to_the_model(repo_id, groq):
    calls = [("get_issue", {"number": 99}), ("search_code", {}), ("delete_repo", {})]
    groq.replies = [says(calls=calls), says("Done."), final()]

    response = post()

    assert response.status_code == 200
    replies = [m["content"] for m in groq.requests[1]["messages"][3:-1]]
    assert replies == [
        "Error: Not found on GitHub.",
        "Error: query must be some text to search for",
        "Error: There is no tool called delete_repo",
    ]
    assert [kind for _, kind, _ in steps_of(response)].count("error") == 3


def test_only_3_tools_run_per_step(repo_id, groq, embed):
    calls = [("search_code", {"query": f"q{n}"}) for n in range(5)]
    groq.replies = [says(calls=calls), says("Done."), final()]

    assert post().status_code == 200
    assert embed.call_count == 3
    # Each call still gets a reply, or the next request would be refused.
    assert [m["role"] for m in groq.requests[1]["messages"]].count("tool") == 5


def test_unreadable_tool_arguments(repo_id, groq):
    groq.replies = [says(calls=[("search_code", "{oops")]), says("Done."), final()]

    assert post().status_code == 200
    assert "not valid JSON" in groq.requests[1]["messages"][-2]["content"]


def test_repeated_search_goes_straight_to_the_answer(repo_id, groq, embed):
    again = says(calls=[("search_code", {"query": " LOAD "})])
    groq.replies = [SEARCH, again, final()]

    response = post()

    assert response.json()["result"] == RESULT
    assert steps_of(response)[-3:] == [
        (2, "tool_call", "search_code"),
        (2, "error", "search_code"),
        (3, "answer", None),
    ]
    assert len(groq.requests) == 3
    assert embed.call_count == 1


def test_repeat_next_to_a_new_search_carries_on(repo_id, groq):
    queries = [("search_code", {"query": q}) for q in ("load", "new")]
    groq.replies = [SEARCH, says(calls=queries), says("Done."), final()]

    assert post().json()["result"] == RESULT

    sent = [m["content"] for m in groq.requests[2]["messages"][-3:-1]]
    assert sent[0] == "Error: You already did this search"
    assert "def load()" in sent[1]


def test_failed_search_can_be_tried_again(repo_id, groq, embed):
    embed.side_effect = [llm.LLMError("busy"), [[1.0] + [0.0] * 767]]
    groq.replies = [SEARCH, SEARCH, says("Done."), final()]
    assert [s[1] for s in steps_of(post()) if s[2] == "search_code"] == [
        "tool_call",
        "error",
        "tool_call",
        "tool_result",
    ]


@pytest.mark.parametrize(
    ("tool", "args", "message"),
    [
        (
            "search_code",
            {"query": "load", "path": ""},
            "search_code has no option called path. It only has: query",
        ),
        (
            "get_file",
            {"path": "src/b.py", "line_start": 1, "line_end": 9},
            "get_file has no option called line_start, line_end. It only has: path",
        ),
        (
            "get_issue",
            {"number": 7, "repo": "evil/repo"},
            "get_issue has no option called repo. It only has: number",
        ),
    ],
)
def test_options_that_do_not_exist(repo_id, groq, tool, args, message):
    groq.replies = [says(calls=[(tool, args)]), says("Done."), final()]

    result = post().json()["result"]

    assert groq.requests[1]["messages"][-2]["content"] == f"Error: {message}"
    assert (result["relevant_files"], result["confidence"]) == ([], "low")


@pytest.mark.parametrize(
    "garbled",
    [error(400, "tool_use_failed"), error(400, "output_parse_failed"), GARBLED],
)
def test_garbled_reply_counts_as_a_step(repo_id, groq, garbled):
    groq.replies = [garbled] * 7 + [final()]

    response = post()

    assert response.status_code == 200
    assert len(groq.requests) == 8
    assert groq.requests[1]["messages"][-2]["content"] == triage.TRY_AGAIN
    assert triage.TRY_AGAIN not in json.dumps(groq.requests[-1])


def test_garbled_reply_after_a_search_keeps_what_was_found(repo_id, groq):
    # What happened on the first real run.
    groq.replies = [SEARCH, OTHER_SEARCH, GARBLED, says("Done."), final()]

    response = post()

    assert response.json()["result"] == RESULT
    assert (3, "error", None) in steps_of(response)
    assert "<|oops|>" in response.text
    assert "def load()" in json.dumps(groq.requests[3])


@pytest.mark.parametrize("bad", [GARBLED, says("not json"), final(label="typo")])
def test_bad_answer_is_tried_again_within_the_8_steps(repo_id, groq, bad):
    groq.replies = [SEARCH, says("Done."), bad, final()]
    assert post().json()["result"] == RESULT

    groq.requests.clear()
    groq.replies = [SEARCH, says("Done."), bad]
    assert post().status_code == 502
    assert len(groq.requests) == 8


def test_rate_limit_is_retried(repo_id, groq):
    limited = error(429, "rate_limit_exceeded")
    groq.replies = [limited, limited, says("Done."), final()]
    assert post().status_code == 200


@pytest.mark.parametrize(
    "replies",
    [
        [SEARCH, error(401, "invalid_api_key")],
        [SEARCH, error(400, "some_other_problem")],
        [SEARCH, says("Done."), error(400, "some_other_problem")],
        [SEARCH, says("Done."), says("not json")],
        [SEARCH, says("Done."), final(label="typo")],
    ],
)
def test_failed_run_keeps_its_steps(repo_id, conn, groq, replies):
    groq.replies = replies

    response = post()

    assert response.status_code == 502
    assert KEY not in response.text
    [(run_id, status, saved)] = conn.execute(
        "SELECT id, status, error FROM triage_runs"
    ).fetchall()
    assert status == "failed" and saved and KEY not in saved
    assert f"Triage run {run_id} failed" in response.json()["detail"]
    [count] = conn.execute("SELECT count(*) FROM triage_steps").fetchone()
    assert count >= 4


def test_unknown_issue_uses_no_groq_calls(repo_id, conn, groq):
    response = post(number=99)

    assert response.status_code == 400
    assert response.json()["detail"] == "Could not read issue 99: Not found on GitHub."
    assert groq.requests == []
    assert conn.execute("SELECT status FROM triage_runs").fetchone() == ("failed",)


def test_repo_must_be_ingested(add_repo, groq):
    add_repo("busy", status="ingesting")

    assert post().status_code == 404
    assert post(repo="ada/busy").status_code == 409
    assert post(repo="demo").status_code == 422
    assert post(number=0).status_code == 422
    assert groq.requests == []


def test_repo_name_ignores_capitals(repo_id, groq, monkeypatch):
    monkeypatch.setattr(triage, "open_toolbox", MagicMock(side_effect=llm.LLMError("x")))
    assert post(repo="Ada/Demo").status_code == 502  # Found, so it got further.


def test_missing_groq_key(repo_id, settings):
    settings.groq_api_key = SecretStr("")
    assert "GROQ_API_KEY" in post().json()["detail"]


# keeping the conversation short


def test_long_results_are_cut_for_the_model_but_saved_whole(repo_id, groq):
    read = says(reasoning="A note.", calls=[("get_file", {"path": "big.py"})])
    groq.replies = [read] * 7 + [final()]

    response = post()

    results = [s for s in response.json()["steps"] if s["kind"] == "tool_result"]
    assert all(len(result["content"]) > 20_000 for result in results[1:])
    messages = groq.requests[6]["messages"]
    sizes = [len(m["content"]) for m in messages if m["role"] == "tool"]
    assert sizes == sorted(sizes) and sizes[0] < 2_000 and sizes[-1] > 6_000
    assert [m["content"] for m in messages if m["role"] == "assistant"] == ["A note."] * 6
    for request in groq.requests:
        size = sum(len(m["content"]) for m in request["messages"][1:])
        assert size <= triage.MAX_CONVERSATION_CHARS + 200  # The turns left.


def test_fit_conversation_shortens_old_results_first():
    notes = AIMessage("n" * 3_000)
    results = [ToolMessage("r" * 30_000, tool_call_id=str(n), name="t") for n in range(3)]
    messages = [SystemMessage("rules"), HumanMessage("i" * 5_000), notes, *results]

    fitted = triage.fit_conversation(messages)

    assert fitted[:3] == messages[:3]
    assert [m.content.split("\n")[1] for m in fitted[3:]] == [
        "[cut: 28,500 more characters]",
        "[cut: 28,500 more characters]",
        "[cut: 24,000 more characters]",
    ]
    assert messages[3].content == "r" * 30_000  # The original isn't changed.


def test_fit_conversation_shortens_everything_if_it_must():
    results = [ToolMessage("r" * 9_000, tool_call_id=str(n), name="t") for n in range(21)]
    messages = [HumanMessage("i" * 8_000), AIMessage("n" * 4_000), *results]

    fitted = triage.fit_conversation(messages)

    assert fitted[:2] == messages[:2]
    assert sum(map(triage.message_size, fitted)) <= triage.MAX_CONVERSATION_CHARS


def test_findings_do_not_look_like_tool_calls():
    calls = [
        {"name": "search_code", "args": {"query": "load"}, "id": "1"},
        {"name": "get_file", "args": {"path": "gone.py"}, "id": "2"},
    ]
    messages = [
        SystemMessage("rules"),
        HumanMessage("the issue"),
        AIMessage("hm", tool_calls=calls),
        ToolMessage("def load", tool_call_id="1", name="search_code"),
        ToolMessage("Error: no", tool_call_id="2", name="get_file", status="error"),
        HumanMessage(triage.TRY_AGAIN),
    ]
    assert triage.findings(messages) == (
        "<issue>\nthe issue\n</issue>\n\n"
        "<notes>\nhm\n</notes>\n\n"
        '<found by="load">\ndef load\n</found>\n\n'
        f"{triage.ANSWER_NOW}"
    )


# starting the real MCP server


@pytest.mark.anyio
@pytest.mark.parametrize("anyio_backend", ["asyncio"])
async def test_real_server_starts_and_errors_are_not_wrapped(monkeypatch):
    # Without a token, the server refuses before it contacts GitHub.
    monkeypatch.setattr(tools, "Client", Client)
    with pytest.raises(llm.LLMError, match="from inside"):
        async with tools.open_toolbox("ada/demo", 1) as toolbox:
            assert len(toolbox.definitions) == 4
            result = await toolbox.call("get_issue", {"number": 1})
            assert result == tools.ToolResult("GITHUB_TOKEN is not set in .env", True)
            raise llm.LLMError("from inside")


# tracing


def test_trace_shows_every_step(repo_id, groq, langfuse):
    groq.replies = [SEARCH, OTHER_SEARCH, SEARCH, final()]

    assert post().status_code == 200

    assert langfuse.tree == [
        "/triage",
        "  read_issue",
        "    get_issue",
        "  think",
        "    chat",
        "  use_tools",
        "    search_code",
        "  think",
        "    chat",
        "  use_tools",
        "    search_code",
        "  think",
        "    chat",
        "  use_tools",
        "    search_code",
        "  answer",
        "    chat",
    ]
    assert len({span.trace for span in langfuse.spans}) == 1
    root = langfuse.spans[0].data
    assert root["trace.tags"] == ["endpoint:/triage", "repo:ada/demo", "model:lead-model"]
    assert json.loads(root["observation.output"])["label"] == "bug"
    # The third search was a repeat, so it shows as an error.
    searches = [span.data for span in langfuse.spans if span.name == "search_code"]
    assert "observation.level" not in searches[0]
    assert searches[2]["observation.level"] == "ERROR"
    assert searches[2]["observation.status_message"] == "You already did this search"


def test_trace_of_a_failed_run_has_the_error_but_no_key(repo_id, groq, langfuse):
    groq.replies = [error(401, "invalid_api_key")]

    assert post().status_code == 502

    root, chat = langfuse.spans[0], langfuse.spans[-1]
    assert (root.name, chat.name) == ("/triage", "chat")
    for span in (root, chat):
        assert span.data["observation.level"] == "ERROR"
        assert "removed]" in span.data["observation.status_message"]
    assert KEY not in langfuse.text
