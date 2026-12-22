"""Tests for the triage eval. The agent itself is faked."""

import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import httpx2
import pytest
import run_triage_eval as evals
from openai import RateLimitError

from app.agents.runs import Step
from app.agents.triage import IssueUnavailable, Triage, TriageFailed, TriageResult
from app.llm import LLMError


def known(number, label="bug", files=("a.py",)):
    return {
        "repo": "ada/demo",
        "issue_number": number,
        "title": f"Issue {number}",
        "label": label,
        "fixed_files": list(files),
        "pull_request": number + 1,
    }


def answers(label="bug", files=("a.py",), steps=3):
    result = Triage(
        label=label,
        relevant_files=list(files),
        summary="It breaks.",
        reply="Thanks.",
        confidence="high",
    )
    return TriageResult(5, result, [Step(steps, "answer", None, "{}")])


def failure(cause, steps=2):
    run = SimpleNamespace(id=6, steps=[Step(steps, "error", None, "oops")])
    exc = TriageFailed("Triage run 6 failed", run)
    exc.__cause__ = cause
    return exc


def quota_error():
    request = httpx2.Request("POST", "https://groq.test")
    return RateLimitError("quota", response=httpx2.Response(429, request=request), body={})


@pytest.fixture(autouse=True)
def agent(monkeypatch):
    """Set agent.side_effect to a list of answers, one for each issue."""
    mock = MagicMock()
    monkeypatch.setattr(evals, "triage", mock)
    settings = SimpleNamespace(chat_model="chat-model")
    monkeypatch.setattr(evals, "get_settings", lambda: settings)
    return mock


@pytest.fixture
def write_dataset(tmp_path, monkeypatch, add_repo):
    monkeypatch.setattr(evals, "DATASETS_DIR", tmp_path)
    monkeypatch.setattr(evals, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(evals, "BASELINE_FILES", ["b.py"])
    add_repo(chunks=[(f, "f", 1, 2, "pass", 1.0) for f in ("a.py", "b.py")])

    def write(*rows):
        text = "".join(json.dumps(row) + "\n" for row in rows)
        (tmp_path / "demo.jsonl").write_text(text)

    return write


def test_full_run(write_dataset, agent, capsys):
    write_dataset(known(1), known(2, "feature", ["a.py", "b.py"]), known(3), known(4))
    agent.side_effect = [
        answers(),
        answers("bug", ["b.py", "c.py"], steps=8),
        answers("bug", ["c.py"]),
        failure(LLMError("bad answer")),
    ]

    path = evals.run_eval("demo")

    saved = json.loads(path.read_text())
    assert path.name.endswith("_triage.json")
    assert (saved["dataset"], saved["model"]) == ("demo", "chat-model")
    assert saved["scores"] == {
        "issues": 4,
        "label_accuracy": 0.5,
        "found_fixed_file": 0.5,
        "average_files_listed": 1.0,
        "average_steps": 4.0,
        "hit_step_limit": [2],
        "failed": [4],
        "baselines": {
            "label": "feature",
            "label_accuracy": 0.25,
            "files": ["b.py"],
            "found_fixed_file": 0.25,
        },
    }
    assert [result["found"] for result in saved["results"]] == [["a.py"], ["b.py"], [], []]
    assert saved["results"][3]["error"] == "Triage run 6 failed"
    assert saved["results"][3]["run_id"] == 6
    report = capsys.readouterr().out
    assert "label accuracy        0.500     0.250" in report
    assert "Hit the 8-step limit: [2]" in report


def test_only_chosen_issues_run(write_dataset, agent, capsys):
    write_dataset(known(1), known(2), known(3))
    agent.side_effect = [answers(), answers()]

    evals.run_eval("demo", [3, 1], show_steps=True)

    assert [call.args for call in agent.call_args_list] == [("ada/demo", 3), ("ada/demo", 1)]
    assert "[step 3] answer" in capsys.readouterr().out
    with pytest.raises(evals.EvalError, match=r"Not in the dataset: \[9\]"):
        evals.run_eval("demo", [9])


@pytest.mark.parametrize(
    "stop", [failure(quota_error()), IssueUnavailable("GitHub is down")]
)
def test_stops_when_a_service_is_out_and_resumes(write_dataset, agent, stop):
    write_dataset(known(1), known(2), known(3))
    agent.side_effect = [answers(), stop]
    with pytest.raises(evals.EvalError, match="Stopped at issue 2.*(?s:.)*--resume"):
        evals.run_eval("demo")
    [path] = evals.RESULTS_DIR.iterdir()
    assert json.loads(path.read_text())["scores"]["issues"] == 1

    agent.reset_mock()
    agent.side_effect = [answers(), answers()]
    assert evals.run_eval("demo", resume=path.name) == path

    assert [call.args[1] for call in agent.call_args_list] == [2, 3]
    assert json.loads(path.read_text())["scores"]["issues"] == 3


def test_resume_needs_the_same_model(write_dataset, agent, monkeypatch):
    write_dataset(known(1))
    agent.side_effect = [answers()]
    path = evals.run_eval("demo")
    other = SimpleNamespace(chat_model="other")
    monkeypatch.setattr(evals, "get_settings", lambda: other)

    with pytest.raises(evals.EvalError, match="another dataset or model"):
        evals.run_eval("demo", resume=path.name)
    with pytest.raises(evals.EvalError, match="There are no results"):
        evals.run_eval("demo", resume="nope.json")


@pytest.mark.parametrize(
    ("row", "message"),
    [
        (known(1, "typo"), "unknown label typo"),
        (known(1, files=[]), "fixed_files is empty"),
        (known(1, files=["gone.py"]), "no file gone.py"),
        ({"issue_number": 1}, "line 1"),
        (known(1) | {"repo": "ada/other"}, "isn't ingested yet"),
    ],
)
def test_dataset_mistakes_stop_the_run(write_dataset, agent, row, message):
    write_dataset(row)
    with pytest.raises(evals.EvalError, match=message):
        evals.run_eval("demo")
    agent.assert_not_called()


def test_itsdangerous_dataset():
    issues = evals.load_dataset(evals.DATASETS_DIR / "itsdangerous_triage.jsonl")
    assert len({issue.issue_number for issue in issues}) == 10
    assert sum(issue.label == "feature" for issue in issues) == 5
    guessed = [set(issue.fixed_files) & set(evals.BASELINE_FILES) for issue in issues]
    assert sum(map(bool, guessed)) == 7
