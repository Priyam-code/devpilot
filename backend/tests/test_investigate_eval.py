"""Tests for the bug investigator's eval. The agent itself is faked."""

import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import httpx2
import pytest
import run_investigate_eval as evals
from openai import RateLimitError

from app.agents.investigate import FixTest, InvestigationFailed, Report
from app.agents.workspace import BranchUnavailable
from app.llm import LLMError

RIGHT = "src/a.py::Reader.load"
WRONG = "src/b.py::other"
COMMIT = "abcdef1234567890"


def bug(branch):
    return {
        "repo": "ada/demo",
        "branch": branch,
        "report": f"{branch} is broken.",
        "file": "src/a.py",
        "function": "Reader.load",
        "failing_test": "tests/test_a.py::test_load",
        "bug_commit": COMMIT,
        "branch_commits": 4,
    }


def report(passes=True, changes=(RIGHT,), commit="abcdef1", confidence="high"):
    tested = FixTest(passes, passes, 1, 0 if passes else 5, None if passes else "x", "")
    found = Report("Cause.", [], None, "diff", list(changes), tested, commit, confidence, [])
    return SimpleNamespace(investigation_id=7, report=found, model_calls=20)


def no_fix():
    found = Report("Cause.", [], None, None, [], None, None, "low", [])
    return SimpleNamespace(investigation_id=8, report=found, model_calls=25)


def failure(cause):
    exc = InvestigationFailed("Investigation 9 failed", 9)
    exc.__cause__ = cause
    return exc


def quota_error():
    request = httpx2.Request("POST", "https://groq.test")
    return RateLimitError("quota", response=httpx2.Response(429, request=request), body={})


@pytest.fixture(autouse=True)
def agent(monkeypatch, tmp_path):
    """Set agent.side_effect to a list of reports, one for each bug."""
    mock = MagicMock()
    monkeypatch.setattr(evals, "investigate", mock)
    settings = SimpleNamespace(chat_model="lead", subagent_model="helper")
    monkeypatch.setattr(evals, "get_settings", lambda: settings)
    monkeypatch.setattr(evals, "DATASETS_DIR", tmp_path)
    monkeypatch.setattr(evals, "RESULTS_DIR", tmp_path / "results")
    lines = [json.dumps(bug(f"bug-{n}")) for n in range(1, 6)]
    (tmp_path / "demo.jsonl").write_text("\n".join(lines))
    return mock


def test_the_two_scores_are_separate(agent, capsys):
    agent.side_effect = [
        report(),
        report(changes=[WRONG]),
        report(passes=False, confidence="medium"),
        no_fix(),
        failure(LLMError("bad answer")),
    ]

    saved = json.loads(evals.run_eval("demo").read_text())

    assert saved["scores"] == {
        "bugs": 5,
        "fix_passes_tests": 0.4,
        "fix_in_right_function": 0.4,
        "right_commit": 0.6,
        "average_functions_changed": 1.0,
        "average_calls": 21.25,
        "passes_but_wrong_function": ["bug-2"],
        "right_function_but_fails": ["bug-3"],
        "high_confidence_but_wrong_function": ["bug-2"],
        "no_fix": ["bug-4"],
        "failed": ["bug-5"],
    }
    shown = capsys.readouterr().out
    assert "fix passes tests        0.400" in shown
    assert "fix in right function   0.400" in shown
    assert "Passes the tests, but in another function: bug-2" in shown
    assert "no (5 fail)" in shown and "no fix" in shown


def test_agent_only_gets_the_report_and_its_own_commits(agent):
    agent.side_effect = [report()]
    evals.run_eval("demo", ["bug-3"])
    agent.assert_called_once_with("ada/demo", "bug-3", "bug-3 is broken.", 4)


@pytest.mark.parametrize(
    ("changes", "right"),
    [
        ([WRONG, RIGHT], True),
        (["src/a.py::Reader"], False),
        (["src/a.py::Reader.load_all"], False),
        (["src/b.py::Reader.load"], False),
    ],
)
def test_right_function_needs_the_right_file_and_name(agent, changes, right):
    agent.side_effect = [report(changes=changes)]
    [result] = json.loads(evals.run_eval("demo", ["bug-1"]).read_text())["results"]
    assert result["fix_in_right_function"] is right


@pytest.mark.parametrize("commit", [None, "1234567"])
def test_wrong_commit(agent, commit):
    agent.side_effect = [report(commit=commit)]
    [result] = json.loads(evals.run_eval("demo", ["bug-1"]).read_text())["results"]
    assert result["right_commit"] is False


def untested():
    found = Report("Cause.", [], None, "diff", [RIGHT], None, None, "low", [])
    return SimpleNamespace(investigation_id=7, report=found, model_calls=20)


@pytest.mark.parametrize("stop", ["quota", "branch", "sandbox"])
def test_stops_when_a_service_is_out_and_resumes(agent, stop):
    problem = {
        "quota": failure(quota_error()),
        "branch": BranchUnavailable("no branch"),
        "sandbox": untested(),
    }[stop]
    agent.side_effect = [report(), problem]
    with pytest.raises(evals.EvalError, match="Stopped at bug-2.*(?s:.)*--resume"):
        evals.run_eval("demo", ["bug-1", "bug-2"])
    [path] = evals.RESULTS_DIR.iterdir()
    assert json.loads(path.read_text())["scores"]["bugs"] == 1

    agent.reset_mock()
    agent.side_effect = [report()]
    assert evals.run_eval("demo", ["bug-1", "bug-2"], resume=path.name) == path
    assert agent.call_args.args[1] == "bug-2"
    assert json.loads(path.read_text())["scores"]["bugs"] == 2


def test_resume_needs_the_same_models(agent, monkeypatch):
    agent.side_effect = [report()]
    path = evals.run_eval("demo", ["bug-1"])
    other = SimpleNamespace(chat_model="lead", subagent_model="other")
    monkeypatch.setattr(evals, "get_settings", lambda: other)
    with pytest.raises(evals.EvalError, match="another dataset or model"):
        evals.run_eval("demo", resume=path.name)


def test_mistakes_stop_the_run(agent, tmp_path):
    with pytest.raises(evals.EvalError, match="Not in the dataset"):
        evals.run_eval("demo", ["bug-9"])
    with pytest.raises(evals.EvalError, match="There is no dataset"):
        evals.run_eval("nope")
    (tmp_path / "bad.jsonl").write_text('{"repo": "ada/demo"}')
    with pytest.raises(evals.EvalError, match="line 1"):
        evals.run_eval("bad")
    agent.assert_not_called()


def test_real_dataset_loads():
    folder = evals.Path(evals.__file__).parent / "datasets"
    bugs = evals.load_dataset(folder / "planted_bugs.jsonl")
    assert [b.branch for b in bugs] == [f"bug-{n}" for n in range(1, 6)]
