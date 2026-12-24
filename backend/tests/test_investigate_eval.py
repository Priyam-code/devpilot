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


TEST = "tests/test_a.py::test_load"


def report(
    passes=True,
    changes=(RIGHT,),
    commit="abcdef1",
    confidence="high",
    cause=RIGHT,
    test=f"{TEST}[1]",
):
    tested = FixTest(passes, passes, 1, 0 if passes else 5, None if passes else "x", "")
    found = Report(
        "Cause.", cause, [], test, "diff", list(changes), tested, commit, confidence, []
    )
    return SimpleNamespace(investigation_id=7, report=found, model_calls=20)


def no_fix():
    found = Report("Cause.", None, [], None, None, [], None, None, "low", [])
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


@pytest.fixture
def clock(monkeypatch):
    """Every investigation takes 90 seconds."""
    times = iter(range(0, 9_000, 90))
    monkeypatch.setattr(evals, "time", SimpleNamespace(monotonic=lambda: next(times)))


def test_every_score_is_separate(agent, clock, capsys):
    agent.side_effect = [
        report(),
        report(changes=[WRONG], cause="src/a.py::Reader.save", test="tests/test_a.py::x"),
        report(passes=False, confidence="medium", cause=WRONG, test=None),
        no_fix(),
        failure(LLMError("bad answer")),
    ]

    saved = json.loads(evals.run_eval("demo").read_text())

    assert saved["scores"] == {
        "bugs": 5,
        "cause_in_right_file": 0.4,
        "cause_in_right_function": 0.2,
        "fix_passes_tests": 0.4,
        "fix_in_right_function": 0.4,
        "found_failing_test": 0.2,
        "found_any_failing_test": 0.4,
        "right_commit": 0.6,
        "confidence": {"high": 2, "medium": 1, "low": 1},
        "high_and_fix_passes_tests": 2,
        "high_and_right_function": 1,
        "average_functions_changed": 1.0,
        "average_calls": 21.25,
        "average_seconds": 90.0,
        "passes_but_wrong_function": ["bug-2"],
        "right_function_but_fails": ["bug-3"],
        "high_but_fix_fails": [],
        "high_but_wrong_function": ["bug-2"],
        "not_high_but_fix_passes": [],
        "no_fix": ["bug-4"],
        "failed": ["bug-5"],
    }
    shown = capsys.readouterr().out
    table = [line.split() for line in shown.splitlines()]
    assert ["bug-1", *["yes"] * 7, "high", "(right)", "20", "1m", "30s"] in table
    assert ["bug-3", "no", "no", "no", "yes", "no", "no", "yes", "medium", "20", "1m", "30s"] in table
    assert ["bug-5", *["no"] * 7, "failed", "-", "1m", "30s"] in table
    assert ["all", "2/5", "1/5", "2/5", "2/5", "1/5", "2/5", "3/5", "2", "high", "21.25", "1m", "30s"] in table
    assert "cause: right function     0.200" in shown
    assert "Fix passes, but in another function: bug-2" in shown
    assert "said src/a.py::Reader.save, fix changes src/b.py::other" in shown
    assert "High confidence: 2 of 5. The fix passes the tests in 2 of 2" in shown


@pytest.mark.parametrize(
    ("done", "right"),
    [
        (report(), True),
        (report(passes=False), False),
        (report(confidence="medium"), None),
        (report(passes=False, confidence="low"), None),
    ],
)
def test_high_is_right_if_the_fix_passes_the_tests(agent, capsys, done, right):
    agent.side_effect = [done]
    saved = json.loads(evals.run_eval("demo", ["bug-1"]).read_text())
    assert saved["results"][0]["high_was_right"] is right
    assert saved["scores"]["high_but_fix_fails"] == (["bug-1"] if right is False else [])
    assert ("WRONG" in capsys.readouterr().out) == (right is False)


@pytest.mark.parametrize(
    ("cause", "file", "function"),
    [
        (RIGHT, True, True),
        ("src/a.py::Reader.save", True, False),
        ("src/a.py", True, False),
        (WRONG, False, False),
        ("src/b.py::Reader.load", False, False),
        (None, False, False),
    ],
)
def test_cause_is_scored_apart_from_the_fix(agent, cause, file, function):
    agent.side_effect = [report(cause=cause)]
    [result] = json.loads(evals.run_eval("demo", ["bug-1"]).read_text())["results"]
    assert result["cause_in_right_file"] is file
    assert result["cause_in_right_function"] is function
    assert result["fix_in_right_function"] is True


@pytest.mark.parametrize(
    ("test", "same", "fails"),
    [
        (TEST, True, True),
        (f"{TEST}[a::b]", True, True),
        (f"{TEST}_all", False, True),
        (None, False, False),
    ],
)
def test_failing_test(agent, test, same, fails):
    agent.side_effect = [report(test=test)]
    [result] = json.loads(evals.run_eval("demo", ["bug-1"]).read_text())["results"]
    assert result["found_failing_test"] is same
    assert result["found_any_failing_test"] is fails


def test_agent_only_gets_the_report_and_its_own_commits(agent):
    agent.side_effect = [report()]
    evals.run_eval("demo", ["bug-3"])
    agent.assert_called_once_with("ada/demo", "bug-3", "bug-3 is broken.", 4, True)


def test_no_commits_hides_the_history(agent, capsys):
    agent.side_effect = [report(commit=None), failure(LLMError("bad answer"))]
    evals.main(["--dataset", "demo", "--bugs", "bug-1,bug-2", "--no-commits"])
    assert [call.args[4] for call in agent.call_args_list] == [False, False]
    [path] = evals.RESULTS_DIR.iterdir()
    saved = json.loads(path.read_text())
    assert saved["show_commits"] is False
    # Not wrong, because it could not be found.
    assert [r["right_commit"] for r in saved["results"]] == [None, None]
    assert saved["scores"]["right_commit"] is None
    assert saved["scores"]["fix_passes_tests"] == 0.5
    shown = capsys.readouterr().out
    assert "Commits: hidden" in shown
    table = [line.split() for line in shown.splitlines()]
    assert next(row for row in table if row[:1] == ["bug-1"])[7] == "-"


def test_resume_does_not_mix_runs_with_and_without_commits(agent):
    agent.side_effect = [report(), report()]
    path = evals.run_eval("demo", ["bug-1"])
    with pytest.raises(evals.EvalError, match="--no-commits"):
        evals.run_eval("demo", resume=path.name, show_commits=False)
    # Older results don't have the setting. They were run with commits.
    old = json.loads(path.read_text())
    del old["show_commits"]
    path.write_text(json.dumps(old))
    evals.run_eval("demo", ["bug-1", "bug-2"], resume=path.name)
    assert len(json.loads(path.read_text())["results"]) == 2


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
    found = Report("Cause.", None, [], None, "diff", [RIGHT], None, None, "low", [])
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
    with pytest.raises(evals.EvalError, match="another dataset, model"):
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
