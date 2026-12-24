"""Tests for the sandbox. Most of them start real containers, but use no network.

They need the sandbox service: docker compose up -d
"""

import io
import json
import os
import tarfile
from textwrap import dedent
from types import SimpleNamespace

import httpx2
import pytest

from app import sandbox
from app.config import get_settings
from app.sandbox import MARKER, SandboxError, read_output, run_tests


@pytest.fixture
def make_repo(tmp_path):
    """Create a small repo from file names and their content."""

    def make(**files):
        for name, content in files.items():
            path = tmp_path / f"{name.replace('__', '/')}.py"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(dedent(content))
        return tmp_path

    return make


@pytest.fixture
def no_leftovers():
    """After the test, no test container may exist."""
    yield
    health = httpx2.get(f"{get_settings().sandbox_url}/health").json()
    assert health == {"test_containers": 0}


def real(test):
    """Mark a test that starts real containers."""
    return pytest.mark.docker(pytest.mark.usefixtures("no_leftovers")(test))


def counts(result):
    return result.passed, result.failed, result.errors, result.skipped


# real containers


@real
def test_passing_repo(make_repo):
    repo = make_repo(
        src__shop="def total(prices):\n    return sum(prices)\n",
        tests__test_shop="""
            import freezegun, pytest
            from shop import total

            def test_total():
                assert total([1, 2]) == 3

            @pytest.mark.skip
            def test_later():
                pass
        """,
    )
    result = run_tests(repo)
    assert (result.status, result.output) == ("passed", "")
    assert counts(result) == (1, 0, 0, 1)


@real
def test_failing_test(make_repo):
    repo = make_repo(
        test_a="""
            def test_good():
                pass

            def test_bad():
                assert 1 + 1 == 3
        """
    )
    result = run_tests(repo)
    assert result.status == "failed"
    assert counts(result) == (1, 1, 0, 0)
    assert "test_a.py::test_bad" in result.output
    assert result.failed_tests == ("test_a.py::test_bad",)
    assert "assert (1 + 1) == 3" in result.output
    assert "test_good" not in result.output


@real
def test_only_the_chosen_test_runs(make_repo):
    repo = make_repo(
        tests__test_a="def test_one():\n    pass\n\ndef test_two():\n    assert False\n"
    )
    assert counts(run_tests(repo, "tests/test_a.py::test_one")) == (1, 0, 0, 0)
    assert counts(run_tests(repo, "tests")) == (1, 1, 0, 0)


@real
def test_no_internet(make_repo):
    repo = make_repo(
        test_net="""
            import socket
            import pytest

            def test_internet():
                socket.create_connection(("1.1.1.1", 443), timeout=5)

            @pytest.mark.parametrize("name", ["example.com", "db", "api", "sandbox"])
            def test_names(name):
                socket.getaddrinfo(name, 80)
        """
    )
    result = run_tests(repo)
    assert counts(result) == (0, 5, 0, 0)
    assert "Network is unreachable" in result.output


@real
def test_code_that_runs_forever(make_repo, monkeypatch):
    monkeypatch.setattr(sandbox, "TIMEOUT_SECONDS", 3)
    repo = make_repo(
        test_loop="""
            import signal, subprocess

            def test_loop():
                signal.signal(signal.SIGTERM, signal.SIG_IGN)
                subprocess.Popen(["sleep", "1000"], start_new_session=True)
                while True:
                    pass
        """
    )
    result = run_tests(repo)
    assert result.status == "timed_out"
    assert result.output.startswith("Stopped after 3 seconds")
    assert "test_loop.py::test_loop" in result.output


@real
def test_code_that_uses_too_much_memory(make_repo):
    repo = make_repo(test_big="def test_big():\n    assert bytearray(2_000_000_000)\n")
    result = run_tests(repo)
    assert result.status in ("error", "failed")
    assert "memory" in result.output.lower()


@real
def test_code_that_starts_too_many_processes(make_repo):
    repo = make_repo(
        test_many="""
            import subprocess

            def test_many():
                for _ in range(300):
                    subprocess.Popen(["sleep", "30"])
        """
    )
    result = run_tests(repo)
    assert counts(result) == (0, 1, 0, 0)
    assert "Resource temporarily unavailable" in result.output


@real
def test_container_is_locked_down(make_repo):
    repo = make_repo(
        test_inside="""
            import os
            from pathlib import Path
            import pytest

            def test_not_root():
                assert os.getuid() == 1000
                status = Path("/proc/self/status").read_text()
                assert "CapEff:\\t0000000000000000" in status
                assert "NoNewPrivs:\\t1" in status

            def test_no_docker_and_no_shared_folders():
                assert not Path("/var/run/docker.sock").exists()
                assert not Path("/data").exists() and not Path("/app").exists()

            def test_no_keys():
                assert not [name for name in os.environ if "KEY" in name or "TOKEN" in name]

            def test_limits():
                limits = Path("/sys/fs/cgroup")
                assert (limits / "memory.max").read_text().strip() == str(512 * 1024**2)
                assert (limits / "memory.swap.max").read_text().strip() == "0"
                assert (limits / "pids.max").read_text().strip() == "128"
                assert (limits / "cpu.max").read_text().split() == ["100000", "100000"]

            @pytest.mark.parametrize("path", ["/entry.py", "/usr/x", "/home/x", "/x"])
            def test_locked_files(path):
                with pytest.raises(OSError):
                    open(path, "w")
        """
    )
    result = run_tests(repo)
    assert result.output == ""
    assert counts(result) == (8, 0, 0, 0)


@real
def test_original_folder_is_not_changed(make_repo):
    repo = make_repo(
        test_write="""
            import os
            from pathlib import Path

            def test_write():
                Path("new.txt").write_text("hi")
                for path in Path(".").glob("*.py"):
                    os.remove(path)
        """
    )
    before = {path: path.read_bytes() for path in repo.rglob("*")}
    assert run_tests(repo).status == "passed"
    assert {path: path.read_bytes() for path in repo.rglob("*")} == before


@real
def test_missing_package_is_named(make_repo):
    result = run_tests(make_repo(test_a="import numpy\n\ndef test_a():\n    pass\n"))
    assert result.status == "error"
    assert counts(result) == (0, 0, 1, 0)
    assert result.output.startswith("Could not import: numpy.")


@real
def test_no_tests_found(make_repo):
    result = run_tests(make_repo(shop="x = 1\n"))
    assert (result.status, result.output) == ("error", "No tests were found")


# before anything is sent


def names_in(archive):
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        return tar.getnames()


def test_secrets_and_links_are_not_copied(make_repo, tmp_path_factory):
    secret = tmp_path_factory.mktemp("outside") / "secret.txt"
    secret.write_text("secret")
    repo = make_repo(a="x = 1")
    for name in (".env", ".env.local", ".git/config", "venv/x.py", "sub/.env", "sub/b.txt"):
        (repo / name).parent.mkdir(exist_ok=True)
        (repo / name).write_text("secret")
    os.symlink(secret, repo / "link.txt")
    os.symlink(secret.parent, repo / "link_folder")

    assert names_in(sandbox.pack(repo)) == ["a.py", "sub/b.txt"]


def test_big_repo_is_refused(make_repo, monkeypatch):
    monkeypatch.setattr(sandbox, "MAX_CODE_BYTES", 5)
    with pytest.raises(SandboxError, match="too big"):
        run_tests(make_repo(a="x = 1234"))


@pytest.mark.parametrize(
    "path", ["../outside.py", "/etc/passwd", "--pdb", "-x", "::test_a", "gone.py", "a\0"]
)
def test_bad_test_path_is_refused(make_repo, path):
    with pytest.raises(SandboxError):
        run_tests(make_repo(a="x = 1"), path)


def test_missing_folder():
    with pytest.raises(SandboxError, match="no folder"):
        run_tests("/no/such/folder")


def test_sandbox_that_is_not_running(make_repo, monkeypatch):
    settings = SimpleNamespace(sandbox_url="http://127.0.0.1:9")
    monkeypatch.setattr(sandbox, "get_settings", lambda: settings)
    with pytest.raises(SandboxError, match="docker compose up -d"):
        run_tests(make_repo(a="x = 1"))


# reading the results


def report(**values):
    return f"lots of output\n{MARKER}{json.dumps(values)}\n"


def test_long_output_is_shortened():
    failures = [{"test": f"t::{n}", "text": "a" * 3_900 + f"end {n}"} for n in range(20)]
    result = read_output(report(exit_code=1, passed=2, failed=25, failures=failures))
    assert len(result.output) <= sandbox.MAX_OUTPUT_CHARS
    assert "t::0\n" in result.output and "end 0" in result.output
    assert "[...]" in result.output
    shown = result.output.count("t::")
    assert result.output.endswith(f"... and {25 - shown} more")


def test_one_failure_gets_all_the_space():
    failure = {"test": "t::a", "text": "x" * 3_800}
    result = read_output(report(exit_code=1, failed=1, failures=[failure]))
    assert "[...]" not in result.output


@pytest.mark.parametrize("output", ["", "crash", f"x\n{MARKER}not json", f"x\n{MARKER}[1]"])
def test_no_usable_report(output):
    result = read_output(output)
    assert result.status == "error"
    assert "without a report" in result.output


def test_pytest_that_could_not_start():
    result = read_output(report(exit_code=4))
    assert result.status == "error"
    assert "lots of output" in result.output


@real
def test_all_failing_tests_are_named(make_repo):
    """A fix is compared with these names, so the first 20 would not be enough."""
    repo = make_repo(
        test_a="""
            import pytest

            @pytest.mark.parametrize("n", range(65))
            def test_many(n):
                assert False
        """
    )
    result = run_tests(repo)
    assert result.failed == len(result.failed_tests) == 65
    assert "test_a.py::test_many[64]" in result.failed_tests


@real
def test_very_many_names_still_leave_room_for_the_report(make_repo):
    repo = make_repo(
        test_a="""
            import pytest

            @pytest.mark.parametrize("n", range(400), ids=lambda n: "x" * 200 + str(n))
            def test_many(n):
                assert False
        """
    )
    result = run_tests(repo)
    assert (result.status, result.failed) == ("failed", 400)
    assert 200 < len(result.failed_tests) < 400
