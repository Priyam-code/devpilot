"""Runs inside the test container: unpacks the code, runs pytest, reports back.

Arguments: the size of the code in bytes, the time limit in seconds, and
optionally which tests to run. The code arrives on stdin as a tar archive.

The report is one line of JSON after everything pytest printed. The repo's own code
runs in this container too, so it could fake the report. Nothing here is proof.
"""

import io
import json
import subprocess
import sys
import tarfile
import xml.etree.ElementTree as ET
from pathlib import Path

# backend/app/sandbox.py looks for this.
MARKER = "DEVPILOT-REPORT "

WORK = "/work"
RESULTS = Path("/tmp/results.xml")

MAX_FAILURES = 20
MAX_FAILURE_CHARS = 4_000
# Names are short, so there is room for many more of them. The sandbox service cuts
# off output that is too long, and the report must still fit.
MAX_NAMES_CHARS = 60_000


def main(size: str, seconds: str, *test_path: str) -> None:
    code = sys.stdin.buffer.read(int(size))
    with tarfile.open(fileobj=io.BytesIO(code)) as tar:
        tar.extractall(WORK, filter="data")

    command = [sys.executable, "-m", "pytest", "-v", "--tb=short", "--color=no"]
    command += ["-p", "no:cacheprovider", f"--junitxml={RESULTS}", *test_path]
    env = {
        "PATH": "/usr/local/bin:/usr/bin:/bin",
        "HOME": "/tmp",
        # So that the repo can be imported without installing it.
        "PYTHONPATH": f"{WORK}/src:{WORK}",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    report = {"exit_code": None, "timed_out": False}
    try:
        done = subprocess.run(
            command,
            cwd=WORK,
            env=env,
            stdin=subprocess.DEVNULL,
            stderr=subprocess.STDOUT,
            timeout=int(seconds),
        )
        report["exit_code"] = done.returncode
    except subprocess.TimeoutExpired:
        report["timed_out"] = True
    print(f"\n{MARKER}{json.dumps(report | read_results())}", flush=True)


def read_results() -> dict:
    """Count the results in pytest's XML file. It's missing if pytest was stopped."""
    counts = {"passed": 0, "failed": 0, "errors": 0, "skipped": 0}
    failures = []
    try:
        cases = list(ET.parse(RESULTS).iter("testcase"))
    except (OSError, ET.ParseError):
        cases = []
    for case in cases:
        problems = [part for part in case if part.tag in ("failure", "error")]
        if not problems:
            skipped = case.find("skipped") is not None
            counts["skipped" if skipped else "passed"] += 1
            continue
        failed = any(part.tag == "failure" for part in problems)
        counts["failed" if failed else "errors"] += 1
        name = "::".join(filter(None, (case.get("classname"), case.get("name"))))
        text = "\n".join(part.text or part.get("message", "") for part in problems)
        # The end of a traceback says what went wrong.
        failures.append({"test": name[:300], "text": text[-MAX_FAILURE_CHARS:]})
    names, size = [], 0
    for failure in failures:
        size += len(json.dumps(failure["test"]))
        if size > MAX_NAMES_CHARS:
            break
        names.append(failure["test"])
    return {**counts, "failures": failures[:MAX_FAILURES], "failed_tests": names}


if __name__ == "__main__":
    main(*sys.argv[1:])
