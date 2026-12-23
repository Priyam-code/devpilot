"""The sandbox helper: runs a repo's tests in a new, locked-down container.

This is the only service with the Docker socket. Whoever has that socket controls
the whole computer, so keep this small: callers send code and choose which tests to
run. They can't choose the image, the command, the limits or any folder to share.
"""

import logging
import threading
from contextlib import asynccontextmanager
from typing import Annotated

import docker
from docker.errors import DockerException, NotFound
from docker.types import LogConfig
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.concurrency import run_in_threadpool
from requests.exceptions import RequestException

logger = logging.getLogger("uvicorn.error")

IMAGE = "devpilot-test-image"
LABEL = "devpilot.sandbox"

MAX_SECONDS = 60
# Starting the container and reporting back. After this it is killed from outside.
EXTRA_SECONDS = 15
MAX_CODE_BYTES = 50_000_000
MAX_OUTPUT_BYTES = 200_000

LIMITS = {
    "network_mode": "none",
    "mem_limit": "512m",
    "memswap_limit": "512m",  # The same as the memory, so there is no swap.
    "nano_cpus": 1_000_000_000,  # 1 CPU
    "pids_limit": 128,  # Processes and threads
    "user": "1000:1000",
    "cap_drop": ["ALL"],  # No special powers
    "security_opt": ["no-new-privileges"],  # and no way to get them back.
    "read_only": True,
    # The only places it can write to. They are in memory, and count towards it.
    "tmpfs": {
        "/work": "size=100m,uid=1000,gid=1000,mode=700",
        "/tmp": "size=50m,uid=1000,gid=1000,mode=700",
    },
    # Code that prints forever can't fill the disk.
    "log_config": LogConfig(type="json-file", config={"max-size": "2m", "max-file": "1"}),
}

# Two runs at a time. Others wait.
slots = threading.Semaphore(2)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Remove containers that were left behind if this service was stopped."""
    for container in test_containers():
        logger.warning("Removing leftover container %s", container.short_id)
        remove(container)
    yield


app = FastAPI(title="DevPilot sandbox", lifespan=lifespan)


@app.get("/health")
def health() -> dict[str, int]:
    """Count the test containers that exist right now."""
    return {"test_containers": len(test_containers())}


@app.post("/run")
async def run(
    request: Request,
    seconds: Annotated[int, Query(ge=1, le=MAX_SECONDS)] = MAX_SECONDS,
    test_path: str | None = None,
) -> dict[str, str]:
    """Run the tests of the code in the body, a tar archive. Returns the output."""
    code = await request.body()
    if len(code) > MAX_CODE_BYTES:
        raise HTTPException(413, "The code is too big")
    try:
        output = await run_in_threadpool(run_container, code, seconds, test_path)
    except (DockerException, RequestException) as exc:
        logger.exception("The test container could not run")
        raise HTTPException(502, f"Docker problem: {type(exc).__name__}") from exc
    return {"output": output[-MAX_OUTPUT_BYTES:].decode("utf-8", "replace")}


def run_container(code: bytes, seconds: int, test_path: str | None) -> bytes:
    command = [str(len(code)), str(seconds)]
    if test_path:
        command.append(test_path)
    with slots:
        container = docker.from_env().containers.create(
            IMAGE, command, stdin_open=True, labels=[LABEL], **LIMITS
        )
        try:
            # The code is sent through stdin, so no folder is ever shared.
            stdin = container.attach_socket(params={"stdin": 1, "stream": 1})
            container.start()
            try:
                stdin._sock.settimeout(EXTRA_SECONDS)
                stdin._sock.sendall(code)
            except OSError:
                logger.warning("The container stopped before it had all the code")
            try:
                container.wait(timeout=seconds + EXTRA_SECONDS)
            except RequestException:
                logger.warning("Container %s did not stop by itself", container.short_id)
                container.kill()
            return container.logs()
        finally:
            # Always runs: after success, a timeout or any error.
            remove(container)


def test_containers() -> list:
    return docker.from_env().containers.list(all=True, filters={"label": LABEL})


def remove(container) -> None:
    try:
        container.remove(force=True, v=True)
    except NotFound:
        pass
