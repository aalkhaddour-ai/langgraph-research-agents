"""Run one Python program in a disposable, offline local Docker container."""

import base64
import json
import os
import re
import selectors
import subprocess
from time import monotonic
from uuid import uuid4

from .failures import ToolFailure
from .sandbox_packages import BUNDLES, wheels

IMAGE = "python:3.12.16-slim-bookworm"
TIMEOUT = 15
MAX_OUTPUT = 32_000
# Ignore host Docker contexts, proxy settings, credentials and model API keys.
DOCKER = ["docker", "--host=unix:///var/run/docker.sock"]
CLI_ENV = {
    "PATH": "/usr/local/bin:/usr/bin:/bin",
    "HOME": "/nonexistent",
    "DOCKER_CONFIG": "/nonexistent",
}

# Only the container interprets the payload. Its working directory is a tmpfs.
BOOTSTRAP = """
import base64, json, os, pathlib, subprocess, sys
payload = json.load(sys.stdin)
if payload.get("wheels"):
    os.mkdir(".wheels")
    for name, data in payload["wheels"].items():
        pathlib.Path(".wheels", name).write_bytes(base64.b64decode(data))
    subprocess.run([sys.executable, "-I", "-B", "-m", "pip", "--isolated",
                    "install", "--no-index", "--no-deps", "--no-cache-dir", "--no-compile",
                    "--target=.packages", *map(str, pathlib.Path(".wheels").glob("*.whl"))],
                   env={"TMPDIR": "/work"}, stdout=subprocess.DEVNULL, check=True)
for name, data in payload["files"].items():
    pathlib.Path(name).write_bytes(base64.b64decode(data))
pathlib.Path(".task.py").write_text(payload["code"], encoding="utf-8")
os.dup2(1, 2)
entry = "import sys,runpy; sys.path.append('/work/.packages'); "
entry += "runpy.run_path('.task.py',run_name='__main__')"
os.execv(sys.executable, ["python", "-I", "-B", "-u", "-c", entry])
"""


def _payload(code: str, files: dict[str, bytes], package=None) -> bytes:
    """Only plain file names are allowed. Never resolve a path on the host."""
    if not isinstance(code, str) or not code.strip() or len(code) > 65_536:
        raise ValueError("Provide a Python program of at most 65536 characters.")
    if not isinstance(files, dict) or len(files) > 16:
        raise ValueError("Provide at most 16 input files.")
    size = 0
    encoded = {}
    for name, data in files.items():
        if not isinstance(name, str) or not re.fullmatch(r"\w[\w .-]{0,119}", name):
            raise ValueError("Use simple input file names without directories.")
        if not isinstance(data, bytes) or (size := size + len(data)) > 8 * 1024**2:
            raise ValueError("Provide at most 8 MiB of file data.")
        encoded[name] = base64.b64encode(data).decode("ascii")
    payload = {"code": code, "files": encoded}
    if package:
        payload["wheels"] = {name: base64.b64encode(data).decode("ascii")
                             for name, data in wheels(package).items()}
    return json.dumps(payload).encode()


def _exchange(process, payload: bytes, *, wall_time=None) -> str:
    """Stream both ways so blocking input or unlimited output cannot stall a run."""
    deadline = monotonic() + (TIMEOUT if wall_time is None else wall_time)
    remaining = memoryview(payload)
    output = bytearray()
    with selectors.DefaultSelector() as streams:
        streams.register(process.stdin, selectors.EVENT_WRITE)
        streams.register(process.stdout, selectors.EVENT_READ)
        streams.register(process.stderr, selectors.EVENT_READ)
        while streams.get_map():
            timeout = deadline - monotonic()
            if timeout <= 0 or not (ready := streams.select(timeout)):
                raise TimeoutError
            for key, _ in ready:
                if key.fileobj is process.stdin:
                    sent = os.write(key.fd, remaining[:4096])
                    remaining = remaining[sent:]
                    if not remaining:
                        streams.unregister(process.stdin)
                        process.stdin.close()
                    continue
                chunk = os.read(key.fd, 4096)
                if not chunk:
                    streams.unregister(key.fileobj)
                elif key.fileobj is process.stderr:
                    # The bootstrap merges script output. Docker warnings may mean
                    # the daemon could not apply the requested resource limits.
                    raise ToolFailure("sandbox_unavailable", f"Check local Docker limits and the {IMAGE} image.")
                else:
                    output.extend(chunk)
                    if len(output) > MAX_OUTPUT:
                        raise ValueError("Python output exceeded the limit. Print fewer values.")
    if process.wait(timeout=deadline - monotonic()) != 0:
        if b"ModuleNotFoundError:" in output:
            raise ToolFailure("module_missing", "Python module unavailable in this sandbox.",
                              capabilities=BUNDLES)
        raise ToolFailure("execution_failed", "Python execution failed in the container.")
    return output.decode("utf-8", errors="replace").strip()


def execute_python(code: str, files: dict[str, bytes] | None = None, *, package=None, timeout=None) -> str:
    """Run Python with optional task bytes and a reviewed offline package bundle.

    Requires a local Docker daemon and a preinstalled image. Code and data enter
    via stdin. No host files are mounted and there is no local execution fallback.
    """
    # A sleeping or I/O-bound attachment can need more wall time. Docker's
    # CPU quota, memory limit, isolated filesystem and network stay unchanged.
    if timeout is not None and (type(timeout) is not int or not 1 <= timeout <= 90):
        raise ValueError("Invalid sandbox wall time.")
    payload = _payload(code, {} if files is None else files, package)
    name = f"gaia-{uuid4().hex}"
    command = [
        *DOCKER, "run", "--rm", "--name", name, "--pull=never", "--interactive",
        "--network=none", "--read-only", "--cap-drop=ALL", "--user=65534:65534",
        "--security-opt=no-new-privileges", "--log-driver=none", "--ipc=none",
        "--memory=256m", "--memory-swap=256m", "--cpus=1", "--pids-limit=32",
        "--ulimit=cpu=10:10", "--ulimit=nofile=64:64",
        "--tmpfs=/work:rw,noexec,nosuid,nodev,size=32m,mode=1777", "--workdir=/work",
        "--entrypoint=python", IMAGE, "-I", "-B", "-c", BOOTSTRAP,
    ]
    try:
        with subprocess.Popen(
            command, env=CLI_ENV, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, bufsize=0,
        ) as process:
            try:
                if timeout is not None:
                    return _exchange(process, payload, wall_time=timeout)
                return _exchange(process, payload)
            finally:
                if process.returncode is None:
                    # Killing the client alone can leave a running container behind.
                    process.kill()
                    subprocess.run(
                        [*DOCKER, "rm", "--force", name], env=CLI_ENV, timeout=4,
                        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL, check=False,
                    )
    except (TimeoutError, subprocess.TimeoutExpired):
        raise ToolFailure("timeout", "Python execution timed out.") from None
    except OSError:
        raise ToolFailure("sandbox_unavailable", f"Python requires local Docker with the {IMAGE} image.") from None
