"""One disposable Python environment per question, shared across code steps.

Only separate, empty downloaders contact PyPI and Debian. They receive validated
package names and return binary archives. The offline container installs these
and runs each program in a fresh interpreter. Retain the resolved archives with
the run for network-free replay.
"""

import json
import re
import subprocess
from contextlib import suppress
from uuid import uuid4

from . import native_packages
from .failures import ToolFailure
from .python_executor import CLI_ENV, DOCKER, IMAGE, _exchange, _payload

# No bind mounts, host credentials, implicit image pulls or Docker logging.
_LIMITS = [
    "--rm", "--pull=never", "--read-only", "--cap-drop=ALL", "--user=65534:65534",
    "--security-opt=no-new-privileges", "--log-driver=none", "--ipc=none",
    "--memory=768m", "--memory-swap=768m", "--cpus=1", "--pids-limit=32",
    "--ulimit=cpu=15:15", "--ulimit=nofile=64:64",
    "--tmpfs=/work:rw,noexec,nosuid,nodev,size=256m,mode=1777", "--workdir=/work",
    "--env=TMPDIR=/work", "--env=HOME=/work", "--env=OPENBLAS_NUM_THREADS=1",
    "--entrypoint=python",
]
_REQUIREMENT = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9._-]{0,99}(?:==[0-9][a-zA-Z0-9._!+-]{0,49})?")
WheelCache = dict[tuple[str, ...], bytes]
_CACHE_LIMIT = 128 * 1024**2

# The probe emits one JSON line. Append a second in the same offline process
# for an explicit workspace inspection. Never follow links or read file data.
_INSPECT = native_packages.PROBE + """
files = []
truncated = False
with os.scandir(".") as entries:
    for entry in entries:
        name = entry.name
        if name.startswith(".") or name == "inputs.json" or not entry.is_file(follow_symlinks=False):
            continue
        if len(files) == 16:
            truncated = True
            break
        if len(name) > 96 or not name.isprintable():
            truncated = True
            continue
        files.append(name)
print(json.dumps(dict(python=sys.version.split()[0], cwd=os.getcwd(), files=sorted(files),
                      files_truncated=truncated, free_bytes=shutil.disk_usage(".").free)))
"""

# Resolve dependencies for the exact target Python
# and platform. No source builds, pip config, model-provided URLs or flags.
_DOWNLOAD = """
import pathlib, subprocess, sys, tarfile
status = subprocess.call([sys.executable, "-I", "-B", "-m", "pip", "--isolated",
    "download", "--only-binary=:all:", "--index-url=https://pypi.org/simple",
    "--no-cache-dir", "--disable-pip-version-check", "--no-input",
    "--retries=1", "--timeout=10", *sys.argv[1:]], stdout=subprocess.DEVNULL,
    stderr=subprocess.DEVNULL)
wheels = sorted(pathlib.Path.cwd().glob("*.whl"))
if status or not 1 <= len(wheels) <= 32 or sum(f.stat().st_size for f in wheels) > 96 * 1024**2:
    sys.exit(1)
# Wheel filenames begin with normalized distribution and version components.
print(" ".join("==".join(f.name.split("-")[:2]).replace("_", "-") for f in wheels), flush=True)
with tarfile.open(fileobj=sys.stdout.buffer, mode="w|") as archive:
    for wheel in wheels:
        archive.add(wheel, arcname=wheel.name)
"""

# Unpack inside the offline container only. Keep native libraries on a separate
# tmpfs where Python can map their executable sections. /work stays noexec.
_INSTALL = """
import os, pathlib, subprocess, sys, tarfile, tempfile
os.dup2(1, 2)
sys.stdin.buffer.readline()  # Resolved pins, already recorded by the host.
with tempfile.TemporaryDirectory(dir="/site") as tmp:
    with tarfile.open(fileobj=sys.stdin.buffer, mode="r|") as archive:
        archive.extractall(tmp, filter="data")
    os.environ["TMPDIR"] = tmp
    for package in pathlib.Path(tmp).glob("*.deb"):
        subprocess.run(["/usr/bin/dpkg-deb", "--extract", package, "/site/native"],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    if wheels := list(pathlib.Path(tmp).glob("*.whl")):
        subprocess.run([sys.executable, "-I", "-B", "-m", "pip", "--isolated",
            "install", "--no-index", "--no-deps", "--no-cache-dir", "--no-compile",
            "--target=/site", "--upgrade", *map(str, wheels)],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
"""

# Report the failing program line and safe identifiers, never the traceback,
# exception message, receiver value or partial output.
_RUN = native_packages.PATHS + r"""
import base64, json, os, pathlib, re, runpy, sys, traceback
os.dup2(os.open(os.devnull, os.O_WRONLY), 2)
request = json.load(sys.stdin)
root = pathlib.Path.cwd()
# A scratch file may persist, but host-bound files have exactly one execution scope.
for name in request.get("previous", []):
    (root / name).unlink(missing_ok=True)
bound = {}
for name, data in request["files"].items():
    path = root / name
    path.unlink(missing_ok=True)
    path.write_bytes(base64.b64decode(data))
    bound[str(path)] = name
program = root / ".step.py"
program.unlink(missing_ok=True)
program.write_text(request["code"], encoding="utf-8")
opened = set()

def track_open(event, args):
    # An open event is diagnostic evidence of access, never proof of coverage.
    if event == "open" and isinstance(args[0], (str, bytes)) and args[2] & os.O_ACCMODE != os.O_WRONLY:
        name = bound.get(os.path.abspath(os.fsdecode(args[0])))
        if name:
            opened.add(name)

if "audit" in request:
    sys.addaudithook(track_open)
try:
    runpy.run_path(str(program), run_name="__main__")
except Exception as error:
    line = next((f.lineno for f in reversed(traceback.extract_tb(error.__traceback__))
                 if f.filename == str(program)), 0)
    if isinstance(error, SyntaxError) and error.filename == str(program):
        line = error.lineno or line
    name = error.name if isinstance(error, (ImportError, NameError, AttributeError)) else ""
    if type(name) is not str or not re.fullmatch(r"[\w.]{1,80}", name):
        name = ""
    parts = name.split(".") if isinstance(error, ImportError) else [name]
    if not all(part.isidentifier() for part in parts):
        name = ""
    # Exact type identity keeps subclass names and user-defined reprs private.
    receiver = type(error.obj) if isinstance(error, AttributeError) and name else None
    safe = (dict, list, tuple, str, int, float, bool, bytes, set, frozenset, type(None))
    owner = next((t.__name__ for t in safe if receiver is t), "")
    kind = type(error).__name__
    print(f"\n__GAIA_ERROR__ {kind if kind.isidentifier() else 'Exception'} {line} {name} {owner}".rstrip())
finally:
    for name in bound:
        pathlib.Path(name).unlink(missing_ok=True)
    if "audit" in request:
        print("\n" + request["audit"] + json.dumps(sorted(opened)))
"""


def _remove(name: str) -> None:
    """Kill the container itself. Stopping a Docker client alone is insufficient."""
    with suppress(OSError, subprocess.TimeoutExpired):
        subprocess.run([*DOCKER, "rm", "--force", name], env=CLI_ENV, timeout=4,
                       stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL)


def _start(name: str, *args: str, timeout: int) -> bytes:
    """Run trusted setup commands only. Keep daemon and pip diagnostics private."""
    try:
        result = subprocess.run([*DOCKER, "run", "--name", name, *_LIMITS, *args],
                                env=CLI_ENV, timeout=timeout, stdin=subprocess.DEVNULL,
                                capture_output=True)
        if result.stderr or result.returncode in (125, 126, 127):
            raise OSError
        if result.returncode:
            raise ToolFailure("install_failed", "Check package names, versions, binary availability and size.")
        return result.stdout
    except subprocess.TimeoutExpired:
        _remove(name)
        raise ToolFailure("timeout", "Python environment setup timed out.") from None
    except OSError:
        _remove(name)
        raise ToolFailure("sandbox_unavailable", f"Check local Docker limits and the {IMAGE} image.") from None
    except KeyboardInterrupt:
        _remove(name)
        raise


def _requirements(packages: list[str]) -> tuple[str, ...]:
    """Permit package names or exact pins, excluding paths, URLs and installer options."""
    if not isinstance(packages, list) or not 1 <= len(packages) <= 32 or not all(
        isinstance(p, str) and (_REQUIREMENT.fullmatch(p) or native_packages.REQUIREMENT.fullmatch(p))
        for p in packages
    ):
        raise ToolFailure("invalid_dependency", "Use 1–32 PyPI or deb: names, optionally pinned with ==.")
    return tuple(sorted(packages))


def _probe_request(commands, modules) -> bytes:
    """Accept bounded lists of executable names and top-level imports only."""
    for names, pattern in ((commands, r"[a-zA-Z0-9][a-zA-Z0-9._+-]{0,99}"),
                           (modules, r"[a-zA-Z_][a-zA-Z0-9_]{0,99}")):
        if not isinstance(names, (list, tuple)) or len(names) > 32 or not all(
            isinstance(n, str) and re.fullmatch(pattern, n) for n in names
        ):
            raise ToolFailure("invalid_dependency", "Use simple command names and top-level imports.")
    return json.dumps(dict(commands=commands, modules=modules)).encode()


class PythonWorkspace:
    """Keep /work and installed packages for one task. Always close in finally.

    With wheels supplied (including an empty cache), only recorded pin sets can
    be installed. The replay path never launches a networked downloader.
    """

    def __init__(self, *, wheels: WheelCache | None = None):
        self.wheels = {} if wheels is None else wheels
        self._offline = wheels is not None
        self._name = None
        self._previous_inputs = []
        self.opened_inputs: set[str] = set()

    def close(self) -> None:
        """Discard task files and processes, retaining only the replay cache."""
        if self._name:
            _remove(self._name)
            self._name = None
        self._previous_inputs = []
        self.opened_inputs.clear()

    def _execute(self, script: str, payload: bytes) -> str:
        """Send bytes on stdin and reuse the existing bounded Docker I/O loop."""
        if not self._name:
            name = f"gaia-code-{uuid4().hex}"
            _start(name, "--detach", "--network=none",
                   "--tmpfs=/site:rw,exec,nosuid,nodev,size=384m,mode=1777",
                   IMAGE, "-I", "-B", "-c", "import time; time.sleep(3600)", timeout=10)
            self._name = name
        command = [*DOCKER, "exec", "--interactive", self._name, "python", "-I", "-B", "-u", "-c", script]
        try:
            with subprocess.Popen(command, env=CLI_ENV, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=subprocess.PIPE, bufsize=0) as process:
                try:
                    return _exchange(process, payload)
                finally:
                    if process.returncode is None:
                        process.kill()
                        self.close()
        except (TimeoutError, subprocess.TimeoutExpired):
            raise ToolFailure("timeout", "Python timed out. Workspace reset.") from None
        except OSError:
            self.close()
            raise ToolFailure("sandbox_unavailable", "Python workspace unavailable.") from None
        except ToolFailure:
            raise
        except ValueError:
            raise ToolFailure("size_limit", "Python output exceeded 32 KB. Workspace reset.") from None

    def probe(self, *, commands=(), modules=()) -> dict:
        """Report command paths and top-level module availability inside the offline container."""
        return json.loads(self._execute(native_packages.PROBE, _probe_request(commands, modules)))

    def inspect(self, *, modules=(), commands=()) -> dict:
        """Check tools, Python version, free space and up to 16 visible files in /work."""
        reply = self._execute(_INSPECT, _probe_request(commands, modules))
        tools, status = reply.splitlines()
        return json.loads(tools) | json.loads(status)

    def install(self, packages: list[str]) -> list[str]:
        """Resolve one archive at a time so partial installations cannot escape replay."""
        pins = _requirements(packages)
        native = pins[0].startswith("deb:")
        if any(pin.startswith("deb:") != native for pin in pins):
            raise ToolFailure("invalid_dependency", "Request PyPI wheels and deb: packages separately.")
        archive = self.wheels.get(pins)
        if archive is None:
            if self._offline:
                raise ToolFailure("dependency_missing", "No recorded wheels or archives for these package versions.")
            downloader = native_packages.DOWNLOAD if native else _DOWNLOAD
            archive = _start(f"gaia-packages-{uuid4().hex}", "--network=bridge",
                             IMAGE, "-I", "-B", "-c", downloader, *pins, timeout=60)
            header = archive[:8192].partition(b"\n")[0]
            pins = _requirements(header.decode("ascii", errors="replace").split())
            if sum(map(len, self.wheels.values())) + len(archive) > _CACHE_LIMIT:
                raise ToolFailure("size_limit", "Question exceeded the 128 MiB package cache.")
        try:
            self._execute(_INSTALL, archive)
        except ToolFailure as exc:
            if exc.code != "execution_failed":
                raise
            raise ToolFailure("install_failed", "Offline package installation failed. Check size limits.") from None
        self.wheels[pins] = archive
        return list(pins)

    def run(self, code: str, files: dict[str, bytes] | None = None) -> str:
        """Run arbitrary Python. Local files persist, Python variables do not."""
        try:
            payload = _payload(code, {} if files is None else files)
        except ValueError as exc:
            raise ToolFailure("invalid_input", str(exc)) from None
        self.opened_inputs.clear()
        audit = uuid4().hex if files and "inputs.json" in files else None
        if self._previous_inputs or audit:
            envelope = json.loads(payload)
            envelope["previous"] = self._previous_inputs
            if audit:
                envelope["audit"] = audit
            payload = json.dumps(envelope).encode()
        self._previous_inputs = list(files or {})
        output = self._execute(_RUN, payload)
        if audit:
            output, marker, report = output.rpartition(audit)
            if not marker:
                raise ToolFailure("execution_failed", "Python input audit did not finish.")
            opened = json.loads(report)
            if not isinstance(opened, list) or not all(isinstance(name, str) and name in files for name in opened):
                raise ToolFailure("execution_failed", "Invalid Python input audit.")
            self.opened_inputs.update(opened)
            output = output.rstrip()
        error = re.search(r"(?:^|\n)__GAIA_ERROR__ (\w+) (\d+)(?: ([\w.]+)(?: (\w+))?)?$", output)
        if error:
            kind, line, name, receiver = error.groups()
            reason = "module_missing" if kind == "ModuleNotFoundError" else "execution_failed"
            suffix = f" ({name[:80]})" if name else ""
            if kind == "AttributeError" and receiver:
                suffix = f" ({receiver[:24]} has no attribute {name[:80]})"
            raise ToolFailure(reason, f"{kind[:60]} at line {line[:6]}{suffix}.")
        return output
