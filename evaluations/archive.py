"""Append-only trial directories. Scoring never runs during collection."""

from base64 import b64decode, b64encode
from dataclasses import asdict
from datetime import datetime, timezone
from importlib.metadata import version
import json
from pathlib import Path
import platform
import subprocess

from .runner import digest, execute
from .scenarios import Case, scenarios
from .stimulus import FixtureError


AGENTS = ("llm", "code")
ROOT = Path(__file__).resolve().parents[1]
SUITE_FILES = ("__init__.py", "__main__.py", "archive.py", "runner.py", "scenarios.py",
               "scoring.py", "stimulus.py", "PROTOCOL.md", "report.py")


def encode(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()


def write(path: Path, obj) -> str:
    data = encode(obj)
    with path.open("xb") as stream:
        stream.write(data)
    return digest(data)


def read(path: Path, expected_digest: str):
    data = path.read_bytes()
    if digest(data) != expected_digest:
        raise ValueError(f"Digest mismatch for {path.name}")
    return json.loads(data)


def source_identities():
    runtime = {p.relative_to(ROOT).as_posix(): digest(p.read_bytes())
               for p in (ROOT / "gaia_agent").rglob("*.py")}
    suite = {name: digest((ROOT / "evaluations" / name).read_bytes()) for name in SUITE_FILES}
    return dict(runtime=digest(encode(runtime)), suite=digest(encode(suite)),
                protocol=suite["PROTOCOL.md"])


def inputs(case: Case):
    return dict(asdict(case), files=[[name, b64encode(data).decode()] for name, data in case.files])


def restore_case(record):
    return Case(**dict(record, files=tuple((name, b64decode(content, validate=True))
                                           for name, content in record["files"])))


def design(seeds, repeats):
    if not seeds or len(set(seeds)) != len(seeds) or repeats < 1:
        raise ValueError("Use distinct seeds and at least one repeat.")
    conditions = {}
    for seed in seeds:
        for case in scenarios(seed):
            key = f"{seed}-{case.name}"
            if key in conditions:
                raise ValueError(f"Duplicate scenario {key}")
            conditions[key] = inputs(case)
    return dict(conditions=conditions, repeats=repeats, agents=AGENTS)


def cells(matrix):
    for key in sorted(matrix["conditions"]):
        for repeat in range(1, matrix["repeats"] + 1):
            # Neither agent always goes first.
            for agent in AGENTS if repeat % 2 else reversed(AGENTS):
                yield f"{key}-{agent}-{repeat}", key, agent, repeat


def record(output: Path, seeds, repeats, expected_runtime=None):
    """Snapshot the matrix before dispatch and seal every cell before any scoring."""
    from gaia_agent import __file__ as package_file

    if Path(package_file).resolve().parent != ROOT / "gaia_agent":
        raise RuntimeError("The package being tested does not belong to this checkout.")
    from gaia_agent.tools.python_executor import DOCKER, IMAGE, CLI_ENV, execute_python

    before = source_identities()
    if expected_runtime and before["runtime"] != expected_runtime:
        raise ValueError("The requested runtime and the source on disk differ.")
    if output.exists():
        raise FileExistsError("Choose a new trial directory.")
    # Avoid mistaking a missing local engine for a failed workflow.
    image_id = subprocess.check_output([*DOCKER, "image", "inspect", "--format={{.Id}}", IMAGE],
                                        env=CLI_ENV, text=True, timeout=15).strip()
    if execute_python("print(6 * 7)") != "42":
        raise RuntimeError("The offline Python workspace self-check failed.")
    matrix = design(seeds, repeats)
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    (output / "traces").mkdir()
    matrix_hash = write(output / "inputs.json", matrix)
    start = datetime.now(timezone.utc).isoformat()
    manifest = dict(**before, matrix=matrix_hash, seeds=seeds, start=start,
                    docker_image=image_id, python=platform.python_version(),
                    packages={name: version(name) for name in
                    ("langgraph", "openai", "httpx", "pydantic", "pillow")},
                    ffmpeg=subprocess.check_output(["ffmpeg", "-version"], text=True).splitlines()[0])
    manifest_hash = write(output / "manifest.json", manifest)
    records = {}
    for name, key, agent, _ in cells(matrix):
        case = restore_case(matrix["conditions"][key])
        try:
            trace = execute(case, agent)
            if trace["calls"] != len(trace["roles"]) or not trace["calls"]:
                raise FixtureError("Call accounting mismatch.")
        except Exception as exc:
            # Keep each failed cell. No automatic exclusion or replacement.
            trace = dict(stage="error", error=type(exc).__name__, detail=str(exc)[:500])
            print(f"{name} could not run ({type(exc).__name__})", flush=True)
        records[name] = write(output / "traces" / (name + ".json"), trace)
        if len(records) % 32 == 0:
            print(f"Recorded {len(records)} trials", flush=True)
    if source_identities() != before:
        raise ValueError("Sources changed during collection. The run is invalid.")
    index = dict(manifest=manifest_hash, records=records, end=datetime.now(timezone.utc).isoformat())
    seal = write(output / "frozen.json", index)
    (output / "SHA256").write_text(seal + "\n")
    print(f"Frozen {len(records)} trials in {output} ({seal})", flush=True)


def verify(output: Path):
    """Reject partial, modified or incompatible archives, even during a later comparison."""
    index = read(output / "frozen.json", (output / "SHA256").read_text().strip())
    manifest = read(output / "manifest.json", index["manifest"])
    if manifest["suite"] != source_identities()["suite"]:
        raise ValueError("Use the original suite to read this run.")
    matrix = read(output / "inputs.json", manifest["matrix"])
    if tuple(matrix["agents"]) != AGENTS or matrix["repeats"] < 1:
        raise ValueError("Both agents and every repeat are required.")
    names = {name for name, *_ in cells(matrix)}
    actual = {p.stem for p in (output / "traces").glob("*.json")}
    if not names or names != set(index["records"]) or names != actual:
        raise ValueError("Incomplete or unexpected trial set.")
    for name in names:
        read(output / "traces" / (name + ".json"), index["records"][name])
    return manifest, matrix, index
