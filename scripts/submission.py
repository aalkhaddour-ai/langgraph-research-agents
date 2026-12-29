"""Offline release preparation. No networking, model calls, login or submission."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from zipfile import ZipFile, ZIP_DEFLATED

from gaia_agent.benchmark.datasets import child, checksum
from gaia_agent.benchmark.integrity import check_search
from scripts.local_data import RESULTS, SETS, check_lock, lines, put
from scripts.prepare_gaia import PROJECT, agent_digest, digest, fingerprint
from scripts.run_trials import read_inputs

COUNTS = {1: 93, 2: 159, 3: 49}
CANDIDATE = RESULTS / SETS["course"]["run"]
RELEASES = PROJECT / "releases"
PROFILE = "gpt-code-on"


def stage_test(source, root):
    """Project only the question columns of an authorized local GAIA 2023/test mirror."""
    from pyarrow.parquet import ParquetFile

    tasks, levels = [], {}
    for level, count in COUNTS.items():
        table = ParquetFile(child(source, f"metadata.level{level}.parquet"))
        rows = table.read(columns=["task_id", "Question", "file_name"]).to_pylist()
        if len(rows) != count:
            raise ValueError(f"Incorrect number of questions at level {level}")
        for row in rows:
            tid = row["task_id"]
            tasks.append(dict(task_id=tid, question=row["Question"], file_name=row["file_name"] or ""))
            levels[tid] = level
    if root.exists() or root.is_symlink():
        raise ValueError("Use a fresh destination")
    root.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root.parent) as tmp:
        folder = Path(tmp) / "trial"
        inputs = folder / "inputs"
        inputs.mkdir(parents=True)
        put(inputs / "questions.json", tasks)
        for name in {q["file_name"] for q in tasks if q["file_name"]}:
            if not re.fullmatch(r"[a-zA-Z0-9_-]+\.[a-zA-Z0-9]+", name) or name == "questions.json":
                raise ValueError("Invalid attachment name")
            shutil.copyfile(child(source, name), inputs / name)
        _, hashes = read_inputs(folder)
        put(folder / "input-checksums.json", hashes)
        put(folder / "test.json", dict(split="2023/test", levels=levels, agent_sha256=agent_digest(),
                                       inputs=checksum(folder / "input-checksums.json")))
        folder.rename(root)


def prediction(root, index, task):
    """Select a single predeclared profile. No score, references or alternate attempts are read."""
    path = child(root, f"attempts/{PROFILE}/{index:02}.json")
    row = json.loads(path.read_bytes())
    expected = dict(task_id=task["task_id"], index=index, agent="code", backend="gpt", mode="on",
                    model="gpt-5.6-luna", vision_model="gpt-5.6-luna", answer_mode="review",
                    search_provider="tavily", verify_answer=True, cache_cleared=True)
    if any(row.get(k) != v for k, v in expected.items()) or row.get("disabled_features"):
        raise ValueError(f"Unexpected task or settings at {index}")
    answer = row["answer"]
    if row["error"] or not isinstance(answer, str) or not answer.strip():
        raise ValueError(f"Missing prediction or outage at {index}")
    # The experiment runner archives sources in the method trace. Do not
    # silently substitute an empty list if an attempt has no audit trail.
    web = row["method_trace"]["web"]
    urls = sorted({url for obs in web if not obs["failed"] for url in obs["urls"]})
    check_search(answer, urls)
    return dict(task_id=row["task_id"], answer=answer.strip(), sources=urls)


def export_test(root, output):
    """Validate identities, attachment lock and coverage before writing only two fields."""
    meta = json.loads(child(root, "test.json").read_bytes())
    if (meta["split"] != "2023/test" or meta["agent_sha256"] != agent_digest()
            or meta["inputs"] != checksum(child(root, "input-checksums.json"))):
        raise ValueError("Test source or input lock changed")
    tasks, _ = read_inputs(root)
    if (set(meta["levels"]) != {t["task_id"] for t in tasks}
            or Counter(meta["levels"].values()) != COUNTS):
        raise ValueError("Wrong test coverage")
    rows = [prediction(root, i, task) for i, task in enumerate(tasks)]
    if output.exists() or output.is_symlink():
        raise ValueError("Use a fresh output file")
    output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        path = Path(tmp) / "submission.jsonl"
        lines(path, (dict(task_id=r["task_id"], model_answer=r["answer"]) for r in rows))
        path.rename(output)


def git(*args):
    return subprocess.check_output(["git", *args], cwd=PROJECT)


def space_header(commit):
    """Keep deployment metadata in the exported Space README, using the selected revision."""
    config = "deploy/huggingface/space.yaml"
    if git("ls-tree", "--name-only", commit, "--", config).strip():
        settings = git("show", f"{commit}:{config}").decode().strip()
        return f"---\n{settings}\n---"

    # Frozen submissions predate the separate Space settings file.
    readme = git("show", f"{commit}:README.md").decode()
    header = re.match(r"\A---\n.+?\n---(?=\n|$)", readme, re.DOTALL)
    if not header:
        raise ValueError("This revision has no Hugging Face Space configuration")
    return header.group()


def source_zip(revision, output):
    """Export a tracked runtime allowlist, without Git history or any working-tree files."""
    commit = git("rev-parse", "--verify", revision + "^{commit}").decode().strip()
    header = space_header(commit)
    package = sorted(Path(f) for f in git("ls-tree", "-r", "--name-only", commit, "gaia_agent").decode().splitlines()
                     if f.endswith(".py"))
    extra = ["app.py", "evaluate.py", "requirements.txt", "requirements-evaluation.txt", "pyproject.toml",
             "scripts/run_trials.py", "scripts/trial_trace.py", "scripts/prepare_gaia.py"]
    hashes = []
    with ZipFile(output, "x", ZIP_DEFLATED) as z:
        for path in package:
            data = git("show", f"{commit}:{path}")
            hashes.append(f"{path.relative_to('gaia_agent')} {digest(data)}")
            z.writestr(str(path), data)
        for name in extra:
            z.writestr(name, git("show", f"{commit}:{name}"))
        z.writestr("README.md", f"{header}\n\n# GAIA Agent\n\nSource revision {commit}.\n\n"
                   "The Space hosts the basic and LLM demos. The Code agent runs locally with Docker. "
                   "Use Python 3.12 and install requirements.txt plus requirements-evaluation.txt. "
                   "Local media processing uses FFmpeg, ffprobe and a JavaScript runtime. "
                   "Supply credentials privately and use an authorized, locked course manifest. "
                   "Each run may incur costs. Nothing is submitted by the command below.\n\n"
                   "\x60\x60\x60sh\npython -m scripts.run_trials TRIAL gpt --agent code --mode on "
                   "--gpt-model gpt-5.6-luna --project-key --search-provider tavily --trace-methods --trace-io\n\x60\x60\x60\n")
    return commit, fingerprint(hashes)


def course(root, destination):
    """Build the private local CLI input and a separate, non-sendable wire preview."""
    protocol = json.loads((PROJECT / "docs/gaia-level1-split.json").read_bytes())
    meta = json.loads((root / "split.json").read_bytes())
    if meta.get("cohort") != "course" or not (root / "input-checksums.json").is_file():
        raise ValueError("Expected a sealed course trial")
    tasks, _ = read_inputs(root)
    if fingerprint(sorted(t["task_id"] for t in tasks)) != protocol["regression_sha256"]:
        raise ValueError("Wrong course manifest")
    check_lock(root, "predictions.sha256")
    locked = {line.split("  ", 1)[1] for line in (root / "predictions.sha256").read_text().splitlines()}
    if not {f"attempts/{PROFILE}/{i:02}.json" for i in range(len(tasks))} <= locked:
        raise ValueError("Unsealed course predictions")
    candidates = [prediction(root, i, task) for i, task in enumerate(tasks)]
    if destination.exists() or destination.is_symlink():
        raise ValueError("Choose a fresh package directory")
    destination.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        out = Path(tmp) / "candidate"
        out.mkdir()
        revision, source_hash = source_zip((root / "revision").read_text().strip(), out / "source.zip")
        if source_hash != meta["agent_sha256"]:
            raise ValueError("The package does not match the measured revision")
        put(out / "reviewed-run.json", [dict(r, question=t["question"]) for r, t in zip(candidates, tasks)])
        put(out / "preview.json", dict(username="<pending>", agent_code="<pending Space code URL>",
            answers=[dict(task_id=r["task_id"], submitted_answer=r["answer"]) for r in candidates]))
        put(out / "manifest.json", dict(revision=revision, agent_sha256=source_hash, profile=PROFILE,
            model="gpt-5.6-luna", effort="low", review=True, search="tavily", count=len(tasks),
            files={p.name: checksum(p) for p in out.iterdir()}))
        out.rename(destination)


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("course").add_argument("--out", type=Path, default=RELEASES / "course")
    commands.add_parser("source").add_argument("--out", type=Path, default=RELEASES / "current.zip")
    stage = commands.add_parser("stage-test")
    stage.add_argument("mirror", type=Path)
    stage.add_argument("trial", type=Path)
    export = commands.add_parser("export-test")
    export.add_argument("trial", type=Path)
    export.add_argument("--out", type=Path, default=RELEASES / "submission.jsonl")
    args = parser.parse_args()
    if args.action == "course":
        course(CANDIDATE, args.out)
    elif args.action == "source":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        print(*source_zip("HEAD", args.out))
    elif args.action == "stage-test":
        stage_test(args.mirror, args.trial)
    else:
        export_test(args.trial, args.out)


if __name__ == "__main__":
    main()
