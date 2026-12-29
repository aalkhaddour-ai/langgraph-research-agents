"""Stage disjoint GAIA cohorts and seal predictions before scoring.

Only preparation and scoring need dataset access. Workers get question text and
original attachments. Only the explicit final stage exports reserved inputs.
See docs/unseen-evaluation.md for the two commands and the split policy.
"""

import argparse
import hashlib
import io
import json
import os
import re
import sys
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

# Keep the release, ID ranking and exclusions fixed across model comparisons.
REVISION = "682dd723ee1e1697e00360edccf2366dc8418dd9"
SEED = "gaia-eval-v1"
PROJECT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(PROJECT))


def digest(data):
    return hashlib.sha256(data).hexdigest()


def fingerprint(ids):
    """Commit to a sequence of IDs without storing the holdout roster."""
    return digest("\n".join(ids).encode())


def split(ids, excluded, size, *, reserved=False):
    """Select by ID alone, before reading any question, category, file or answer."""
    if len(set(ids)) != len(ids) or not all(isinstance(k, str) and k.strip() for k in ids):
        raise ValueError("Expected distinct nonempty GAIA task IDs.")
    available = sorted((i for i, key in enumerate(ids) if key not in excluded),
                       key=lambda i: digest(f"{SEED}:{ids[i]}".encode()))
    if not 0 < size < len(available):
        raise ValueError("Select at least one task and leave at least one in reserve.")
    chosen, reserve = available[:size], available[size:]
    return (reserve if reserved else chosen), dict(seed=SEED, excluded=len(ids) - len(available), selected=size,
                        selected_sha256=fingerprint(ids[i] for i in chosen),
                        reserved=len(reserve), reserved_sha256=fingerprint(ids[i] for i in reserve))


def download(name):
    """Use the Hugging Face login for the pinned dataset. Keep signed URLs private."""
    import httpx
    from huggingface_hub import hf_hub_url
    from huggingface_hub.utils import build_hf_headers

    url = hf_hub_url("gaia-benchmark/GAIA", f"2023/validation/{name}",
                     repo_type="dataset", revision=REVISION)
    try:
        response = httpx.get(url, headers=build_hf_headers(token=True), timeout=90,
                             follow_redirects=True)
        response.raise_for_status()
    except Exception as exc:
        status = getattr(getattr(exc, "response", None), "status_code", None)
        raise ValueError(f"GAIA download failed ({status or type(exc).__name__}). Check Hub access.") from None
    if not response.content:
        raise ValueError("Empty GAIA file.")
    return response.content


def metadata(level):
    """Project columns from one level in memory. Never cache the full source on disk."""
    from pyarrow.parquet import ParquetFile

    return ParquetFile(io.BytesIO(download(f"metadata.level{level}.parquet")))


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def agent_digest():
    """Detect any change in agent, prompt, tool or model-adapter Python sources."""
    package = PROJECT / "gaia_agent"
    return fingerprint(f"{p.relative_to(package)} {digest(p.read_bytes())}"
                       for p in sorted(package.rglob("*.py")))


def prepare(root, regression, protocol, *, final_mode=None):
    """Stage selected inputs atomically. A failed attachment never causes a redraw."""
    if root.exists() or root.is_symlink():
        raise ValueError("Choose a fresh trial directory.")
    prior = json.loads(regression.read_text(encoding="utf-8"))
    excluded = {t["task_id"] for t in prior}
    if not excluded or len(excluded) != len(prior):
        raise ValueError("Expected a nonempty regression manifest with distinct task IDs.")
    level, size = protocol["level"], protocol["selected"]
    if protocol["revision"] != REVISION or level not in (1, 2, 3):
        raise ValueError("Check the pinned GAIA source.")
    source = metadata(level)
    ids = source.read(columns=["task_id"])["task_id"].to_pylist()
    chosen, info = split(ids, excluded, size, reserved=bool(final_mode))
    info.update(level=level, revision=REVISION, regression_sha256=fingerprint(sorted(excluded)))
    if info != protocol:
        raise ValueError("Split differs from the reserved cohort. Check the regression manifest.")
    if final_mode:
        info.update(cohort="reserved", repeat_mode=final_mode)
    rows = source.read(columns=["Question", "file_name"]).take(chosen).to_pylist()
    seen = {" ".join(t["question"].casefold().split()) for t in prior}
    tasks, files = [], set()
    for i, row in zip(chosen, rows, strict=True):
        question, name = row["Question"], row["file_name"] or ""
        key = " ".join(question.casefold().split())
        if not key or key in seen:
            raise ValueError("Blank or overlapping question. Check the source manifests.")
        seen.add(key)
        if name:
            if not re.fullmatch(r"[a-zA-Z0-9_-]+\.[a-zA-Z0-9]+", name) or name == "questions.json":
                raise ValueError("Invalid GAIA attachment name.")
            files.add(name)
        tasks.append(dict(task_id=ids[i], question=question, file_name=name))
    root.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root.parent) as tmp:
        folder = Path(tmp)
        inputs = folder / "inputs"
        inputs.mkdir(mode=0o700)
        write(inputs / "questions.json", tasks)
        for name in sorted(files):
            (inputs / name).write_bytes(download(name))
        write(folder / "input-checksums.json", {p.name: digest(p.read_bytes()) for p in sorted(inputs.iterdir())})
        write(folder / "split.json", dict(**info, agent_sha256=agent_digest()))
        folder.rename(root)
    print(f"Prepared {len(tasks)} tasks and {len(files)} attachments.")


def course(root, original, protocol, mode):
    """Stage only original course inputs. Lock the prior references without reading answers."""
    from scripts.run_trials import read_inputs

    if root.exists() or root.is_symlink() or mode not in ("on", "off"):
        raise ValueError("Choose a fresh course run and one reasoning mode.")
    # All model folders in a course experiment share the same inputs.
    # Use one locked source without consulting the prior predictions.
    meta = json.loads((original / "experiment.json").read_text())
    lane = next(iter(meta["models"]), "")
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", lane) or (original / lane).is_symlink():
        raise ValueError("Invalid source experiment.")
    source = original / lane
    tasks, checksums = read_inputs(source)
    ids = [row["task_id"] for row in tasks]
    lock = (original / "references.sha256").read_text()
    if (len(ids) != protocol["excluded"] or fingerprint(sorted(ids)) != protocol["regression_sha256"]
            or fingerprint(ids) != meta["split"]["selected_sha256"]
            or not (source / "input-checksums.json").is_file()
            or not re.fullmatch(r"[a-f0-9]{64}  references\.jsonl\n", lock)):
        raise ValueError("Expected the locked original course inputs and reference digest.")
    info = dict(cohort="course", revision=REVISION, selected=len(tasks), selected_sha256=fingerprint(ids),
                repeat_mode=mode, agent_sha256=agent_digest(), reference_lock=lock)
    _stage_copy(root, source, checksums, info)


def final(root, regression, protocol, backend="gpt"):
    """Release the original reserve only after the same agents finished the course."""
    from scripts.run_trials import read_inputs

    info = json.loads((regression / "split.json").read_text())
    tasks, _ = read_inputs(regression)
    ids = [t["task_id"] for t in tasks]
    if (info.get("cohort") != "course" or info.get("repeat_mode") not in {"on", "off"}
            or info.get("agent_sha256") != agent_digest() or info.get("revision") != REVISION
            or not (regression / "input-checksums.json").is_file()
            or fingerprint(sorted(ids)) != protocol["regression_sha256"]
            or not (regression / "predictions.sha256").is_file()
            or (regression / "predictions.sha256").read_text() != prediction_hashes(regression, backend, ids)):
        raise ValueError("Finish and seal the original course with the same agent revision first.")
    # A transport failure can resume preparation at the same path. A second
    # output folder must never silently become another look at this cohort.
    target = regression / "reserved-target"
    if not target.exists():
        with target.open("x") as stream:
            stream.write(str(root.resolve()))
    if target.read_text() != str(root.resolve()):
        raise ValueError("Use the existing reserved trial directory.")
    prepare(root, regression / "inputs/questions.json", protocol, final_mode=info["repeat_mode"])


def repeat(root, previous, mode):
    """Re-use a sealed development manifest, without loading labels or the larger dataset."""
    from scripts.run_trials import read_inputs

    if root.exists() or root.is_symlink() or mode not in ("on", "off"):
        raise ValueError("Choose a fresh run and a single reasoning mode.")
    info = json.loads((previous / "split.json").read_text())
    tasks, checksums = read_inputs(previous)
    if (info["revision"] != REVISION or info["selected"] != len(tasks)
            or info.get("cohort") in {"reserved", "course"}
            or info["selected_sha256"] != fingerprint(t["task_id"] for t in tasks)
            or not (previous / "input-checksums.json").is_file()
            or not (previous / "predictions.sha256").is_file()):
        raise ValueError("Use the unchanged, previously sealed development set.")
    reference_hash = (previous / "references.sha256").read_text()
    if not re.fullmatch(r"[a-f0-9]{64}  references\.jsonl\n", reference_hash):
        raise ValueError("Missing or invalid reference lock.")
    _stage_copy(root, previous, checksums, dict(info, agent_sha256=agent_digest(),
                                              repeat_mode=mode, reference_lock=reference_hash))


def _stage_copy(root, previous, checksums, info):
    """Copy the input manifest and its attachments, excluding all derived artifacts."""
    from scripts.run_trials import read_inputs

    root.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root.parent) as tmp:
        folder = Path(tmp)
        (folder / "inputs").mkdir()
        for name in checksums:
            (folder / "inputs" / name).write_bytes((previous / "inputs" / name).read_bytes())
        write(folder / "input-checksums.json", checksums)
        write(folder / "split.json", info)
        read_inputs(folder)
        folder.rename(root)


def prediction_hashes(root, backend, ids):
    """Verify every question and configuration, including errors and outages."""
    checks = []
    split_file = root / "split.json"
    mode = json.loads(split_file.read_text()).get("repeat_mode") if split_file.exists() else None
    modes = (mode,) if mode in ("on", "off") else ("off", "on")
    for agent, mode, i in product(("llm", "code"), modes, range(len(ids))):
        path = root / "attempts" / f"{backend}-{agent}-{mode}" / f"{i:02}.json"
        if path.is_symlink() or path.parent.is_symlink() or not path.is_file():
            required = "both agents" if len(modes) == 1 else "all four configurations"
            raise ValueError(f"Finish {required} before loading any labels.")
        data = path.read_bytes()
        row = json.loads(data)
        if ((row["backend"], row["agent"], row["mode"], row["index"], row["task_id"])
                != (backend, agent, mode, i, ids[i]) or row["cache_cleared"] is not True
                or not (row["answer"] or row["error"])):
            raise ValueError("Attempt identity or cleanup check failed.")
        checks.append(f"{digest(data)}  {path.relative_to(root)}\n")
    return "".join(checks)


def seal(root, backend, previous=None):
    """Freeze every planned attempt before reading any selected labels."""
    from scripts.run_trials import read_inputs

    info = json.loads((root / "split.json").read_text())
    if info["revision"] != REVISION or info["agent_sha256"] != agent_digest():
        raise ValueError("Dataset revision or agent code changed after preparation.")
    if not (root / "input-checksums.json").is_file():
        raise ValueError("Missing input lock.")
    tasks, _ = read_inputs(root)
    ids = [t["task_id"] for t in tasks]
    pool = "reserved" if info.get("cohort") == "reserved" else "selected"
    if fingerprint(ids) != info[pool + "_sha256"] or len(ids) != info[pool]:
        raise ValueError("Evaluation split changed.")
    checks = prediction_hashes(root, backend, ids)
    lock = root / "predictions.sha256"
    if lock.exists():
        if lock.read_text() != checks:
            raise ValueError("Frozen predictions changed.")
    else:
        with lock.open("x") as stream:
            stream.write(checks)
    if (root / "references.jsonl").exists():
        raise ValueError("References already exist. Reuse the sealed trial.")
    if "reference_lock" in info:
        if previous is None:
            raise ValueError("Provide the original reference directory with --previous.")
        data = (previous / "references.jsonl").read_bytes()
        if info["reference_lock"] != f"{digest(data)}  references.jsonl\n":
            raise ValueError("Original labels changed.")
        (root / "references.jsonl").write_bytes(data)
        (root / "references.sha256").write_text(info["reference_lock"])
        print(f"Sealed {len(checks.splitlines())} predictions against the existing references.")
        return
    source = metadata(info["level"])
    indices = {k: i for i, k in enumerate(source.read(columns=["task_id"])["task_id"].to_pylist())}
    rows = source.read(columns=["Question", "Final answer"]).take([indices[k] for k in ids]).to_pylist()
    labels = []
    for task, row in zip(tasks, rows, strict=True):
        if row["Question"] != task["question"] or row["Final answer"] is None or not str(row["Final answer"]).strip():
            raise ValueError("Question mismatch or missing answer.")
        labels.append(json.dumps(dict(task_id=task["task_id"], question=row["Question"],
                                      answer=str(row["Final answer"])), ensure_ascii=False))
    data = ("\n".join(labels) + "\n").encode()
    with (root / "references.jsonl").open("xb") as stream:
        stream.write(data)
    with (root / "references.sha256").open("x") as stream:
        stream.write(f"{digest(data)}  references.jsonl\n")
    print(f"Sealed {len(checks.splitlines())} predictions and exported {len(labels)} selected references.")


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="operation", required=True)
    start = commands.add_parser("prepare")
    start.add_argument("root", type=Path)
    start.add_argument("--regression", type=Path, required=True, help="Existing course questions.json")
    start.add_argument("--protocol", type=Path, default=PROJECT / "docs/gaia-level1-split.json",
                       help="Expected ID commitments. The default protects the original holdout.")
    rerun = commands.add_parser("repeat")
    rerun.add_argument("root", type=Path)
    rerun.add_argument("--previous", type=Path, required=True)
    rerun.add_argument("--mode", choices=("on", "off"), required=True)
    regression = commands.add_parser("course")
    regression.add_argument("root", type=Path)
    regression.add_argument("--original", required=True, type=Path, help="Original course experiment directory")
    regression.add_argument("--mode", choices=("on", "off"), required=True)
    held = commands.add_parser("final", help="Use the original reserved cohort once after sealing the course.")
    held.add_argument("root", type=Path)
    held.add_argument("--course", type=Path, required=True)
    finish = commands.add_parser("seal")
    finish.add_argument("root", type=Path)
    finish.add_argument("--previous", type=Path)
    finish.add_argument("--backend", choices=("gpt", "qwen"), default="gpt")
    args = parser.parse_args()
    try:
        if args.operation == "prepare":
            prepare(args.root, args.regression, json.loads(args.protocol.read_text()))
        elif args.operation == "repeat":
            repeat(args.root, args.previous, args.mode)
        elif args.operation in {"course", "final"}:
            protocol = json.loads((PROJECT / "docs/gaia-level1-split.json").read_text())
            if args.operation == "course":
                course(args.root, args.original, protocol, args.mode)
            else:
                final(args.root, args.course, protocol)
        else:
            seal(args.root, args.backend, args.previous)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
