"""Seal a complete, traced comparison on the original 20 GAIA course questions.

Run `python scripts/score_course_experiment.py ROOT` after inference. Each model
in ROOT/experiment.json has its own trial directory. All predictions and traces
are frozen before a single download of the pinned community references. Supply
--references FILE for an offline first score. Rescoring uses the sealed copy.

The shared references, per-model reports and traces stay private. Only the
Boolean exact-match flags in matches.json are needed for Langfuse scoring.
"""

import argparse
import csv
import json
import os
import re
import sys
from pathlib import Path

import httpx

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import score_trials
from scripts.prepare_gaia import digest, fingerprint, prediction_hashes
from scripts.run_trials import CONFIGS, read_inputs


def pin(path, text):
    """Make repeated runs idempotent and reject a changed snapshot."""
    if path.is_symlink() or (path.exists() and path.read_bytes() != text.encode()):
        raise ValueError(f"Frozen {path.name} changed.")
    if not path.exists():
        with path.open("x", encoding="utf-8") as out:
            out.write(text)


def trace_hashes(folder, count):
    """Require one trace and one prediction at every canonical trial path."""
    expected = [Path(f"gpt-{agent}-{mode}/{i:02}.json") for agent, mode in CONFIGS for i in range(count)]
    for name in ("attempts", "traces"):
        base = folder / name
        if base.is_symlink() or {p.relative_to(base) for p in base.glob("*/*.json")} != set(expected):
            raise ValueError(f"Expected a complete set of {name} for {folder.name}.")
    checks = []
    for key in expected:
        path = folder / "traces" / key
        if path.is_symlink() or path.parent.is_symlink() or not path.is_file():
            raise ValueError("Missing or linked trace.")
        data = path.read_bytes()
        events = json.loads(data)
        if not isinstance(events, list) or not events:
            raise ValueError("Expected a recorded request timeline.")
        checks.append(f"{digest(data)}  traces/{key}\n")
    return "".join(checks)


def seal(root, meta):
    """Reject partial runs and mixed inputs, providers or models before loading labels."""
    models = meta["models"]
    if len(models) < 2 or len(set(models.values())) != len(models):
        raise ValueError("Expected distinct models for the comparison.")
    snapshots, providers, previous = {}, set(), None
    for slug, model in models.items():
        folder = root / slug
        if (not re.fullmatch(r"[\w-]+", slug) or folder.is_symlink() or (folder / "split.json").exists()
                or not (folder / "input-checksums.json").is_file()):
            raise ValueError("Expected a pinned course trial per model.")
        questions, hashes = read_inputs(folder)
        tasks = {q["task_id"]: q["question"] for q in questions}
        if len(tasks) != 20 or (previous is not None and hashes != previous):
            raise ValueError("Use the same 20 course questions and attachments for every model.")
        previous = hashes
        order = meta.get("split", {}).get("selected_sha256")
        if order is not None and order != fingerprint(tasks):
            raise ValueError("Question order differs from the experiment.")
        snapshots[folder / "traces.sha256"] = trace_hashes(folder, len(tasks))
        snapshots[folder / "predictions.sha256"] = prediction_hashes(folder, "gpt", list(tasks))
        _, rows = score_trials.read_attempts(folder, [("gpt", *cfg) for cfg in CONFIGS])
        for row in rows.values():
            providers.add(row["search_provider"])
            if row["model"] != model or row["vision_model"] != model or len(providers) > 1:
                raise ValueError("Model, vision reader or search provider mismatch.")
    for path, text in snapshots.items():
        pin(path, text)
    return tasks


def archive(root, tasks, source):
    """Share one ID- and wording-checked private label snapshot across all models."""
    path = root / "references.jsonl"
    lock = root / "references.sha256"
    if path.is_symlink() or lock.is_symlink():
        raise ValueError("Refusing linked references.")
    if lock.exists():
        if not path.exists() or lock.read_text() != f"{digest(path.read_bytes())}  references.jsonl\n":
            raise ValueError("Frozen references changed.")
        if source is None or source.resolve() == path.resolve():
            return path
    labels = score_trials.references(tasks, source)
    if source is None or source.resolve() != path.resolve():
        data = "".join(json.dumps(dict(task_id=k, question=q, answer=labels[k]), ensure_ascii=False) + "\n"
                       for k, q in tasks.items())
        pin(path, data)
    pin(lock, f"{digest(path.read_bytes())}  references.jsonl\n")
    return path


def score(root, reference_path=None):
    """Produce the standard reports and a label-free lookup keyed like langfuse.json."""
    meta = json.loads((root / "experiment.json").read_text())
    tasks = seal(root, meta)
    if reference_path and any(reference_path.resolve().is_relative_to((root / slug / folder).resolve())
                              for slug in meta["models"] for folder in ("inputs", "attempts", "traces")):
        raise ValueError("Keep references outside worker inputs, attempts and traces.")
    local = archive(root, tasks, reference_path)
    matches = {}
    for slug in meta["models"]:
        folder = root / slug
        score_trials.score(folder, backend="gpt", reference_path=local)
        with (folder / "details.csv").open(encoding="utf-8", newline="") as src:
            for row in csv.DictReader(src):
                key = f"{slug}/gpt-{row['agent']}-{row['mode']}/{int(row['index']):02}"
                matches[key] = {"True": True, "False": False, "": None}[row["exact_match"]]
    pin(root / "matches.json", json.dumps(matches, sort_keys=True, indent=2) + "\n")
    return matches


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--references", type=Path, help="Local JSONL with task_id, question and answer strings.")
    args = parser.parse_args()
    try:
        flags = score(args.root, args.references)
    except httpx.HTTPError:
        parser.error("Course reference download failed. Retry or use --references.")
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    print(f"Sealed {len(flags)} attempts. Excluded {list(flags.values()).count(None)} tool outages.")
