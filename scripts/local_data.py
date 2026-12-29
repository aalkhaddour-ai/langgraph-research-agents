"""Assemble and verify a local evaluation library from previous runs. Never fetch labels."""

import argparse
from collections import Counter
import csv
import json
import os
from pathlib import Path
import shutil
import tempfile

from gaia_agent.benchmark.datasets import (
    LEVEL, ROOT, Dataset, checksum, child, load_dataset, predictions, records, verify,
)
from scripts.prepare_gaia import fingerprint
from scripts.score_trials import search_limited
from scripts.trial_trace import sanitize

PRIVATE = ROOT / "private"
RESULTS = ROOT.parent / "results"
SETS = json.loads((ROOT / "manifests/level1.json").read_text())


def put(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")


def lines(path, values):
    with path.open("w", encoding="utf-8") as out:
        for record in values:
            print(json.dumps(record, ensure_ascii=False), file=out)


def check_lock(folder, name):
    """Read an existing experiment seal without rewriting any experiment."""
    for line in (folder / name).read_text().splitlines():
        expected, rel = line.split("  ", 1)
        if checksum(child(folder, rel)) != expected:
            raise ValueError(f"{name} mismatch")


def stage_questions(dest):
    """Copy original inputs, preserving order, reference provenance and attachment bytes."""
    known, manifest = {}, {}
    protocol = json.loads((ROOT.parent / "docs/gaia-level1-split.json").read_text())
    for name, spec in SETS.items():
        run = RESULTS / spec["run"]
        for lock in ("predictions.sha256", "references.sha256"):
            check_lock(run, lock)
        folder = dest / LEVEL / name
        (folder / "attachments").mkdir(parents=True)
        for file, value in json.loads((run / "input-checksums.json").read_text()).items():
            if checksum(child(run / "inputs", file)) != value:
                raise ValueError("An original input changed")
        tasks = json.loads((run / "inputs/questions.json").read_bytes())
        labels = list(records(run / "references.jsonl"))
        ids = [row["task_id"] for row in tasks]
        expected = {"course": "regression", "development": "selected", "holdout": "reserved"}[name]
        if (len(ids) != spec["size"] or len(ids) != len(labels)
                or fingerprint(sorted(ids) if name == "course" else ids) != protocol[expected + "_sha256"]):
            raise ValueError("Unexpected split membership")
        by_id = {row["task_id"]: row for row in labels}
        for row in tasks:
            tid = row["task_id"]
            ref = by_id[tid]
            if tid in known or row["question"].strip() != ref["question"].strip() or not ref["answer"].strip():
                raise ValueError("Overlapping, inconsistent or empty record")
            known[tid] = (name, ref["answer"].strip())
            if file := row.get("file_name"):
                shutil.copyfile(child(run / "inputs", file), child(folder / "attachments", file))
        lines(folder / "questions.jsonl", tasks)
        lines(folder / "references.jsonl", (dict(task_id=i, answer=known[i][1]) for i in ids))
        manifest[name] = dict(spec, revision=(run / "revision").read_text().strip(),
                              dataset_revision=protocol["revision"], attachments=sum(bool(x.attachments) for x in Dataset(folder)))
    # These separate generated fixtures were used to test transfer without GAIA labels.
    demo = RESULTS / "gaia-transfer-eac0cb8"
    if demo.is_dir():
        folder = dest / "transfer"
        (folder / "attachments").mkdir(parents=True)
        tasks = json.loads((demo / "full/inputs/questions.json").read_bytes())
        lines(folder / "questions.jsonl", tasks)
        labels = list(records(demo / "references.jsonl"))
        lines(folder / "references.jsonl", labels)
        for task in tasks:
            file = task["file_name"]
            shutil.copyfile(child(demo / "full/inputs", file), child(folder / "attachments", file))
        for row in labels:
            known[row["task_id"]] = ("transfer", row["answer"])
    return manifest, known


def index_attempts(dest, known):
    """Keep distinct runs separate, including retries, copies and old model comparisons."""
    paths = sorted(RESULTS.glob("**/attempts/*/*.json"))
    paths += sorted(RESULTS.glob("native-*/[0-9][0-9].json"))
    paths += sorted(RESULTS.glob("dynamic-q04-native/[0-9][0-9].json"))
    for source in paths:
        rel = source.relative_to(RESULTS)
        child(RESULTS, str(rel))
        raw = json.loads(source.read_bytes())
        if raw.get("task_id") not in known:
            continue
        row = sanitize(raw)
        legacy = len(rel.parts) == 2
        run = source.parent if legacy else source.parents[2]
        split, ref = known[row["task_id"]]
        path = dest / "experiments" / rel
        put(path, row)
        revision = run / "revision"
        rev = revision.read_text().strip() if revision.is_file() and not revision.is_symlink() else None
        trace = None
        if not legacy:
            events = child(run, f"traces/{source.parent.name}/{source.name}")
            if events.is_file():
                trace = Path("experiments") / events.relative_to(RESULTS)
                put(dest / trace, sanitize(json.loads(events.read_bytes())))
        info = {k: row.get(k) for k in (
            "task_id", "agent", "model", "mode", "answer_mode", "index", "verified", "calls", "seconds",
            "input_tokens", "output_tokens", "search_provider", "error", "cache_cleared", "verify_answer")}
        if legacy:
            info.update(mode=row.get("reasoning"), index=int(source.stem))
        outage = row.get("error") == "ToolUnavailable" or search_limited(row.get("search_events"))
        matched = not row.get("error") and str(row["answer"]).strip().lower() == ref.lower()
        yield dict(info, run=str(run.relative_to(RESULTS)), split=split, revision=rev,
                   record=str(path.relative_to(dest)), trace=str(trace) if trace else None,
                   cost=row.get("estimated_usd", row.get("priced_usd")), answer=row["answer"],
                   exact_match=None if outage else matched)


def build(root):
    """Publish a complete new local tree atomically. Never overwrite user data."""
    if root.exists() or root.is_symlink():
        raise ValueError("Use a new empty destination")
    root.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root.parent) as tmp:
        stage = Path(tmp) / "collection"
        manifest, known = stage_questions(stage)
        (stage / "experiments").mkdir()
        lines(stage / "experiments/index.jsonl", index_attempts(stage, known))
        saved = list(predictions(root=stage))
        put(stage / "catalog.json", dict(splits=manifest, attempts=len(saved), traces=sum(bool(x["trace"]) for x in saved),
            history=Counter(x["run"] for x in saved)))
        files = sorted(p for p in stage.rglob("*") if p.is_file())
        (stage / "checksums.sha256").write_text("".join(f"{checksum(f)}  {f.relative_to(stage)}\n" for f in files))
        verify(stage)
        summarize(stage, compare=True)
        stage.rename(root)


def summarize(root, compare=False):
    """Recompute per-agent exact matches from answers after inference, including all outages."""
    for name, spec in SETS.items():
        data = load_dataset(split=name, root=root)
        for agent in ("llm", "code"):
            rows = list(predictions(root=root, run=spec["run"], agent=agent))
            ids = {x["task_id"] for x in rows}
            if ids != {q.task_id for q in data} or len(rows) != len(data):
                raise ValueError("Incomplete paired evaluation")
            hits = {x["task_id"] for x in rows if not x["error"] and
                    x["answer"].strip().lower() == data.reference(x["task_id"]).lower()}
            if compare:
                with (RESULTS / spec["run"] / "details.csv").open() as stream:
                    original = {x["task_id"] for x in csv.DictReader(stream)
                                if x["agent"] == agent and x["exact_match"] == "True"}
                if hits != original:
                    raise ValueError("Local replay differs from the original scores")
            print(name, agent, f"{len(hits)}/{len(data)}", "approved", sum(bool(x["verified"]) for x in rows))


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["build", "verify", "list", "show", "score"])
    parser.add_argument("--root", type=Path, default=PRIVATE)
    parser.add_argument("--split", choices=SETS, default="course")
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--reference", action="store_true")
    args = parser.parse_args()
    root = args.root
    if args.command == "build":
        build(root)
    elif args.command == "verify":
        print(verify(root), "verified files")
    elif args.command == "score":
        summarize(root)
    elif args.command == "list":
        data = json.loads((root / "catalog.json").read_bytes())
        for name, item in data["splits"].items():
            print(name, item["size"], "questions,", item["attachments"], "attachments,", item["use"])
        print(data["attempts"], "records,", data["traces"], "traces")
    else:
        data = load_dataset(split=args.split, root=root)
        q = data[args.index]
        print(q.task_id, q.question, *q.attachments, sep="\n")
        if args.reference:
            print(data.reference(q.task_id))


if __name__ == "__main__":
    main()
