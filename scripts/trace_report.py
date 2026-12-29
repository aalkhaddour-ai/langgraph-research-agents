"""Build a standalone private dashboard from an experiment, even while trials run.

Run `python scripts/trace_report.py EXPERIMENT` to refresh EXPERIMENT/index.html.
Nothing is fetched, sent, scored or written back to the trial roots. Only the
scorer's details.csv can introduce a reference. Use a recent browser with
DecompressionStream support. The page inflates only the selected transcript.
"""

import argparse
import base64
import csv
import gzip
import json
import re
import secrets
import sys
from itertools import product
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import urlsplit

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.trial_trace import sanitize

# Whitelist metadata separately from the captured requests. Never embed raw
# worker logs, attachments, project configuration or private replay archives.
METRICS = (
    "answer", "error", "verified", "calls", "seconds", "searches", "transcriptions",
    "cache_cleared", "used_final", "missing_usage", "failure_site", "failed_tool",
    "tool_error_code", "attempts_reviewed", "tools", "tool_errors",
)
DEBUG = ("search_events", "model_errors", "output_validation", "tool_retries",
         "method_trace", "frame_measurements", "frame_batches", "vision_usage")


def issue_index(events):
    """Keep the first event for each failure type, so filtering needs no decompression."""
    first = {}
    for i, event in enumerate(events):
        output = event.get("output") or {}
        error = output.get("error")
        status = event.get("status", 200)
        if event.get("kind") == "llm":
            if status == 200 and output.get("status") in (None, "completed"):
                continue
            code = (f"HTTP {status}" if status else "No response") if status != 200 else output["status"]
            label = f"Model · {code}"
        elif error or output.get("failed") or status >= 400:
            code = error.get("code") if isinstance(error, dict) else error
            label = f"Tool · {code or 'failed'}"
        else:
            continue
        first.setdefault(label, i)
    return first


def _json(path, *, optional=False):
    """Use only the experiment's fixed filenames. Reject redirects through symlinks."""
    if path.is_symlink() or path.parent.is_symlink():
        raise ValueError("Linked report input.")
    if optional and not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _link(value):
    """Only explicit clicks on separately configured Langfuse links can leave the page."""
    if not isinstance(value, str) or re.search(r'[\s\\<>"]', value):
        return None
    try:
        parts = urlsplit(value)
        local = parts.hostname in ("localhost", "127.0.0.1", "::1")
        if (parts.hostname and "@" not in parts.netloc and not parts.query
                and (parts.scheme == "https" or local and parts.scheme == "http")):
            return value
    except ValueError:
        pass
    return None


def _scores(folder):
    """Read only published score rows. Handle the scorer's spreadsheet-safe quoting."""
    path = folder / "details.csv"
    if path.is_symlink():
        raise ValueError("Linked score file.")
    if not path.exists():
        return {}
    with path.open(newline="", encoding="utf-8") as file:
        scores = {}
        for row in csv.DictReader(file):
            key = (int(row["index"]), row["agent"], row["mode"])
            if row["backend"] != "gpt" or key in scores:
                raise ValueError("Unexpected or duplicate score row.")
            scores[key] = row
        return scores


def _unquote(text):
    return text[1:] if re.match(r"^'\s*[=+@＝＋－＠-]", text) else text


def _attempt(folder, manifest, config, index, scores, links):
    """Keep summary metrics immediately accessible. Compress the large detail block."""
    agent, mode = config["agent"], config["mode"]
    lane = f"gpt-{agent}-{mode}"
    name = f"{lane}/{index:02}"
    path = folder / "attempts" / f"{name}.json"
    try:
        raw = _json(path, optional=True)
    except json.JSONDecodeError:
        # The launcher may still be writing this attempt. A refresh will pick it up.
        if (index, agent, mode) not in scores:
            return None
        raise
    if raw is None:
        return None
    if (raw["task_id"], raw["model"], raw["backend"], raw["agent"], raw["mode"], raw["index"]) != (
            manifest["task_id"], config["model"], "gpt", agent, mode, index):
        raise ValueError(f"Mismatched prediction at {name}.")
    row = {key: raw[key] for key in METRICS if key in raw}
    for key in ("input_tokens", "output_tokens", "cached_tokens", "cache_write_tokens", "reasoning_tokens"):
        row[key] = (raw.get(key) or 0) + (raw.get("vision_" + key) or 0)
    row["tokens"] = row["input_tokens"] + row["output_tokens"]
    row["cost"] = raw.get("reported_usd", raw.get("estimated_usd"))
    row["incomplete"] = raw.get("estimated_usd") is None or bool(raw.get("missing_usage"))
    row["link"] = _link(links.get(f"{config['key']}/{name}"))
    score = scores.get((index, agent, mode))
    if score:
        if (_unquote(score["task_id"]) != raw["task_id"] or score["model"] != raw["model"]
                or _unquote(score["answer"]) != raw["answer"] or score["error"] != raw["error"]):
            raise ValueError(f"Stale score at {name}.")
        row["match"] = {"True": True, "False": False, "": None}[score["exact_match"]]
        if row["match"] is not None:
            row["reference"] = _unquote(score["reference"])
        row.update(cost=float(score["priced_usd"] or 0), incomplete=not score["estimated_usd"],
                   missing_usage=int(score["missing_usage"]))
    events = _json(folder / "traces" / f"{name}.json", optional=True) or []
    if not isinstance(events, list):
        raise ValueError(f"Invalid event list at {name}.")
    row["issues"] = issue_index(events)
    debug = {key: raw[key] for key in DEBUG if raw.get(key)}
    payload = sanitize(dict(events=events, diagnostics=debug))
    data = json.dumps(payload, ensure_ascii=True, separators=(",", ":"), allow_nan=False)
    return dict(sanitize(row), event_count=len(events),
                packed=base64.b64encode(gzip.compress(data.encode(), compresslevel=4, mtime=0)).decode())


def collect(root):
    """Compare matching manifests in the experiment's declared model order."""
    meta = _json(root / "experiment.json")
    links = _json(root / "langfuse.json", optional=True) or {}
    configurations, questions, manifest = [], [], None
    for key, model in meta["models"].items():
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", key):
            raise ValueError("Invalid model directory name.")
        folder = root / key
        if any((folder / part).is_symlink() for part in ("", "attempts", "traces")):
            raise ValueError("Linked experiment directory.")
        tasks = _json(folder / "inputs/questions.json")
        if manifest is None:
            manifest = tasks
            questions = [dict(sanitize({k: task.get(k, "") for k in ("question", "file_name", "task_id")}),
                              index=i, runs=[]) for i, task in enumerate(tasks)]
        if not tasks or tasks != manifest:
            raise ValueError("Models must have the same questions in the same order.")
        scores = _scores(folder)
        for agent, mode in product(("llm", "code"), ("off", "on")):
            cfg = dict(key=key, model=model, agent=agent, mode=mode)
            configurations.append(cfg)
            for i, question in enumerate(questions):
                run = _attempt(folder, tasks[i], cfg, i, scores, links)
                if run and "reference" in run:
                    if question.setdefault("reference", run["reference"]) != run.pop("reference"):
                        raise ValueError("Models were scored with different references.")
                question["runs"].append(run)
    if not configurations:
        raise ValueError("No experiment models.")
    metadata = {k: meta.get(k, "") for k in ("name", "commit", "cohort", "started_at")}
    return dict(sanitize(metadata), configs=sanitize(configurations), questions=questions)


def compare_repeat(root, previous=None):
    """Inspect one sealed pair of agents or compare matching runs at the same effort."""
    split = _json(root / "split.json")
    mode = split["repeat_mode"]
    tasks = _json(root / "inputs/questions.json")
    if mode not in {"on", "off"} or not tasks:
        raise ValueError("Expected a complete manifest with one reasoning setting.")
    if previous and (tasks != _json(previous / "inputs/questions.json")
                     or _json(root / "input-checksums.json") != _json(previous / "input-checksums.json")):
        raise ValueError("Compare only the same locked development inputs.")
    from scripts.prepare_gaia import prediction_hashes

    configurations = []
    questions = [dict(sanitize(task), index=i, runs=[]) for i, task in enumerate(tasks)]
    cohorts = [("current", root)]
    if previous:
        cohorts.append(("previous", previous))
    for key, folder in cohorts:
        if folder.is_symlink() or any((folder / p).is_symlink() for p in ("attempts", "traces")):
            raise ValueError("Linked experiment directory.")
        expected = prediction_hashes(folder, "gpt", [task["task_id"] for task in tasks])
        if (folder / "predictions.sha256").read_text() != expected:
            raise ValueError("Unsealed predictions.")
        scores = _scores(folder)
        for agent in ("llm", "code"):
            if (0, agent, mode) not in scores:
                raise ValueError("Score both agents before building the report.")
            name = scores[0, agent, mode]["model"]
            cfg = dict(key=key if previous else name, model=name, agent=agent, mode=mode)
            configurations.append(cfg)
            for i, q in enumerate(questions):
                run = _attempt(folder, tasks[i], cfg, i, scores, {})
                if not run or "match" not in run:
                    raise ValueError("Score the entire run before building the report.")
                if "reference" in run and q.setdefault("reference", run["reference"]) != run.pop("reference"):
                    raise ValueError("Reference answers differ.")
                q["runs"].append(run)
    if len({c["model"] for c in configurations}) != 1:
        raise ValueError("Use the same model for a paired workflow comparison.")
    revisions = [(p / "revision").read_text().strip() for _, p in cohorts]
    providers = [(p / "attempts/.search-provider").read_text().strip() for _, p in cohorts]
    if not previous:
        label = {"course": "Course regression", "reserved": "Final holdout"}.get(
            split.get("cohort"), "Development")
        return sanitize(dict(name=configurations[0]["model"], cohort=providers[0],
                             label=label, commit=revisions[0], configs=configurations, questions=questions))
    cohort = " · ".join(f"{key} {rev[:8]} ({provider})" for key, rev, provider in
                         zip(("Current", "Previous"), revisions, providers, strict=True))
    return sanitize(dict(name=configurations[0]["model"], cohort=cohort, commit=revisions[0],
                         comparison=True, configs=configurations, questions=questions))


def build(root, *, previous=None):
    """Replace the private HTML atomically, escaping all embedded data as JSON."""
    root = Path(root)
    if previous or (root / "split.json").exists():
        report = compare_repeat(root, Path(previous) if previous else None)
    else:
        report = collect(root)
    # Annotations live outside inputs. Only the viewer reads them, after scoring.
    disputes = _json(root / "reference-disputes.json", optional=True)
    if disputes is not None:
        scored = {q["task_id"]: q for q in report["questions"] if "reference" in q}
        if not isinstance(disputes, dict) or disputes.keys() - scored.keys():
            raise ValueError("Reference disputes must identify scored tasks from this run.")
        for task, reason in disputes.items():
            if not isinstance(reason, str) or not reason.strip():
                raise ValueError("Give a reason for each disputed reference.")
            scored[task]["dispute"] = sanitize(reason.strip())
    data = json.dumps(report, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    html = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    # The browser must never see a literal closing script tag inside the JSON block.
    html = html.replace("__NONCE__", secrets.token_urlsafe(24)).replace("__DATA__", data.replace("<", r"\u003c"))
    with NamedTemporaryFile("w", dir=root, encoding="utf-8", delete=False) as file:
        file.write(html)
    dest = root / "index.html"
    Path(file.name).replace(dest)
    return dest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", type=Path)
    parser.add_argument("--previous", type=Path, help="Compare this development repeat to a sealed baseline.")
    args = parser.parse_args()
    print(build(args.experiment, previous=args.previous))
