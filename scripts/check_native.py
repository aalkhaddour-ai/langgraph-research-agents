"""Run one GPT configuration with the normal agent tools and a clean store per task.

From the project root run 'python scripts/check_native.py results/native-01'.
Use a new directory per revision. Only --score reads the community references.
The native web, vision and transcription paths differ from the matched experiment.
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
from time import monotonic
from unittest.mock import patch

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
MODEL = "gpt-5.4-mini"


def fingerprint(inputs, tasks):
    """Prevent accidentally resuming a partial trial with different code or data."""
    digest = sha256()
    files = [Path(__file__), *sorted((PROJECT / "gaia_agent").rglob("*.py")), inputs / "questions.json"]
    for task in tasks:
        name = task.get("file_name")
        if name:
            if Path(name).name != name or name.startswith("."):
                raise ValueError("Invalid attachment path.")
            files.append(inputs / name)
    for path in files:
        if path.is_symlink() or not path.is_file():
            raise ValueError("Expected unlinked source files and original inputs.")
        digest.update(sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def worker(task, inputs, agent, reasoning):
    """Use one process, one credential via stdin and no access to previous predictions."""
    from openai import DefaultHttpxClient
    from pydantic import SecretStr
    from gaia_agent import config, create_agent
    from gaia_agent.benchmark.compare import _outage, _safe
    from gaia_agent.benchmark.course import Task
    from gaia_agent.memory import EvidenceStore
    from gaia_agent.models import model_errors
    from gaia_agent.tracing import expenses

    task = Task(**task)
    store = EvidenceStore(Path.cwd() / "store")
    attachment = None
    if task.file_name:
        path = inputs / task.file_name
        if path.parent != inputs or path.is_symlink() or path.name.startswith("."):
            raise ValueError("Invalid attachment path.")
        attachment = store.put(path.name, path.read_bytes()).id

    receipts = []
    append = expenses.append

    def meter(row):
        # The existing hook sees every billed tool, including transcription.
        append(row)
        receipts.append(row)

    start = monotonic()
    key = SecretStr(sys.stdin.read())
    answer, error, outage = "", "", {}
    transport = DefaultHttpxClient(follow_redirects=False)
    with patch.object(expenses, "append", meter), config.create_client(key=key, http_client=transport) as client:
        solver = create_agent(agent, client, native_reasoning=reasoning,
                              max_calls=config.DEFAULT_MAX_CALLS, search_provider="openai", reasoning_effort="low")
        solver.default_model = MODEL
        try:
            answer = _safe(solver(task, store=store, file_id=attachment).answer, key)
        except Exception as exc:
            error = type(exc).__name__  # No response bodies or authentication diagnostics.
            outage = _outage(exc)
    run = solver.last_run or {}
    entries = run["memory"].entries if run else []
    # Public tool names and counters suffice for diagnostics. Never persist prompts.
    result = dict(task_id=task.task_id, agent=agent, model=MODEL, reasoning=reasoning,
                  answer=answer, error=error, verified=bool(run.get("verified")), **outage,
                  seconds=round(monotonic()-start, 2), receipts=len(receipts),
                  calls=run.get("calls", len(solver.usage)), max_calls=config.DEFAULT_MAX_CALLS,
                  calls_by_role=run.get("calls_by_role", {}),
                  model_errors=model_errors(solver.usage), search_events=solver.search_events,
                  tools=dict(Counter(row.tool for row in entries)),
                  failures=dict(Counter(row.error["code"] for row in entries if row.error)),
                  priced_usd=str(sum((Decimal(str(r["estimated_usd"] or 0)) for r in receipts), Decimal(0))),
                  unpriced=sum(r["estimated_usd"] is None for r in receipts))
    for k in ("input_tokens", "cached_tokens", "output_tokens", "searches"):
        result[k] = sum(r.get(k) or 0 for r in receipts)
    print(json.dumps(result, ensure_ascii=False))


def launch(args, index, key):
    """Do not checkpoint a network outage as an answer. Keep every failure receipt."""
    path = args.output / f"{index:02}.json"
    if path.exists():
        return
    cmd = [sys.executable, "-I", "-B", str(Path(__file__).resolve()), str(args.output),
           "--inputs", str(args.inputs), "--agent", args.agent, "--worker", str(index)]
    if args.off:
        cmd.append("--off")
    with tempfile.TemporaryDirectory(prefix="gaia-native-") as work:
        env = dict(PATH=f"{PROJECT}/.venv/bin:/usr/local/bin:/usr/bin:/bin", LANG="C.UTF-8",
                   HOME=work, TMPDIR=work, XDG_CACHE_HOME=work, PYTHON_DOTENV_DISABLED="1")
        proc = subprocess.run(cmd, input=key.get_secret_value(), env=env, cwd=work, timeout=600,
                              capture_output=True, text=True)
        if proc.returncode:
            raise RuntimeError(f"Worker {index} failed, no answer saved.")
        result = json.loads(proc.stdout)
    if Path(work).exists():
        raise RuntimeError("Temporary workspace cleanup failed.")
    result["cache_cleared"] = True
    result["fingerprint"] = args.fingerprint
    if result["error"] in {"APIConnectionError", "APITimeoutError", "InternalServerError", "AuthenticationError",
                           "RateLimitError", "PermissionDeniedError", "ToolUnavailable"}:
        with (args.output / "interruptions.jsonl").open("a") as out:
            print(json.dumps(result), file=out)
        raise RuntimeError(f"Provider failure on {index} ({result['error']}). Resume after recovery.")
    with path.open("x", encoding="utf-8") as out:
        json.dump(result, out, ensure_ascii=False, indent=2)
    print(index, result["error"] or "ok", result["calls"], result["priced_usd"], result["tools"], flush=True)


def score(output, tasks, results):
    """Score only the saved predictions, with no access to model credentials."""
    from scripts.score_trials import references, write_csv

    if not results:
        raise ValueError("No attempts saved.")
    labels = references({t["task_id"]: t["question"] for t in tasks})
    rows = []
    for i, row in results.items():
        ref = labels[row["task_id"]]
        match = not row["error"] and row["answer"].strip().lower() == ref.lower()
        rows.append(dict(index=i, question=tasks[i]["question"], reference=ref, exact_match=match, **row))
    write_csv(output / "details.csv", rows)
    matches = sum(r["exact_match"] for r in rows)
    print(f"{matches}/{len(rows)} exact, {len(tasks)-len(rows)} missing, "
          f"{sum(bool(r['error']) for r in rows)} errors. Missed indices",
          [r["index"] for r in rows if not r["exact_match"]])


def main():
    """Resume one frozen configuration only. A complete run never reloads credentials."""
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--inputs", type=Path, default=PROJECT / "results/head-to-head/inputs")
    parser.add_argument("--agent", choices=("llm", "code"), default="llm")
    parser.add_argument("--off", action="store_true", help="Disable native reasoning (default low).")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--score", action="store_true", help="Score existing predictions only.")
    mode.add_argument("--only", type=int, nargs="+", choices=range(20), help="Development subset by index.")
    mode.add_argument("--worker", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--process-key", action="store_true", help="Skip the project loader.")
    args = parser.parse_args()
    args.output, args.inputs = args.output.resolve(), args.inputs.resolve()
    tasks = json.loads((args.inputs / "questions.json").read_text())
    if len(tasks) != 20 or len({t["task_id"] for t in tasks}) != 20:
        raise ValueError("Expected 20 distinct questions.")
    if args.worker is not None:
        return worker(tasks[args.worker], args.inputs, args.agent, not args.off)
    saved = {}
    for i, task in enumerate(tasks):
        path = args.output / f"{i:02}.json"
        if path.is_symlink():
            raise ValueError("Refusing a linked checkpoint.")
        if path.is_file():
            row = json.loads(path.read_text())
            if (row["task_id"], row["model"], row["agent"], row["reasoning"]) != (
                    task["task_id"], MODEL, args.agent, not args.off):
                raise ValueError("Use a new directory for changed tasks or settings.")
            saved[i] = row
    if args.score:
        return score(args.output, tasks, saved)
    pending = [i for i in dict.fromkeys(args.only or range(20)) if i not in saved]
    if not pending:
        return
    args.fingerprint = fingerprint(args.inputs, tasks)
    if any(row.get("fingerprint") != args.fingerprint for row in saved.values()):
        raise ValueError("Code or inputs changed. Start a new run in a fresh directory.")
    from gaia_agent import config
    key = config.batch_key("process" if args.process_key else "project", official_only=True)
    args.output.mkdir(mode=0o700, parents=True, exist_ok=True)
    launch(args, pending.pop(0), key)
    # Bound in-flight work on a connection failure. No new batch starts until
    # every worker in the current group has returned and cleared its store.
    with ThreadPoolExecutor(4) as pool:
        for i in range(0, len(pending), 4):
            list(pool.map(lambda index: launch(args, index, key), pending[i:i+4]))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, RuntimeError) as exc:
        sys.exit(str(exc))
