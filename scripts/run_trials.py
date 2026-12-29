"""Run a matched set of GAIA tasks, one disposable process per prediction.

Use one root per search provider and answer mode. Workers
share only immutable questions, original attachments and model resources. Each child
receives one question index, one agent and a reasoning switch. It cannot access
prior runs through the evidence store. This script loads no labels.
"""

import argparse
import fcntl
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from functools import partial
from pathlib import Path
from threading import Event
from time import monotonic
from traceback import walk_tb
from unittest.mock import patch

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from gaia_agent.agents.answer_selection import ANSWER_MODES, DEFAULT_ANSWER_MODE
from gaia_agent.tracing.roles import model_role_counts

CONFIGS = [("llm", "off"), ("llm", "on"), ("code", "off"), ("code", "on")]


def _check_answer_mode(mode):
    if mode not in ANSWER_MODES:
        raise ValueError(f"Unknown answer mode. Choose from {', '.join(ANSWER_MODES)}.")


def recorded_answer_mode(row):
    """Older predictions either always used review or recorded only the verification flag."""
    verify = row.get("verify_answer", True)
    if type(verify) is not bool:
        raise ValueError("Invalid answer verification flag.")
    mode = row.get("answer_mode", "review" if verify else "direct")
    _check_answer_mode(mode)
    if verify != (mode == "review"):
        raise ValueError("Conflicting answer verification settings.")
    if not verify and row.get("verified"):
        raise ValueError("A run without answer verification cannot report a verified answer.")
    if not verify and (row.get("attempts_reviewed")
                       or model_role_counts(row.get("calls_by_role", {})).get("answer_evaluator")):
        raise ValueError("Unexpected evaluator in an unreviewed run.")
    return mode


def _input_file(root, name):
    """Allow only plain files directly inside this trial's input directory."""
    if (not isinstance(name, str) or not name.strip() or name.startswith(".")
            or "/" in name or "\\" in name or not name.isprintable()):
        raise ValueError("Unsafe input name.")
    folder = root / "inputs"
    path = folder / name
    if folder.is_symlink() or path.is_symlink() or not path.is_file():
        raise ValueError("Missing or linked trial input.")
    return path


def _input_lock(root):
    path = root / "input-checksums.json"
    if path.is_symlink():
        raise ValueError("Refusing a linked input lock.")
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(saved, dict) or not saved:
            raise ValueError("Invalid input lock.")
        return saved


def read_inputs(root):
    """Validate an unlabeled manifest and hash every input, including skipped rows.

    The scorer can use this read-only check. Only the launcher writes a new
    lock, under the same exclusive lock that fixes the provider and model.
    """
    raw = _input_file(root, "questions.json").read_bytes()
    tasks = json.loads(raw)
    if not isinstance(tasks, list) or not tasks:
        raise ValueError("Expected a nonempty array of questions.")
    checksums = {"questions.json": hashlib.sha256(raw).hexdigest()}
    seen = set()
    for row in tasks:
        if (not isinstance(row, dict) or row.keys() - {"task_id", "question", "file_name"}
                or not all(isinstance(row.get(k), str) and row[k].strip() for k in ("task_id", "question"))):
            raise ValueError("Supply only task_id, question and an optional file_name. Keep labels separate.")
        key = row["task_id"]
        if key != key.strip() or key in seen:
            raise ValueError("Expected unique task IDs without surrounding whitespace.")
        seen.add(key)
        name = row.get("file_name", "")
        if name == "questions.json":
            raise ValueError("The manifest cannot be an attachment.")
        if name != "" and (not isinstance(name, str) or name not in checksums):
            with _input_file(root, name).open("rb") as stream:
                checksums[name] = hashlib.file_digest(stream, "sha256").hexdigest()
    saved = _input_lock(root)
    if saved is not None and saved != checksums:
        raise ValueError("Trial inputs changed. Use a fresh trial root.")
    return tasks, checksums


def _frozen_file(root, name, checksums):
    """Recheck the bytes actually consumed by a child, even hours after launch."""
    data = _input_file(root, name).read_bytes()
    if not checksums or hashlib.sha256(data).hexdigest() != checksums.get(name):
        raise ValueError("Missing or mismatched input lock.")
    return data


def _quota_reason(exc):
    """Distinguish spending caps from transient throttling without copying response bodies."""
    from gaia_agent.tools.retrieval import model_quota_code

    if type(exc).__name__ in ("RateLimitError", "ToolUnavailable") and (reason := model_quota_code(exc)):
        return {"quota_reason": reason}
    return {}


def _failure_site(exc):
    """Keep only the deepest agent function and line. Never serialize exception text or locals."""
    site = None
    for frame, line in walk_tb(exc.__traceback__):
        module = frame.f_globals.get("__name__", "")
        if module.startswith("gaia_agent."):
            site = f"{module}.{frame.f_code.co_name}:{line}"
    return site


def measures(receipts):
    """Split text and image-bearing requests, even when both use the same model."""
    primary = [r for r in receipts if not r.get("images")]
    vision = [r for r in receipts if r.get("images")]
    fields = ("images", "status", "input_tokens", "output_tokens", "cached_tokens", "cache_write_tokens", "reasoning_tokens",
              "max_output_tokens", "truncated", "estimated_usd")

    def total(rows, key):
        # A failed HTTP attempt may lack usage. Keep the known counts, but
        # leave the price unknown if even one receipt is unpriced.
        if key in {"input_tokens", "output_tokens", "cached_tokens", "cache_write_tokens"}:
            return sum(r.get(key) or 0 for r in rows)
        return None if any(r.get(key) is None for r in rows) else sum(r[key] for r in rows)

    # Compute both prices per request. A sum of small requests can exceed
    # a long-context threshold even when no individual request does.
    from gaia_agent.tracing.expenses import receipt

    priced = [r for r in receipts if r.get("estimated_usd") is not None and r.get("provider") == "openai"]
    full_input = [receipt(r["model"], dict(input_tokens=r["input_tokens"], output_tokens=r["output_tokens"]),
                          searches=r.get("searches", 0))
                  for r in priced]
    return dict(input_tokens=total(primary, "input_tokens"), output_tokens=total(primary, "output_tokens"),
                cache_write_tokens=total(primary, "cache_write_tokens"),
                vision_cache_write_tokens=total(vision, "cache_write_tokens"),
                reported_usd=round(total(priced, "estimated_usd"), 9),
                full_input_usd=round(total(full_input, "estimated_usd"), 9),
                cached_tokens=total(primary, "cached_tokens"), reasoning_tokens=total(primary, "reasoning_tokens"),
                vision_input_tokens=total(vision, "input_tokens"), vision_output_tokens=total(vision, "output_tokens"),
                vision_cached_tokens=total(vision, "cached_tokens"),
                vision_reasoning_tokens=total(vision, "reasoning_tokens"),
                vision_usage=[{k: row.get(k) for k in fields} for row in vision],
                estimated_usd=total(receipts, "estimated_usd"), text_calls=len(primary), vision_calls=len(vision),
                thinking_messages=sum(bool(r.get("thinking_used")) for r in primary),
                missing_usage=sum(r.get("input_tokens") is None for r in receipts))


def frame_audit(entries, *, clean=None):
    """Keep timing and calculation outcomes. Text requires the opt-in redaction callback."""
    for item in entries:
        if item.tool != "analyze_video":
            continue
        data = item.provenance
        views = data.get("video_passes", [])
        if not views or views[-1].get("required_view") != "measurement":
            continue
        result = data.get("measurement", {})
        identity = data.get("identification", {})
        review = result.get("review", {})
        frames = data.get("frames", [])
        values = result.get("values", [])
        attempts = [dict(status=a["status"], sandbox_attempted=a["sandbox_attempted"])
                    for a in result.get("attempts", [])]
        audit = dict(observation=item.id, selected=sorted({t for v in views for t in v["selected"]}),
                     inspected=[r["seconds"] for r in frames],
                     uncertain=[r["seconds"] for r in frames if r["uncertain"]],
                     identity_error=identity.get("error"), detail_times=identity.get("examples", []),
                     program_approved=bool(review.get("approved") and not review.get("issues")),
                     program_attempts=attempts, measured=len(values),
                     values=[v if type(v) in (float, int) else None for v in values])
        if clean:
            audit["answer_type"] = result.get("brief", {}).get("answer_type")
            audit["guide_used"] = bool(identity.get("guide"))
            audit["guide"] = [dict(label=clean(g["label"]), markers=clean(g["markers"]))
                              for g in identity.get("guide", [])]
            audit["checks"] = [
                dict(seconds=c["seconds"], subjects=[{k: clean(s[k]) for k in
                     ("identity", "location", "features", "status")} for s in c["subjects"]])
                for c in identity.get("checks", [])
            ]
            for attempt, raw in zip(attempts, result.get("attempts", []), strict=True):
                attempt["issues"] = list(map(clean, raw["issues"]))
            audit["features"] = list(map(clean, identity.get("features", [])))
            audit["groups"] = [dict(refs=g["refs"], status=g["status"], label=clean(g["label"]),
                                    basis=clean(g["basis"])) for g in identity.get("groups", [])]
            audit["identified"] = [dict(seconds=r["seconds"], labels=list(map(clean, r["labels"])),
                                        uncertain=list(map(clean, r["uncertain"])),
                                        visible_refs=r["visible_refs"], uncertain_refs=r["uncertain_refs"])
                                   for r in frames if "visible_refs" in r]
            audit["computed_answer"] = clean(result.get("answer", ""))
        yield audit


def frame_batch(clip, query, seconds, reply, clean):
    """Keep only public reader output and its input order. Positions are one-based.

    Preserve repeated labels, empty rows and even invalid positions for diagnosis.
    No pixels, provider metadata, private reasoning or generated code enter the trace.
    """
    rows = [dict(position=r.position, labels=list(map(clean, r.labels)),
                 uncertain=list(map(clean, r.uncertain)), note=clean(r.note)) for r in reply.rows]
    return dict(clip=clip, query=clean(query), seconds=seconds, rows=rows)


def worker(root, backend, agent, mode, index, slot, search_provider="public", *,
           gpt_model=None, trace_frames=False, trace_methods=False, trace_io=False,
           answer_mode=DEFAULT_ANSWER_MODE):
    """Install the trial adapter only in this one-use child process."""
    if (root / "PAUSE").exists():
        sys.exit("Paused between attempts.")
    def private(event, args):
        if event == "open" and isinstance(args[0], (str, bytes)) and os.path.basename(os.fsdecode(args[0])) == ".env":
            raise PermissionError
    sys.addaudithook(private)
    from openai import DefaultHttpxClient
    from pydantic import SecretStr
    from gaia_agent import config, create_agent
    from gaia_agent.benchmark.compare import _outage, _safe
    from gaia_agent.benchmark.course import Task
    from gaia_agent.benchmark.trial_models import Trial, TrialModels, GPT, QWEN, QWEN_VISION
    from gaia_agent.memory import EvidenceStore
    from gaia_agent.models import model_errors

    _check_answer_mode(answer_mode)
    checksums = _input_lock(root)
    task = Task(**json.loads(_frozen_file(root, "questions.json", checksums))[index])
    with ExitStack() as stack:
        # Keep the two destinations distinct. Never forward a search credential
        # to a model, including when a Qwen worker has only the search key.
        credentials = json.load(sys.stdin)
        key = SecretStr(credentials["openai"]) if backend == "gpt" else None
        brave_key = SecretStr(credentials.get("brave", "")) if search_provider in ("auto", "brave") else None
        tavily_key = SecretStr(credentials.get("tavily", "")) if search_provider == "tavily" else None
        del credentials
        if search_provider != "public" and not (tavily_key or brave_key):
            raise RuntimeError("Missing selected search credential.")
        trial = Trial(root, task.question, slot, brave_key=brave_key, tavily_key=tavily_key, fallback=search_provider == "auto")
        if backend == "gpt":
            if not key:
                raise RuntimeError("Missing GPT credential.")
            transport = DefaultHttpxClient(event_hooks={"response": [trial.meter]}, follow_redirects=False)
            trial.client = stack.enter_context(config.create_client(key=key, http_client=transport))

        def clean(text):
            return _safe(_safe(text, key), brave_key or tavily_key)

        if trace_io:
            from scripts.trial_trace import TrialTrace

            trace = TrialTrace(trial)
            trace.bind(stack, transport)

        if trace_frames:
            from gaia_agent.tools import toolbox

            batches = []

            def capture(clip, query, seconds, reply):
                batches.append(frame_batch(clip, query, seconds, reply, clean))

            # Only this disposable worker sees the callback. Nothing is fed back to the agent.
            traced = partial(toolbox.collect_frames, on_batch=capture)
            stack.enter_context(patch.object(toolbox, "collect_frames", traced))
        disabled = feature_settings(root)
        agent_obj = create_agent(agent, trial, model_factory=TrialModels, native_reasoning=mode == "on",
                                 search={"matched": True, "fallback": trial.fallback},
                                 answer_mode=answer_mode, disabled_features=disabled,
                                 max_calls=config.DEFAULT_MAX_CALLS, timeout=300, search_provider=search_provider,
                                 default_model=(gpt_model or GPT) if backend == "gpt" else QWEN)
        # No per-role overrides. Readers and controller must use the same GPT model.
        store = EvidenceStore(Path.cwd() / "store")
        if store.list_artifacts():
            raise RuntimeError("Dirty store")
        attachment = None
        if task.file_name:
            data = _frozen_file(root, task.file_name, checksums)
            attachment = store.put(task.file_name, data).id
        started = monotonic()
        answer, error, outage = "", "", {}
        try:
            result = agent_obj(task, store=store, file_id=attachment)
            answer = clean(result.answer)
        except Exception as exc:
            # Never log exception bodies, which may contain model text or credentials.
            error = type(exc).__name__
            outage = {**_outage(exc), **_quota_reason(exc)}
            if trace_methods:
                outage["failure_site"] = _failure_site(exc)
        run = agent_obj.last_run or {}
        entries = run["memory"].entries if run else []
        # Delegated executions also have a proof row. Count the execution once.
        tools = Counter(row.tool for row in entries if row.provenance.get("scope") != "computation")
        measurements = list(frame_audit(entries, clean=clean if trace_frames else None))
        for measurement in measurements:
            for attempt in measurement["program_attempts"]:
                if attempt["sandbox_attempted"]:
                    tools["execute_python"] += 1
        failures = Counter(row.error["code"] for row in entries if row.error)
        for execution in run.get("executions", []):
            tools["execute_python"] += 1
            if execution.get("error"):
                failures[execution["error"]["code"]] += 1
            elif execution.get("status") == "revision_required":
                failures["revision_required"] += 1
        data = dict(index=index, task_id=task.task_id, backend=backend, agent=agent, mode=mode,
                    vision_model=(gpt_model or GPT) if backend == "gpt" else QWEN_VISION,
                    model=(gpt_model or GPT) if backend == "gpt" else QWEN, disabled_features=disabled, answer=answer, error=error,
                    answer_mode=answer_mode, verify_answer=answer_mode == "review",
                    submission_status=run.get("submission_status"),
                    verified=not error and bool(run.get("verified")),
                    settings=run.get("settings", {}), attempts_reviewed=len(run.get("attempts", [])),
                    used_final=trial.models.final_used, search_requests=trial.models.budget.searches,
                    calls=trial.models.calls, max_calls=trial.models.max_calls,
                    calls_by_role=dict(trial.models.calls_by_role),
                    calls_by_model_role=model_role_counts(trial.models.calls_by_role),
                    seconds=round(monotonic()-started, 2), tools=tools,
                    tool_errors=failures, frame_measurements=measurements,
                    tool_retries=getattr(trial.models, "tool_retries", []),
                    searches=trial.searches, transcriptions=trial.transcriptions,
                    search_provider=search_provider, search_events=trial.search_events,
                    model_errors=model_errors(trial.models.usage),
                    slots_erased=trial.cleared, **outage, **measures(trial.receipts))
        if trace_frames:
            data["frame_batches"] = batches
        if trace_methods:
            from gaia_agent.tracing.llm_io import _public

            audit = {k: run.get(k, []) for k in ("programs", "executions", "attempts")}
            # Preserve the independent task definition for every revision. Only
            # the last revision owns the active operation and inventory records.
            data["output_validation"] = run.get("output_validation")
            audit["methods"] = run.get("plans", [])
            for section in ("plan_changes", "contract_history", "requirements", "execution", "inventory"):
                if section in run:
                    audit[section] = run[section]
            if decision := run.get("decision_context"):
                audit["stopped"] = decision.get("stopped")
                if decision.get("selection_basis"):
                    audit["selection_basis"] = decision["selection_basis"]
                audit["searches"] = decision.get("searches", [])
                if "proposal" in decision:
                    audit["proposal"] = decision["proposal"]
            elif run.get("submission_status") == "unreviewed":
                audit["stopped"] = run["explanation"]["stopped"]
            audit["observations"] = {row.id: row.text for row in entries if row.tool == "analyze_image"}
            audit["web"] = [dict(id=row.id, tool=row.tool, urls=row.urls, text=row.text, failed=row.failed)
                            for row in entries if row.tool in {"web_search", "read_wikipedia", "retrieve_webpage"}]
            data["method_trace"] = json.loads(clean(json.dumps(_public(audit), ensure_ascii=False)))
        if trace_io:
            data["trace_io"] = trace.export(clean)
        print(json.dumps(data, ensure_ascii=False))


def launch(root, backend, index, slot, key, *, brave_key=None, tavily_key=None, fallback=False, gpt_model=None,
           trace_frames=False, trace_methods=False, trace_io=False, answer_mode=DEFAULT_ANSWER_MODE):
    """Persist the answer, counters and any opted-in frame trace after cleanup."""
    agent, mode = CONFIGS[slot]
    _check_answer_mode(answer_mode)
    label = f"{backend}-{agent}-{mode}"
    dest = root / "attempts" / label / f"{index:02}.json"
    if dest.exists():
        return
    provider = "tavily" if tavily_key else "auto" if fallback else "brave" if brave_key is not None else "public"
    with tempfile.TemporaryDirectory(prefix="gaia-trial-") as work:
        env = dict(PATH=f"{PROJECT}/.venv/bin:/usr/local/bin:/usr/bin:/bin", HOME=work,
                   TMPDIR=work, XDG_CACHE_HOME=work, LANG="C.UTF-8", PYTHONDONTWRITEBYTECODE="1")
        cmd = [sys.executable, "-I", "-B", str(Path(__file__).resolve()), str(root), backend,
               "--child", str(index), str(slot), "--search-provider", provider]
        if gpt_model:
            cmd.extend(["--gpt-model", gpt_model])
        if trace_frames:
            cmd.append("--trace-frames")
        if trace_methods:
            cmd.append("--trace-methods")
        if trace_io:
            cmd.append("--trace-io")
        cmd.extend(["--answer-mode", answer_mode])
        credentials = {"openai": key.get_secret_value()} if backend == "gpt" else {}
        if tavily_key is not None:
            credentials["tavily"] = tavily_key.get_secret_value()
        elif brave_key is not None:
            credentials["brave"] = brave_key.get_secret_value()
        reply = subprocess.run(cmd, input=json.dumps(credentials), cwd=work, env=env,
                               text=True, capture_output=True, timeout=600)
        if (root / "PAUSE").exists() and reply.returncode:
            raise RuntimeError("Paused between attempts.")
        if reply.returncode:
            raise RuntimeError(f"Trial worker failed for {label}/{index}. No prediction recorded.")
        row = json.loads(reply.stdout)
    row["cache_cleared"] = row.pop("slots_erased") and not Path(work).exists()
    if not row["cache_cleared"]:
        raise RuntimeError("Cache cleanup failed.")
    if row.get("search_provider", "public") != provider:
        raise RuntimeError("Unexpected search provider in the worker response.")
    try:
        actual = recorded_answer_mode(row)
    except ValueError as exc:
        raise RuntimeError("Unexpected answer verification in the worker response.") from exc
    if actual != answer_mode:
        raise RuntimeError("Unexpected answer verification in the worker response.")
    # An unresolved run intentionally withholds its answer before selection.
    withheld = row.get("submission_status") == "unresolved" and row.get("answer") == ""
    if (answer_mode == "final" and not row["error"] and not withheld
            and not row.get("calls_by_role", {}).get("final_decision")):
        raise RuntimeError("Missing final decision in the worker response.")
    if gpt_model and (row.get("model") != gpt_model or row.get("vision_model") != gpt_model):
        raise RuntimeError("Unexpected GPT model in the worker response.")
    outcomes = {event["outcome"] for event in row.get("search_events", [])}
    service = "Tavily" if provider == "tavily" else "Brave"
    if "search_auth" in outcomes:
        raise RuntimeError(f"{service} search credentials rejected. Batch stopped with the question still pending.")
    if "search_quota" in outcomes:
        # Keep the interrupted attempt and its expenses outside the scored paths.
        pending = root / "interruptions" / label
        pending.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(mode="w", dir=pending, prefix=f"{index:02}-", suffix=".json",
                                         encoding="utf-8", delete=False) as record:
            json.dump(dict(row, error="ToolUnavailable", tool_error_code="search_quota"), record)
        raise RuntimeError(f"{service} search plan limit reached. Batch stopped with the question still pending.")
    if row.get("quota_reason") == "key_spend_limit":
        raise RuntimeError("OpenAI API key spending limit reached. Question left pending until the limit changes.")
    if row.get("quota_reason") == "insufficient_quota":
        raise RuntimeError("OpenAI quota exhausted. Question left pending until quota is available.")
    if row["error"] in ("AuthenticationError", "RateLimitError", "PermissionDeniedError"):
        raise RuntimeError(f"Provider stopped the batch ({row['error']}).")
    # A connection outage can take down a whole lane in seconds. If the
    # provider never responded, leave this question pending for resume.
    disconnected = backend == "gpt" and row["error"] == "APIConnectionError"
    if disconnected and not (row["text_calls"] or row.get("vision_calls")):
        raise RuntimeError("No OpenAI response. Batch stopped with the question still pending.")
    if trace_io:
        from scripts.trial_trace import save_trace

        save_trace(root, label, index, row.pop("trace_io"))
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("x", encoding="utf-8") as out:
        json.dump(row, out, ensure_ascii=False, indent=2)
    print(label, index, row["error"] or "ok", row["calls"], row["seconds"], flush=True)
    if disconnected:
        raise RuntimeError("Lost connection to OpenAI. Saved the interrupted attempt and stopped the batch.")
    if (row["error"] == "BadRequestError" and row["calls"] == 1
            and row.get("model_errors") == [{"role": "planner", "status": 400}]):
        # A bad shared response schema can reject every task before any work.
        raise RuntimeError("OpenAI rejected the initial planner request. Check the schema before resuming.")


@contextmanager
def search_conditions(root, provider, *, checksums, pending, gpt_model=None, answer_mode=DEFAULT_ANSWER_MODE):
    """Keep search, answer mode and the GPT vision reader fixed.

    Older checkpoints predate the provider field and always used public search.
    Lock the provider choice before either backend can write a first prediction.
    """
    from gaia_agent.benchmark.trial_models import GPT

    attempts = root / "attempts"
    attempts.mkdir(exist_ok=True)
    path = attempts / ".search-provider"
    model_path = attempts / ".gpt-model"
    review_path = attempts / ".answer-verification"
    if attempts.is_symlink() or path.is_symlink() or model_path.is_symlink() or review_path.is_symlink():
        raise ValueError("Refusing a linked trial.")
    with path.open("a+") as marker:
        fcntl.flock(marker, fcntl.LOCK_EX)
        marker.seek(0)
        saved = marker.read().strip()
        providers = {saved} if saved else set()
        # Pin the experiment before launching any child so concurrent runs cannot mix modes.
        _check_answer_mode(answer_mode)
        # Preserve both original marker values, even when resuming an empty trial.
        review = {"review": "on", "direct": "off", "final": "final"}[answer_mode]
        if review_path.exists() and review_path.read_text() != review:
            raise ValueError("Use a separate trial root for each answer mode.")
        saved_model = model_path.read_text().strip() if model_path.exists() else ""
        if gpt_model and saved_model and saved_model != gpt_model:
            raise ValueError("Use a separate trial root for each GPT model.")
        previous = _input_lock(root)
        if previous is not None and previous != checksums:
            raise ValueError("Trial inputs changed. Use a fresh trial root.")
        for path in attempts.glob("*/[0-9]*.json"):
            if pending and previous is None:
                raise ValueError("Cannot resume unpinned attempts. Use a fresh trial root.")
            if path.is_symlink() or path.parent.is_symlink():
                raise ValueError("Refusing a linked trial.")
            row = json.loads(path.read_text())
            if recorded_answer_mode(row) != answer_mode:
                raise ValueError("Use a separate trial root for each answer mode.")
            providers.add(row.get("search_provider", "public"))
            if gpt_model and path.parent.name.startswith("gpt-"):
                if row.get("model", GPT) != gpt_model:
                    raise ValueError("Use a separate trial root for each GPT model.")
                if pending and row.get("vision_model") != gpt_model:
                    raise ValueError("Use a fresh trial root for GPT vision. Older GPT attempts used local vision.")
        if providers - {provider}:
            raise ValueError("Use a separate trial root for each search provider.")
        yield  # A configuration error should leave a new root available for either provider.
        if not pending:
            return
        if previous is None:
            with (root / "input-checksums.json").open("x", encoding="utf-8") as out:
                json.dump(checksums, out, sort_keys=True, indent=2)
        if not saved:
            marker.write(provider)
        if not review_path.exists():
            review_path.write_text(review)
        if gpt_model and not saved_model:
            model_path.write_text(gpt_model)


def feature_settings(root, requested=None):
    """Pin switches for all workers. Older runs used all features."""
    marker = root / "disabled-features.json"
    if requested is not None:
        wanted = sorted(set(requested))
        if not marker.exists() and wanted:
            if any((root / "attempts").glob("*/[0-9]*.json")):
                raise ValueError("Use a fresh run for feature changes.")
            marker.write_text(json.dumps(wanted))
        if wanted != feature_settings(root):
            raise ValueError("Feature settings differ from this run.")
    return json.loads(marker.read_text()) if marker.exists() else []


def check_test_profile(root, args, model):
    """Reject drift on a staged benchmark trial before using any credentials.

    Check both the launcher and each isolated worker, including resumed runs.
    Ordinary local experiments have no test manifest and keep their own settings.
    """
    path = root / "test.json"
    if path.is_symlink():
        raise ValueError("Refusing a linked test manifest.")
    if not path.exists():
        return
    from scripts.prepare_gaia import agent_digest

    lock = root / "input-checksums.json"
    meta = json.loads(path.read_bytes())
    if (meta.get("split") != "2023/test" or meta.get("agent_sha256") != agent_digest()
            or lock.is_symlink() or not lock.is_file()
            or meta.get("inputs") != hashlib.sha256(lock.read_bytes()).hexdigest()):
        raise ValueError("Staged test inputs or agent code changed.")
    # The release manifest pins Review even when ordinary trials default to Final.
    if args.answer_mode is None:
        args.answer_mode = "review"
    profile = CONFIGS[args.child[1]] if args.child else (args.agent, args.mode)
    if (profile != ("code", "on") or args.backend != "gpt" or model != "gpt-5.6-luna"
            or args.search_provider != "tavily" or args.answer_mode != "review" or args.disable_feature
            or not args.trace_methods):
        raise ValueError("Staged test requires Luna Code low, Tavily, review and --trace-methods.")


def main():
    """Run four fixed worker lanes, keeping no state between questions."""
    from gaia_agent.benchmark.trial_models import GPT, GPT_MODELS

    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("backend", choices=("qwen", "gpt"))
    parser.add_argument("--gpt-model", choices=GPT_MODELS,
                        help=f"Use this GPT model for language and vision (default {GPT}).")
    parser.add_argument("--search-provider", choices=("public", "brave", "tavily", "auto"), default="public",
                        help="Use public endpoints, Tavily only, Brave only, or public first with Brave fallback (auto). "
                             "Both brave and auto require a Brave key. Use a separate root per choice.")
    parser.add_argument("--child", type=int, nargs=2, help=argparse.SUPPRESS)
    parser.add_argument("--answer-mode", choices=ANSWER_MODES, action="append", default=[],
                        help="Default final. Direct submits the first eligible proposal. "
                             "Review independently evaluates it. Program review stays enabled.")
    parser.add_argument("--trace-frames", action="store_true",
                        help="Save per-image labels, uncertainties and notes in local trial JSON. "
                             "These may contain sensitive video content.")
    parser.add_argument("--trace-methods", action="store_true",
                        help="Save plans, web and image findings, programs, executions and reviews in local trial JSON. "
                             "These may contain sensitive task data.")
    parser.add_argument("--trace-io", action="store_true",
                        help="Save private GPT exchanges and tool events separately under traces/. "
                             "Redacted traces still contain questions, prompts, code and source text.")
    keys = parser.add_mutually_exclusive_group()
    keys.add_argument("--project-key", dest="source", action="store_const", const="project",
                      help="Require project credentials for the selected services.")
    keys.add_argument("--process-key", dest="source", action="store_const", const="process",
                      help="Use only exported credentials. Skip project settings.")
    subset = parser.add_mutually_exclusive_group()
    subset.add_argument("--limit", type=int, help="Run the first N questions. Default: the entire manifest.")
    subset.add_argument("--index", type=int, help="Run a single zero-based question index.")
    parser.add_argument("--agent", choices=("llm", "code"), help="Limit the run to one agent.")
    parser.add_argument("--mode", choices=("off", "on"), help="Limit the run to one reasoning setting.")
    parser.add_argument("--disable-feature", action="append", default=[],
                        choices=("comparison", "video", "classification"), help="Repeatable development ablation.")
    args = parser.parse_args()
    if len(args.answer_mode) > 1:
        parser.error("Choose --answer-mode once per trial.")
    args.answer_mode = args.answer_mode[0] if args.answer_mode else None
    if args.gpt_model and args.backend != "gpt":
        parser.error("--gpt-model requires the gpt backend.")
    if args.trace_io and args.backend != "gpt":
        parser.error("--trace-io requires the gpt backend.")
    model = (args.gpt_model or GPT) if args.backend == "gpt" else None
    root = args.root.resolve()
    try:
        check_test_profile(root, args, model)
    except ValueError as exc:
        parser.error(str(exc))
    answer_mode = args.answer_mode or DEFAULT_ANSWER_MODE
    if args.child:
        index, slot = args.child
        return worker(root, args.backend, *CONFIGS[slot], index, slot, args.search_provider,
                      gpt_model=model, trace_frames=args.trace_frames, trace_methods=args.trace_methods,
                      trace_io=args.trace_io, answer_mode=answer_mode)
    if (root / "split.json").exists():
        pinned = json.loads((root / "split.json").read_text()).get("repeat_mode")
        if pinned and args.mode != pinned:
            parser.error(f"This development run requires --mode {pinned}.")
    try:
        questions, checksums = read_inputs(root)
    except ValueError as exc:
        parser.error(str(exc))
    count = len(questions)
    if args.index is not None and not 0 <= args.index < count:
        parser.error(f"--index must be between 0 and {count - 1}.")
    if args.limit is not None and not 1 <= args.limit <= count:
        parser.error(f"--limit must be between 1 and {count}.")
    # Keep the original slot numbers even for a single retest. Never overwrite a
    # frozen answer. A fresh root keeps retests separate from baseline scores.
    indices = list(range(args.limit or count)) if args.index is None else [args.index]
    pending = [(i, s) for i in indices for s, (agent, mode) in enumerate(CONFIGS)
               if args.agent in (None, agent) and args.mode in (None, mode)
               and not (root / "attempts" / f"{args.backend}-{agent}-{mode}" / f"{i:02}.json").exists()]
    if (root / "PAUSE").exists():
        return
    key, options = None, {}
    if args.answer_mode:
        options["answer_mode"] = answer_mode
    if args.gpt_model:
        options["gpt_model"] = args.gpt_model
    if args.trace_frames:
        options["trace_frames"] = True
    if args.trace_methods:
        options["trace_methods"] = True
    if args.trace_io:
        options["trace_io"] = True
    try:
        with search_conditions(root, args.search_provider, checksums=checksums, pending=bool(pending),
                               gpt_model=model, answer_mode=answer_mode):
            feature_settings(root, args.disable_feature)
            if not pending:
                return
            from gaia_agent import config
            if args.search_provider != "public":
                options.update(config.search_credentials("tavily" if args.search_provider == "tavily" else "brave", args.source or "auto"))
                options["fallback"] = args.search_provider == "auto"
            if args.backend == "gpt":
                key = config.batch_key(args.source or "auto", official_only=True)
    except ValueError as exc:
        parser.error(str(exc))
    if args.backend == "gpt" or args.search_provider != "public":
        # Run one real question before starting four workers. A rejected
        # credential stops here if the question uses that service.
        index, slot = pending.pop(0)
        launch(root, args.backend, index, slot, key, **options)

    remaining = set(pending)
    stopped = Event()

    def lane(slot):
        # Rotate the starting question so the workers do not hammer one source.
        start = slot * len(indices) // len(CONFIGS)
        for index in indices[start:] + indices[:start]:
            if stopped.is_set() or (root / "PAUSE").exists():
                return
            if (index, slot) in remaining:
                try:
                    launch(root, args.backend, index, slot, key, **options)
                except Exception:
                    # Let other workers finish cleanup, but start no new work.
                    stopped.set()
                    raise

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lane, range(4)))


if __name__ == "__main__":
    try:
        main()
    except RuntimeError as exc:
        sys.exit(str(exc))
