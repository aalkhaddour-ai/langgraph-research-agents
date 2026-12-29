"""Export a named local experiment to the configured Langfuse project.

An explicit, separate command sends redacted traces after inference. Workers
never get Langfuse credentials, and a failed upload never repeats a prediction.
See docs/traced-experiments.md for the two commands and data boundaries.
"""

import argparse
import hashlib
import json
import os
import re
import sys
from datetime import datetime
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import sleep
from urllib.parse import urlsplit

import httpx

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def client_for(settings):
    """Use only the specified project. Never follow redirects with credentials."""
    host = next((settings.get(k, "").strip().rstrip("/") for k in
                 ("LANGFUSE_BASE_URL", "LANGFUSE_HOST", "LANGFUSE_URL", "LANGFUSE_API_URL")
                 if settings.get(k, "").strip()), "")
    public, secret = (settings.get(f"LANGFUSE_{part}_KEY", "").strip() for part in ("PUBLIC", "SECRET"))
    if not host or not (public and secret):
        raise SystemExit("Langfuse requires the project URL, public key and secret key.")
    url = urlsplit(host)
    local = url.hostname in ("localhost", "127.0.0.1", "::1")
    if (not url.hostname or url.username is not None or url.query or url.fragment or
            not (url.scheme == "https" or local and url.scheme == "http")):
        raise SystemExit("Use an HTTPS Langfuse base URL or a loopback HTTP address.")
    if url.path.endswith("/api/public"):
        host = host.removesuffix("/api/public")
    return httpx.Client(base_url=host + "/", auth=(public, secret), follow_redirects=False,
                        timeout=45, trust_env=False, headers={"x-langfuse-ingestion-version": "4"})


def project_id(client):
    """Verify access before sending any trace data. Do not log the response."""
    result = request(client, "GET", "api/public/projects")
    rows = result.json()["data"]
    if len(rows) != 1 or not re.fullmatch(r"[a-zA-Z0-9_-]+", rows[0]["id"]):
        raise SystemExit("Use credentials scoped to a single Langfuse project.")
    return rows[0]["id"]


def request(client, method, path, **kwargs):
    """Bound retries on temporary service errors. Every write has a stable ID."""
    for delay in (2, 5, 15, None):
        response = client.request(method, path, **kwargs)
        if response.status_code not in (429, 502, 503, 504) or delay is None:
            return response.raise_for_status()
        retry = response.headers.get("retry-after", "")
        pause = max(delay, int(retry)) if retry.isdecimal() else delay
        if pause > 90:
            response.raise_for_status()
        sleep(pause)


def compact(value):
    """Use JSON strings for nested OTLP inputs so the UI can expand individual fields."""
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def identifier(seed, size=32):
    return hashlib.sha256(seed.encode()).hexdigest()[:size]


def attributes(values):
    """Encode the few OTLP attribute types used by the experiment."""
    def typed(v):
        if isinstance(v, list):
            return {"arrayValue": {"values": [typed(x) for x in v]}}
        return {"stringValue": str(v)}

    return [{"key": k, "value": typed(v)} for k, v in values.items() if v is not None]


def time_range(event):
    start = int(datetime.fromisoformat(event["started_at"]).timestamp() * 1_000_000) * 1000
    return start, start + max(1, event["duration_ms"]) * 1_000_000


def spans(experiment, key, task, row, events):
    """Convert one prediction to a root and ordered children with the original timings.

    Synchronous model calls inside tools become children of those tools. Actual
    model usage belongs only on generations. Scores are posted after scoring.
    """
    from gaia_agent.tracing.expenses import TEXT_RATES
    from scripts.trial_trace import sanitize

    slug, _, idx = key.split("/")
    name = experiment["name"]
    trace = identifier(name + "/" + key)
    effort = "low" if row["mode"] == "on" else "off"
    title = f"Q{idx} · {slug} · {row['agent']} · {effort}"
    shared = {
        "langfuse.trace.name": title, "langfuse.session.id": name,
        "langfuse.trace.tags": ["GAIA", name, slug, row["agent"], effort],
        "langfuse.trace.metadata.commit": experiment["commit"],
        "langfuse.trace.metadata.question_index": idx,
        "langfuse.trace.metadata.model": row["model"],
        "langfuse.trace.metadata.agent": row["agent"],
        "langfuse.trace.metadata.reasoning": effort,
    }

    def build(number, label, kind, start, end, inputs, outputs, *, parent=None, failure=False, extra=None):
        data = {"langfuse.observation.type": kind, "langfuse.observation.input": compact(inputs),
                "langfuse.observation.output": compact(outputs), **shared, **(extra or {})}
        if failure:
            data["langfuse.observation.level"] = "ERROR"
        span = dict(traceId=trace, spanId=identifier(f"{trace}/{number}", 16), name=label, kind=1,
                    startTimeUnixNano=str(start), endTimeUnixNano=str(end), attributes=attributes(data),
                    status={"code": 2 if failure else 1})
        if parent:
            span["parentSpanId"] = parent
        return span

    events = sanitize(events)
    times = list(map(time_range, events))
    if not times:
        raise ValueError("Missing request timeline.")
    start, end = min(a for a, _ in times), max(b for _, b in times)
    fields = ("answer", "verified", "error", "failure_site", "calls", "max_calls", "calls_by_role",
              "seconds", "searches", "tools", "tool_errors", "cache_cleared", "output_validation")
    report = {k: row[k] for k in fields if k in row}
    if "calls_by_model_role" in row:
        report["calls_by_role"] = row["calls_by_model_role"]
    root = build(0, title, "agent", start, end, sanitize({"question": task["question"]}),
                 sanitize(report), failure=bool(row["error"]))
    result, stack = [root], []
    for i, (event, (a, b)) in enumerate(zip(events, times, strict=True), 1):
        while stack and stack[-1][0] < b - 1_000_000:
            stack.pop()
        parent = stack[-1][1] if stack else root["spanId"]
        llm = event["kind"] == "llm"
        extra = {"langfuse.observation.metadata.status": event["status"]}
        if llm:
            # A role can use a different model. Export only recognized receipt
            # names and retain the configured trial label for older traces.
            receipt = event.get("usage")
            if not isinstance(receipt, dict):
                receipt = {}
            model = receipt.get("model")
            if (not isinstance(model, str) or model not in TEXT_RATES
                    or receipt.get("provider", "openai") != "openai"):
                model = row["model"]
            extra["langfuse.observation.model.name"] = model
            n, m = receipt.get("input_tokens"), receipt.get("output_tokens")
            if all(type(count) is int and count >= 0 for count in (n, m)):
                extra["langfuse.observation.usage_details"] = compact(dict(input=n, output=m, total=n + m))
            usd = receipt.get("estimated_usd")
            if type(usd) in (int, float) and 0 <= usd < float("inf"):
                extra["langfuse.observation.cost_details"] = compact({"total": usd})
        span = build(i, f"{i:02} · {event['name']}", "generation" if llm else "tool", a, b,
                     event["input"], event["output"], parent=parent, extra=extra,
                     failure=not 200 <= event["status"] < 300)
        result.append(span)
        if not llm:
            stack.append((b, span["spanId"]))
    return result


def send(client, batch):
    """One trace per OTLP request. A partial acknowledgement is not a completed export."""
    resource = {"attributes": attributes({"service.name": "gaia-experiments"})}
    scope = {"scope": {"name": "gaia.trial"}, "spans": batch}
    body = {"resourceSpans": [{"resource": resource, "scopeSpans": [scope]}]}
    response = request(client, "POST", "api/public/otel/v1/traces", json=body)
    if response.content and "json" in response.headers.get("content-type", ""):
        errors = response.json().get("partialSuccess") or {}
        if int(errors.get("rejectedSpans", 0)):
            raise SystemExit("Langfuse rejected some spans. This trace is still pending.")


def save(path, data):
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as f:
        json.dump(data, f, indent=2)
    Path(f.name).replace(path)


def pages(client, endpoint, **query):
    """Read the cursor APIs, including short pages with a cursor."""
    while True:
        page = request(client, "GET", "api/public/" + endpoint, params=query).json()
        yield from page["data"]
        cursor = page["meta"].get("cursor")
        if not cursor:
            break
        query["cursor"] = cursor


def verify(client, root):
    """Check all root IDs plus one complete request timeline without printing any content."""
    meta = json.loads((root / "experiment.json").read_text())
    sent = json.loads((root / "langfuse.json").read_text())
    expected = {identifier(meta["name"] + "/" + key) for key in sent}
    filters = dict(sessionId=meta["name"], fromStartTime=meta["started_at"], limit=100)
    rows = list(pages(client, "v2/observations", **filters, isRootObservation="true"))
    if {r["traceId"] for r in rows} != expected or len(rows) != len(sent):
        raise SystemExit(f"Found {len(rows)} remote roots. Expected {len(sent)}. Retry verification later.")
    key = next(iter(sent))
    slug, config, index = key.split("/")
    events = json.loads((root / slug / "traces" / config / f"{index}.json").read_text())
    trace = identifier(meta["name"] + "/" + key)
    data = list(pages(client, "v2/observations", **filters, traceId=trace, fields="core,basic,io,usage,model"))
    ids = {identifier(f"{trace}/{i}", 16) for i in range(len(events) + 1)}
    if {r["id"] for r in data} != ids or len(data) != len(ids):
        raise SystemExit(f"Found {len(data)} observations in sample. Expected {len(ids)}.")
    if any(not r.get("input") or not r.get("output") or r.get("public") for r in data):
        raise SystemExit("Check observation I/O and privacy settings.")
    llm = [r for r in data if r["type"] == "GENERATION"]
    if len(llm) != sum(e["kind"] == "llm" for e in events):
        raise SystemExit("Model observation type mismatch.")
    print(f"Verified {len(rows)} session traces. Sample {key} has {len(data)} observations "
          f"with I/O, {len(llm)} generations, {sum(bool(r.get('usageDetails')) for r in llm)} metered.")
    if (root / "langfuse-scores.json").exists():
        flags = json.loads((root / "matches.json").read_text())
        wanted = {identifier("score/" + sent[k].split("/")[-1]): (sent[k].split("/")[-1], v)
                  for k, v in flags.items() if v is not None}
        found = {}
        for i in range(0, len(wanted), 50):
            batch = ",".join(list(wanted)[i:i + 50])
            for record in pages(client, "v3/scores", id=batch, name="exact_match", fields="subject", limit=100):
                found[record["id"]] = (record["subject"]["id"], record["value"])
        if found != wanted:
            raise SystemExit(f"Confirmed {len(found)} of {len(wanted)} score IDs. Check values or retry later.")
        print(f"Verified {len(found)} remote scores against their trace IDs and local results.")


def send_scores(client, path, sent, scored, flags):
    """Post arrays to the current scores API. Never mark a partial batch as complete."""
    if (flags.keys() != sent.keys() or any(v is not None and type(v) is not bool for v in flags.values())
            or any(flags.get(k) is not v for k, v in scored.items())):
        raise ValueError("Scores must match the complete exported run.")
    pending = [k for k, v in flags.items() if v is not None and k not in scored]
    for i in range(0, len(pending), 50):
        batch = pending[i:i + 50]
        payload = []
        for key in batch:
            trace = sent[key].split("/")[-1]
            payload.append(dict(id=identifier("score/" + trace), name="exact_match", value=int(flags[key]),
                                traceId=trace, dataType="BOOLEAN"))
        response = request(client, "POST", "api/public/scores", json=payload)
        if response.status_code == 207:
            raise SystemExit("Some scores were rejected. Inspect the batch before resuming.")
        scored.update({key: flags[key] for key in batch})
        save(path, scored)


def export(client, project, root, *, limit=None, with_scores=False):
    """Upload only completed attempts. Never read or transmit reference answers."""
    meta = json.loads((root / "experiment.json").read_text())
    name = meta["name"]
    if not re.fullmatch(r"[a-zA-Z0-9._-]{1,120}", name):
        raise SystemExit("Use a simple alphanumeric experiment name.")
    base = f"{client.base_url}project/{project}"
    links = root / "langfuse.json"
    tracking = root / "langfuse-scores.json"
    sent = json.loads(links.read_text()) if links.exists() else {}
    scored = json.loads(tracking.read_text()) if tracking.exists() else {}
    if any(v != base + "/traces/" + identifier(name + "/" + k) for k, v in sent.items()):
        raise SystemExit("This experiment is associated with another project or name.")
    count = 0
    for slug, model in meta["models"].items():
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", slug):
            raise ValueError("Bad model label.")
        folder = root / slug
        from scripts.run_trials import read_inputs
        if folder.is_symlink() or any((folder / d).is_symlink() for d in ("attempts", "traces")):
            raise ValueError("Linked trial directory.")
        tasks, _ = read_inputs(folder)
        for path in sorted((folder / "attempts").glob("gpt-*/*.json")):
            key = f"{slug}/{path.parent.name}/{path.stem}"
            if key in sent:
                continue
            timeline = folder / "traces" / path.parent.name / path.name
            if any(p.is_symlink() or p.parent.is_symlink() for p in (path, timeline)):
                raise ValueError("Linked prediction or trace.")
            try:
                row = json.loads(path.read_text())
            except json.JSONDecodeError:
                # The launcher may still be writing this prediction. Never skip it at scoring.
                if with_scores:
                    raise
                continue
            task = tasks[row["index"]]
            if (task["task_id"] != row["task_id"] or row["model"] != model or not row["cache_cleared"]
                    or path.parent.name != f"gpt-{row['agent']}-{row['mode']}" or int(path.stem) != row["index"]):
                raise ValueError("Trace identity mismatch.")
            events = json.loads(timeline.read_text())
            batch = spans(meta, key, task, row, events)
            send(client, batch)
            sent[key] = f"{base}/traces/{batch[0]['traceId']}"
            save(links, sent)
            count += 1
            if limit is not None and count >= limit:
                break
        if limit is not None and count >= limit:
            break
    if with_scores:
        # This small local file is produced after the two prediction sets are sealed.
        send_scores(client, tracking, sent, scored, json.loads((root / "matches.json").read_text()))
    print(f"Uploaded {count} new traces. {len(sent)} total. {len(scored)} scored.")
    print(f"Session {base}/sessions/{name}")


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--project-key", action="store_true", help="Use the normal application configuration.")
    parser.add_argument("--check", action="store_true", help="Test project access without uploading.")
    parser.add_argument("--verify", action="store_true", help="Read back private remote traces without uploading.")
    parser.add_argument("--limit", type=int, help="Upload this many pending traces at most.")
    parser.add_argument("--with-scores", action="store_true", help="Sync sealed exact-match flags too.")
    args = parser.parse_args()
    if args.limit is not None and (args.limit < 1 or args.with_scores):
        parser.error("Use a positive --limit only when uploading without scores.")
    if args.project_key:
        from gaia_agent.config import load_config
        load_config()
    try:
        with client_for(os.environ) as client:
            project = project_id(client)
            print("Langfuse project authenticated.")
            if args.verify:
                verify(client, args.root)
            elif not args.check:
                export(client, project, args.root, limit=args.limit, with_scores=args.with_scores)
    except httpx.HTTPStatusError as exc:
        raise SystemExit(f"Langfuse HTTP {exc.response.status_code}. Check project access or retry later.") from None
    except (httpx.HTTPError, OSError, ValueError, KeyError, TypeError) as exc:
        raise SystemExit(f"Langfuse export stopped ({type(exc).__name__}). No exception bodies logged.") from None


if __name__ == "__main__":
    main()
