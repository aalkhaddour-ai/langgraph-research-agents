"""Run one guarded workflow comparison in two local, isolated checkouts.

Start with python -m scripts.workflow_comparison for an offline preview.
--live requires a verified price and known prior use. Each attempt has a
separate process, no references, a fresh agent and the same dispatch guard.
"""

import argparse
from collections import Counter
from contextlib import contextmanager, redirect_stdout, redirect_stderr
from datetime import datetime
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from unittest.mock import patch

import httpx

if __package__:
    from .comparison_limits import (AllowanceReached, Ledger, MADRID, MATRIX, MODEL, MeteredTransport,
                                    StopComparison, TARGET, today)
else:
    # A worker imports this script's meter, but runs the selected checkout's code.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from comparison_limits import (AllowanceReached, Ledger, MADRID, MATRIX, MODEL, MeteredTransport,
                                   StopComparison, TARGET, today)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "workflow" / "matched"
BASE = "a38010c559710e1e40015e20dafcb62cad4fa821"


def document():
    """A deterministic one-page fixture with the question inside its text."""
    from pypdf import PdfWriter
    from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

    writer = PdfWriter()
    page = writer.add_blank_page(570, 360)
    font = DictionaryObject({NameObject("/Type"): NameObject("/Font"),
                             NameObject("/Subtype"): NameObject("/Type1"),
                             NameObject("/BaseFont"): NameObject("/Helvetica")})
    page["/Resources"][NameObject("/Font")] = DictionaryObject({NameObject("/F1"): font})
    content = DecodedStreamObject()
    content.set_data(b"""BT /F1 13 Tf 30 300 Td (Warehouse   | Units accepted   | Units returned) Tj
    0 -25 Td (North   | 19   | 4) Tj 0 -25 Td (West   | 23   | 6) Tj
    0 -25 Td (South   | 36   | 5) Tj
    0 -42 Td (How many units were accepted across all three sites, less all returns?) Tj
    0 -20 Td (Return just the integer.) Tj ET""")
    page[NameObject("/Contents")] = content
    out = BytesIO()
    writer.write(out)
    return out.getvalue()


def fixture(name):
    """No expected answers, labels or answer-bearing file names reach the solver."""
    if name == "precision":
        return ("A monthly cost increased from 1600 to 1820. What is the percentage increase "
                "relative to the old cost? Return only the number with two decimal places, without %.", {})
    if name == "document":
        return "Answer the question in the attached report, following its answer instructions.", {
            "warehouse.pdf": document()}
    if name == "web":
        return ("Use web search to find the official RFC Editor publication of RFC 9110. Which "
                "numbered section defines the Retry-After header field? Return only its section number.", {})
    rows = (b"id,month,severity,minutes_to_human_reply,planned\n"
            b"K4,March,P1,16,no\nK8,March,P1,45,no\nK8,March,P1,45,no\n"
            b"K1,February,P1,48,no\nK5,March,P2,72,no\nK6,March,P1,15,no\n"
            b"K7,March,P1,90,yes\nK3,March,P1,33,no\n")
    rule = ("For each distinct incident ID in March, credit only unplanned P1 incidents with a "
            "human reply after more than 15 minutes. Credit USD 4 for each minute above 15. "
            "Count duplicate IDs only once. Cap the total credit at USD 180.")
    if name == "credits":
        return (rule + " Calculate the monthly credit from the attached CSV. Return only the "
                "dollar amount with two decimals, without currency symbols.", {"incidents.csv": rows})
    if name == "attachments":
        return ("Apply the attached agreement to the incident export. Use both files. Return "
                "the March credit in dollars with two decimals, without currency symbols.",
                {"agreement.txt": rule.replace("USD 4", "USD 3").encode(), "incidents.csv": rows})
    raise ValueError("Unknown comparison case")


def fixture_id(name):
    question, files = fixture(name)
    data = [question, [(k, hashlib.sha256(v).hexdigest()) for k, v in files.items()]]
    return hashlib.sha256(json.dumps(data).encode()).hexdigest()


def prior_tavily_requests(receipts, day):
    """Read the numeric usage log only. This batch keeps separate receipts."""
    count = 0
    if receipts.exists():
        with receipts.open() as stream:
            for line in stream:
                row = json.loads(line)
                if row.get("provider") == "tavily":
                    local = datetime.fromisoformat(row["time_utc"]).astimezone(MADRID)
                    if local.date().isoformat() == day:
                        count += row["searches"]
    return count


@contextmanager
def meter_search(ledger, attempt):
    """Wrap the provider's final dispatch in this isolated worker only."""
    from gaia_agent.tools import search_providers
    from gaia_agent.tools.failures import ToolFailure, ToolUnavailable

    class SearchHTTP:
        HTTPError = httpx.HTTPError

        @staticmethod
        @contextmanager
        def stream(method, url, **kwargs):
            if (method != "POST" or url != "https://api.tavily.com/search"
                    or kwargs.get("json", {}).get("search_depth") != "basic"
                    or kwargs.get("follow_redirects") is not False):
                raise StopComparison("Unapproved search service")
            try:
                request_id = ledger.reserve(attempt, "tavily")
            except AllowanceReached:
                raise ToolFailure("search_allowance", "No external search requests left.") from None
            with httpx.stream(method, url, **kwargs) as response:
                ledger.search_status(request_id, response.status_code)
                if response.status_code in (401, 403, 432, 433):
                    raise ToolUnavailable("tavily", "provider_unavailable")
                yield response

    with patch.object(search_providers, "httpx", SearchHTTP):
        yield


def review_metrics(run):
    """Distinguish planning calls, accepted revisions and actual reviewer citations."""
    accepted = len(run["plans"]) if "plans" in run else None
    assessments = []
    for attempted in run.get("attempts", []):
        judgment = attempted.get("assessment") or {}
        snapshot = attempted.get("snapshot") or {}
        assessments.append(dict(
            shown=snapshot.get("shown"), cited=judgment.get("supporting_evidence"),
            approved=judgment.get("sufficient"), objection=judgment.get("objection"),
            checks=sorted(snapshot["checks"]) if "checks" in snapshot else None,
        ))
    return dict(accepted_plans=accepted, replans=max(0, accepted - 1) if accepted is not None else None,
                assessments=assessments)


def role_report(usage):
    """Keep the original counts for replay and split out final calls when recorded."""
    report = dict(roles=dict(Counter(row["role"] for row in usage)))
    # Each worker imports its own checkout. Historical agents may lack both
    # the display helper and the distinction between ordinary and final turns.
    if usage and all(row.get("model_role") for row in usage):
        report["calls_by_model_role"] = dict(Counter(row["model_role"] for row in usage))
    return report


def run_agent(ledger, attempt, project):
    """Use only the project's loader and never pass keys through a worker command."""
    from bpe_openai.registry import o200k_base
    from tiktoken import Encoding
    from gaia_agent import config
    from gaia_agent.agents import create_agent
    from gaia_agent.benchmark.course import Task
    from gaia_agent.memory import EvidenceStore
    from gaia_agent.tracing import expenses

    if config.PROJECT_ROOT != Path.cwd().resolve():
        raise StopComparison("Wrong agent checkout")
    config.ENV_FILE = project / config.ENV_FILE.name
    config.search_key_source.set("project")
    expenses.LOG = OUT / "usage.jsonl"
    key = config.batch_key("project", official_only=True)
    if attempt.case.searches:
        config.tavily_key("project")
    encoding = Encoding(**o200k_base())
    meter = MeteredTransport(ledger, attempt, lambda text: len(encoding.encode_ordinary(text)))
    question, files = fixture(attempt.case.name)
    store = EvidenceStore()
    ids = [store.put(name, data).id for name, data in files.items()]
    inputs = {"file_id": ids[0]} if ids else {}
    if attempt.revision == "refactor" and ids:
        inputs = {"attachments": [dict(id=artifact_id, required=True,
                                    role="question" if name.endswith(".pdf") else
                                    "instructions" if name.endswith(".txt") else "input")
                                 for name, artifact_id in zip(files, ids, strict=True)]}
    options = dict(max_calls=attempt.case.model_limit, timeout=300, native_reasoning=True,
                   answer_mode="review", search_provider="tavily")
    if attempt.revision == "refactor":
        from gaia_agent.agents.settings import SearchConfig
        options.pop("search_provider")
        options["default_model"] = MODEL
        options["search"] = SearchConfig(provider="tavily", fallback=False, matched=True,
                                         allowance=attempt.case.searches)
    with httpx.Client(transport=meter, trust_env=False) as http, meter_search(ledger, attempt):
        client = config.create_client(key=key, http_client=http)
        with patch.object(config, "model_name", return_value=MODEL):
            agent = create_agent(attempt.agent, client=client, **options)
        try:
            prediction = agent(Task("comparison", question), store=store, **inputs)
        except Exception as exc:
            if meter.stopped:
                raise StopComparison(meter.stopped) from None
            if meter.blocked:
                return dict(status="limited", error=meter.blocked)
            from gaia_agent.tools.failures import ToolUnavailable
            if isinstance(exc, ToolUnavailable):
                raise StopComparison("Service unavailable") from None
            if not isinstance(exc, (ValueError, RuntimeError, TimeoutError)):
                raise StopComparison(type(exc).__name__) from None
            return dict(status="unsolved", error=type(exc).__name__, **role_report(agent.usage))
        if meter.stopped:
            raise StopComparison(meter.stopped)
        ledger.check_receipts()
        run = agent.last_run or {}
        events = getattr(run["memory"], "events", [])
        entries = run["memory"].entries
        operations = Counter(event.operation for event in events) if events else Counter(row.tool for row in entries)
        failures = Counter(event.operation for event in events if event.status != "success")
        if not events:
            failures.update(row.tool for row in entries if row.failed)
        return dict(answer=prediction.answer, verified=prediction.metadata.get("verified"),
                    status=prediction.metadata.get("status"), sources=prediction.sources,
                    plans=sum(r["role"] == "planner" for r in agent.usage), **review_metrics(run),
                    operations=dict(operations), failures=dict(failures), executions=len(run.get("executions", [])),
                    observations=dict(Counter(item.tool for item in entries if item.evidence)),
                    coverage=[attempt.get("evidence_ids", []) for attempt in run.get("attempts", [])],
                    **role_report(agent.usage),
                    retries=len(run.get("retries", [])), tool_retries=len(agent.tool_retries),
                    steps=run.get("steps"), attempts=len(run.get("attempts", [])),
                    evidence_count=sum(bool(item.evidence) for item in entries))


def worker(attempt, project):
    manifest = json.loads((OUT / "manifest.json").read_text())
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    if (manifest["revisions"][attempt.revision] != revision
            or manifest["fixtures"][attempt.case.name] != fixture_id(attempt.case.name)
            or manifest["model"] != MODEL):
        raise StopComparison("Comparison inputs have changed")
    sys.path.insert(0, str(Path.cwd().resolve()))
    ledger = Ledger(OUT / "ledger.sqlite")
    if not ledger.start(attempt):
        return
    start = time.monotonic()
    with open(os.devnull, "w") as quiet, redirect_stdout(quiet), redirect_stderr(quiet):
        try:
            result = run_agent(ledger, attempt, project)
        except Exception as exc:
            reason = str(exc) if isinstance(exc, StopComparison) else type(exc).__name__
            result = dict(status="pending", error=reason)
    result.update(seconds=round(time.monotonic() - start, 2), fixture=fixture_id(attempt.case.name))
    try:
        ledger.check_receipts()
    except StopComparison as error:
        result.update(status="pending", error=str(error))
    ledger.freeze(attempt, result)
    print(attempt.name, result["status"], ledger.totals(attempt.name), flush=True)
    if result["status"] == "pending":
        raise SystemExit(2)


def records(ledger):
    with ledger.transaction() as db:
        return {name: json.loads(result) if result else None
                for name, result in db.execute("SELECT name,result FROM runs")}


def score(ledger):
    """Compare only after freezing the complete matrix of predictions."""
    frozen = records(ledger)
    if len(frozen) != len(MATRIX) or any(not row or row.get("status") == "pending"
                                         for row in frozen.values()):
        raise StopComparison("Incomplete matrix, pending attempts remain unscored")
    # Independent reference calculation and official RFC Editor section.
    expected = dict(precision="13.75", credits="180.00", attachments="147.00",
                    document="63", web="10.2.3")
    result = {}
    for attempt in MATRIX:
        row = frozen[attempt.name]
        exact = row.get("answer") == expected[attempt.case.name]
        totals = ledger.totals(attempt.name)
        # Exact agreement with a reference does not establish that the agent
        # performed a requested search or inspected the publication.
        search_missing = attempt.case.name == "web" and not totals["tavily_requests"]
        result[attempt.name] = dict(row, **totals, exact=exact, missing_requested_search=search_missing,
                                    wrong_approval=bool(row.get("verified") and not exact),
                                    correct_unapproved=bool(exact and not row.get("verified")))
    return result


def launch(args):
    """Lock a batch to two revisions, one fixture set and a single ledger."""
    import fcntl

    OUT.mkdir(exist_ok=True, parents=True, mode=0o700)
    os.umask(0o077)
    with (OUT / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ledger = Ledger(OUT / "ledger.sqlite")
        if args.report:
            print(json.dumps(score(ledger), indent=2))
            return
        roots = {"baseline": args.baseline.resolve(), "refactor": ROOT}

        def revision(root):
            return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
        revisions = {k: revision(v) for k, v in roots.items()}
        if revisions["baseline"] != BASE or revisions["refactor"] == BASE:
            raise StopComparison("Expected the pinned baseline and a separate refactor")
        for root in roots.values():
            if subprocess.call(["git", "diff", "--quiet", "HEAD", "--", "gaia_agent"], cwd=root):
                raise StopComparison("Pin all runtime changes before measuring")
        manifest = dict(revisions=revisions, model=MODEL,
                        fixtures={a.case.name: fixture_id(a.case.name) for a in MATRIX})
        path = OUT / "manifest.json"
        if path.exists() and json.loads(path.read_text()) != manifest:
            raise StopComparison("Changed revisions or fixtures")
        if not path.exists():
            path.write_text(json.dumps(manifest, indent=2))
        for attempt in MATRIX:
            if (OUT / "PAUSE").exists():
                break
            prior = records(ledger)
            if args.used_today < 0:
                raise StopComparison("Prior use must be nonnegative")
            if any(not row or row["status"] == "pending" for row in prior.values()):
                raise StopComparison("Pending attempt, check usage before continuing")
            if attempt.name in prior:
                continue
            if ledger.totals()["spent"] >= TARGET and not args.allow_headroom:
                raise StopComparison("Reassess remaining work before using the $5 headroom")
            seconds_left = 5400 - sum(row["seconds"] for row in prior.values())
            if seconds_left < 1:
                raise StopComparison("Live time exhausted")
            if attempt.case.searches:
                receipts = args.project / "results" / "expenses.jsonl"
                ledger.prior_searches(today(), max(args.used_today, prior_tavily_requests(receipts, today())))
            code = subprocess.call([sys.executable, "-I", str(Path(__file__).resolve()), "--worker",
                                    attempt.name, "--project", str(args.project.resolve())],
                                   cwd=roots[attempt.revision], timeout=min(seconds_left, 300))
            if code:
                raise StopComparison("Worker interrupted. Check receipts before resuming.")
        print(ledger.totals())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--project", type=Path)
    parser.add_argument("--used-today", type=int)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--allow-headroom", action="store_true")
    parser.add_argument("--report", action="store_true")
    parser.add_argument("--worker", choices=[a.name for a in MATRIX], help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker and args.project:
        worker(next(a for a in MATRIX if a.name == args.worker), args.project)
    elif args.report or (args.live and args.baseline and args.project and args.used_today is not None):
        launch(args)
    elif args.live:
        parser.error("--live requires --baseline, --project and --used-today")
    else:
        for attempt in MATRIX:
            print(attempt.name, attempt.case.maximum_cents, "cents", attempt.case.searches, "searches")


if __name__ == "__main__":
    main()
