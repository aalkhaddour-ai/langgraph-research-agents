"""Build a self-contained question explorer for a scored course comparison.

Run: python scripts/question_report.py results/NAME
Only local, frozen predictions, traces and score files are read. Optional
notes-NN.json files are report annotations and never enter the agents.
The output contains benchmark answers and must stay in the private run folder.
"""

import argparse
from collections import Counter
import csv
from decimal import Decimal
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import re
import secrets
import sys
from tempfile import NamedTemporaryFile

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.trial_trace import sanitize


PATHS = ("review", "direct", "final")
AGENTS = ("llm", "code")
EFFORT = ("off", "low")


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def obj(path):
    return json.loads(path.read_bytes())


def rows(path):
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def clean_cell(s):
    """Undo the spreadsheet-safe prefix the scorer adds to formula-like strings."""
    return s[1:] if re.match(r"^'\s*[=+@＝＋－＠-]", s) else s


def checked_json(path, expected):
    check(not path.is_symlink() and path.resolve() == path, "Unexpected link in sealed files")
    content = path.read_bytes()
    check(sha256(content).hexdigest() == expected, f"Seal mismatch for {path.name}")
    return json.loads(content)


def number(value):
    """Recognize plain decimals with optional currency or thousands separators."""
    match = re.fullmatch(r"[$€£]?\s*([+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)", value.strip())
    return Decimal(match[1].replace(",", "")) if match else None


def near(answer, reference):
    """Flag narrow presentation differences without ever changing an exact score."""
    if not answer or not reference or answer.strip().lower() == reference.strip().lower():
        return ""
    if number(answer) is not None and number(answer) == number(reference):
        return "Same number"

    def normalized(text):
        return re.sub(r"\s*,\s*", ",", " ".join(text.lower().split()))

    if normalized(answer) == normalized(reference):
        return "Spacing"
    return ""


def brief(s, limit=320):
    """Collapse whitespace and mark any truncation in tool observations."""
    s = " ".join(s.split()) if isinstance(s, str) else ""
    return s if len(s) <= limit else s[:limit].rstrip() + "…"


def timeline(events):
    """Keep observable actions and short findings. Omit prompts, code and model rationale."""
    result = []
    for e in events:
        name, inp, out = e["name"], e["input"], e["output"]
        is_model = e["kind"] == "llm"
        status = e.get("status")
        detail = ""
        if is_model:
            if inp.get("text", {}).get("format", {}).get("name") == "Selection":
                name = "final_decision"
            usage = e.get("usage") or {}
            if usage.get("input_tokens") is not None:
                detail = f"{usage['input_tokens']:,} in · {usage.get('output_tokens') or 0:,} out"
        elif name == "research.search_batch":
            detail = " • ".join(brief(q.get("text"), 130) for q in inp.get("queries", []) if isinstance(q, dict))
        elif name == "research.rank_fusion":
            detail = f"{len(out.get('candidates') or [])} ranked sources"
        elif name == "research.read_sources":
            detail = f"{len(out.get('findings') or [])} findings"
        else:
            detail = brief(out.get("text") or inp.get("objective"))
        if out.get("failed") or out.get("error"):
            err = out.get("error")
            status = (err.get("code") if isinstance(err, dict) else None) or "failed"
        result.append([int(is_model), name, status, e.get("duration_ms"), detail])
    return result


def pack(row, raw, events, audit, reference, key):
    """Pull only the presentation fields from an individual run and its reviewer log."""
    exact = {"True": True, "False": False, "": None}[row["exact_match"]]
    answer = raw["answer"]
    check(answer == clean_cell(row["answer"]) and raw["error"] == row["error"], f"Stale answers for {key}")
    outage = row["error"] == "ToolUnavailable" or row.get("tool_error_code") == "search_quota"
    check((exact is None) == outage, "Unexpected score exclusion")
    if exact is not None:
        check(exact == (not raw["error"] and answer.strip().lower() == reference.strip().lower()),
              f"Reference mismatch for {key}")
    if audit:
        delivered = audit.get("delivered", audit.get("final_answer", ""))
        check(audit["task_id"] == row["task_id"] and clean_cell(delivered) == answer, "Stale assessment")
    trace = raw["method_trace"]
    reviews = []
    for attempt in trace["attempts"]:
        verdict = attempt.get("assessment") or {}
        reviews.append(dict(answer=attempt["candidate"], accepted=verdict.get("sufficient"),
                            confidence=verdict.get("confidence"), support=brief(verdict.get("support"), 480),
                            gap=brief(verdict.get("gaps"), 480)))
    return dict(id=key, model=row["model"], agent=row["agent"], effort=row["reasoning"],
                path=row["architecture"], search=row["search_provider"], answer=answer, hit=exact,
                error=row["error"], failed=row["failed_tool"], code=row["tool_error"],
                site=raw.get("failure_site", ""), commit=row.get("source_commit", "")[:8],
                modelErrors=[[e.get("role"), e.get("status")] for e in raw.get("model_errors", [])],
                same=near(answer, reference) if exact is False and not raw["error"] else "",
                calls=raw["calls"], limit=raw["max_calls"], seconds=raw["seconds"],
                tokens=int(row["tokens"]), cached=int(row["cached_tokens"]),
                inputs=int(row["input_tokens"]), outputs=int(row["output_tokens"]),
                cost=float(row["combined_list_usd"]), partial=bool(int(row["partial"])),
                brave=int(row["brave_success"]), tools=raw["tools"], toolErrors=raw["tool_errors"],
                approved=raw["verified"], issue=brief((raw.get("output_validation") or {}).get("issue")),
                reviews=reviews, effect=audit.get("outcome"), draft=clean_cell(audit.get("first_formatted", "")),
                stopped=brief(trace.get("stopped")), requests=Counter(
                    e["outcome"] for e in raw["search_events"]), events=timeline(events))


def collect(root):
    """Join the scored grid by stable IDs and refuse mixed or incomplete source files."""
    root = root.resolve()
    meta = obj(root / "manifest.json")
    models = list(meta["models"])
    check(models and all(re.fullmatch(r"[\w-]+", m) for m in models), "Invalid model directory")
    labels = [json.loads(v) for v in (root / "review/references.jsonl").read_text().splitlines()]
    tasks = obj(root / "review" / models[0] / "inputs/questions.json")
    refs = {r["task_id"]: r for r in labels}
    check(tasks and len(refs) == len(tasks) == len({q["task_id"] for q in tasks}), "Invalid manifest")
    questions = []
    for i, t in enumerate(tasks):
        ref = refs[t["task_id"]]
        check(t["question"] == ref["question"], "Changed task wording")
        questions.append(dict(i=i, text=t["question"], reference=ref["answer"],
                              file=Path(t.get("file_name") or "").suffix, runs=[]))
    audits = {}
    for path in ("review", "final"):
        for r in rows(root / f"{path}_cases.csv"):
            k = f"{path}/{r['model']}/gpt-{r['agent']}-{r['mode']}/{int(r['index']):02}"
            check(k not in audits, "Duplicate assessment")
            audits[k] = r
    seals = {}
    for a, m in product(PATHS, models):
        for lock in ("predictions.sha256", "traces.sha256"):
            for line in (root / a / m / lock).read_text().splitlines():
                digest, relative = line.split(maxsplit=1)
                seals[root / a / m / relative] = digest
    # The full local trace browsers number runs by model, agent, then effort.
    trace_slots = {}
    for a in PATHS:
        if (root / a / "index.html").is_file():
            spec = obj(root / a / "experiment.json")
            check(spec["models"] == meta["models"], "Trace model mismatch")
            trace_slots[a] = list(product(spec["models"], AGENTS, EFFORT))
    seen = set()
    for r in rows(root / "attempts.csv"):
        i = int(r["index"])
        a, m, agent, effort = (r[f] for f in ("architecture", "model", "agent", "reasoning"))
        check(a in PATHS and m in models and agent in AGENTS and effort in EFFORT
              and 0 <= i < len(questions), "Invalid slot")
        mode = "on" if effort == "low" else "off"
        slot = f"gpt-{agent}-{mode}/{i:02}"
        key = f"{a}/{m}/{slot}"
        check(key not in seen and r["task_id"] == tasks[i]["task_id"], "Duplicate or mismatched trial")
        seen.add(key)
        paths = [root / a / m / k / f"{slot}.json" for k in ("attempts", "traces")]
        raw, events = (checked_json(p, seals[p]) for p in paths)
        check((raw["task_id"], raw["agent"], raw["mode"], raw["answer_mode"], raw["model"],
               raw["search_provider"], raw["cache_cleared"]) ==
              (r["task_id"], agent, mode, a, meta["models"][m], r["search_provider"], True), "Stale trial")
        check(tasks[i]["question"] == clean_cell(r["question"]), "Mismatched question")
        if r["exact_match"]:
            check(questions[i]["reference"] == clean_cell(r["reference"]), "Mismatched reference")
        audit = audits.pop(key) if a != "direct" else {}
        run = pack(r, raw, events, audit, questions[i]["reference"], key)
        if a in trace_slots:
            run["traceSlot"] = trace_slots[a].index((m, agent, effort))
        questions[i]["runs"].append(run)
    expected = len(questions) * len(models) * len(PATHS) * len(AGENTS) * len(EFFORT)
    check(not audits and len(seen) == expected, "Incomplete grid")
    notes = {}
    for annotation in sorted(root.glob("notes-[0-9][0-9].json")):
        for record in obj(annotation):
            i = record["index"]
            check(i not in notes and 0 <= i < len(questions), "Invalid question annotation")
            check(all(k in seen and k.endswith(f"/{i:02}") for k in record["examples"]), "Broken example")
            notes[i] = record
    for q in questions:
        note = notes.get(q["i"], {})
        q.update(title=note.get("title", brief(q["text"], 52)), note=note.get("note", ""),
                 examples=note.get("examples", []))
        q["runs"].sort(key=lambda r: (PATHS.index(r["path"]), AGENTS.index(r["agent"]),
                                      EFFORT.index(r["effort"]), models.index(r["model"])))
    return sanitize(dict(name=meta["name"], models=meta["models"], questions=questions))


def build(root):
    data = json.dumps(collect(root), separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    page = template.replace("__NONCE__", secrets.token_urlsafe(24)).replace("__DATA__", data.replace("<", r"\u003c"))
    with NamedTemporaryFile("w", dir=root, encoding="utf-8", delete=False) as out:
        out.write(page)
    dest = root / "questions.html"
    Path(out.name).replace(dest)
    return dest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("comparison", type=Path)
    print(build(parser.parse_args().comparison))
