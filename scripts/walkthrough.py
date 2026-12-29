"""Assemble the private, file:// compatible case study and run explorer offline."""

import ast
import json
from pathlib import Path
import os
import re
import mistune

from gaia_agent.benchmark.datasets import ROOT, child, load_dataset, predictions, verify
from scripts.local_data import PRIVATE, SETS

PROJECT = ROOT.parent
DOCS = PROJECT / "docs"
DIAGRAMS = DOCS / "diagrams"
DEST = PROJECT / "releases/walkthrough"
RUNS = {v["run"]: k for k, v in SETS.items()} | {"dev-low-2a87085": "earlier"}
# Version labels are documentary provenance, independent of response values.
GROUPS = {
    "head-to-head": "Early matched trials",
    "baseline-59e980d": "General baseline",
    "gaia-course-20-a5ecd1b-luna-mini-01/luna": "Course comparison",
    "gaia-course-20-a5ecd1b-luna-mini-01/mini": "Course comparison",
    "gaia-l1-unseen-eac0cb8": "Development · initial",
    "dev-low-2a87085": "Development · second",
    "dev-low-13b71e8": "Development · third",
    "final-low-7a0803f/course": "Final · course",
    "final-low-7a0803f/reserved": "Final · holdout",
}
SOURCES = {
    "planner": ("director", "planner"),
    "director": ("director", "next_step"),
    "answer_assembler": ("director", "answer_assembler"),
    "formatter": ("formatting", "formatter"),
    "basic.assistant": ("basic/assistant", "assistant"),
    "basic.tools": ("basic/page_reader", "read_pages"),
    "retrieve_webpage": ("basic/page_reader", "download"),
    "find_fact": ("basic/page_reader", "find_fact"),
}
for step in ("interpret", "discover", "rank", "read", "coverage"):
    SOURCES[step] = ("research/graph", step)
for step in ("code_writer", "python_runner", "program_reviewer", "researcher",
             "tool_executor", "answer_evaluator"):
    SOURCES["code." + step] = ("code/controller", step)
    if step in ("code_writer", "python_runner", "program_reviewer"):
        SOURCES["delegate." + step] = SOURCES["code." + step]
for step in ("delegated_researcher", "code_delegate", "tool_executor", "answer_evaluator"):
    SOURCES["llm." + step] = ("llm/controller", step)

def excerpts():
    """Present exact, line-numbered bodies from the current checkout."""
    for role, (module, fn) in SOURCES.items():
        path = PROJECT / "gaia_agent/agents" / (module + ".py")
        code = path.read_text()
        node = next(n for n in ast.walk(ast.parse(code)) if isinstance(n, ast.FunctionDef) and n.name == fn)
        yield role, dict(file=str(path.relative_to(PROJECT)), line=node.lineno,
                         code="\n".join(code.splitlines()[node.lineno - 1:node.end_lineno]))


def graphs():
    """Use only the project's diagrams, never markup from a tool result."""
    data = json.loads((DIAGRAMS / "graphs.json").read_bytes())
    for name, g in data.items():
        g["svg"] = (DIAGRAMS / f"{name}.svg").read_text().replace('id="graph0"', 'class="drawing"')
        path = DIAGRAMS / f"{name}.mmd"
        g["mermaid"] = path.read_text() if path.exists() else ""
    return data


def history():
    """Select comparable experiments explicitly. Keep copied records out of the totals."""
    rows, live = [], {}
    for r in predictions():
        run = r["run"]
        group = GROUPS.get(run)
        if run.startswith("gaia-abc-20-858681a-comparison/"):
            group = "Three decision modes"
        if not group:
            continue
        full = json.loads(child(PRIVATE, r["record"]).read_bytes())
        tokens = sum(full.get(k) or 0 for k in ("input_tokens", "output_tokens", "vision_input_tokens", "vision_output_tokens"))
        errors = sum(full.get("tool_errors", {}).values())
        rows.append(dict(group=group, model=r["model"], agent=r["agent"], effort=r["mode"],
                         mode=r["answer_mode"] or "review", ok=r["exact_match"], approved=r["verified"],
                         tokens=tokens, calls=r["calls"], cost=r["cost"], errors=errors,
                         reviewed=bool(full.get("attempts_reviewed")), missing=full.get("missing_usage", 0)))
        if run in RUNS:
            events = json.loads(child(PRIVATE, r["trace"]).read_bytes()) if r["trace"] else []
            live[f'{RUNS[run]}-{r["index"]}-{r["agent"]}'] = dict(
                **r, events=events, tokens=tokens, errors=errors,
                audit=full.get("method_trace", {}), calls_by_role=full.get("calls_by_role", {}))
    return rows, live


def article(file):
    """Render trusted Markdown offline. Keep file links relative to the project root."""
    parser = mistune.create_markdown(escape=True, plugins=["table"])
    html = parser((DOCS / "case-study" / file).read_text())
    html = re.sub(r'<img src="\.\./diagrams/([-\w]+)\.svg"[^>]*>',
                  r'<button class="figure" data-diagram="\1"></button>', html)
    return html.replace('href="../', 'href="../../docs/')


def main():
    os.umask(0o077)
    verify(PRIVATE)
    rows, traces = history()
    questions = {}
    for name in SETS:
        items = load_dataset(split=name)
        questions[name] = [dict(id=q.task_id, text=q.question, ref=items.reference(q.task_id),
                                files=[f.name for f in q.attachments]) for q in items]
    data = dict(graphs=graphs(), source=dict(excerpts()), rows=rows, runs=traces, questions=questions,
                study=article("engineering.md"))
    template = Path(__file__).with_suffix(".html").read_text()
    # JSON inside an inert script tag. HTML from models is only displayed with textContent.
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    DEST.mkdir(parents=True, exist_ok=True)
    (DEST / "index.html").write_text(template.replace("/*DATA*/", payload), encoding="utf-8")
    print(len(traces), "interactive attempts,", len(rows), "comparison records")


if __name__ == "__main__":
    main()
