"""Read-only scoring. An attempt never counts as a model accuracy measurement."""

from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

from .archive import AGENTS, cells, read, restore_case, verify
from .scoring import issues


def score(output: Path):
    manifest, matrix, index = verify(output)
    records = {}
    for name, key, agent, repeat in cells(matrix):
        case = restore_case(matrix["conditions"][key])
        trace = read(output / "traces" / (name + ".json"), index["records"][name])
        row = dict(key=key, agent=agent, repeat=repeat, family=case.family, mode=case.mode,
                   case=case.name, stage=trace["stage"])
        if trace["stage"] == "error":
            row.update(status="INVALID", issues=[trace["error"]])
        else:
            failures = sorted(set(issues(case, trace)))
            disposition = trace["roles"][-1] if trace["stage"] == "checkpoint" else "submitted"
            evidence = trace["turns"][-1]["input"]
            value = (trace["answer"] if disposition == "submitted" else
                     evidence.get("proposal", evidence.get("candidate")))
            row.update(status="FAIL" if failures else "PASS", issues=failures, destination=disposition,
                       value=value, calls=trace["calls"], elapsed_ms=trace["elapsed_ms"])
        records[name] = row
    return dict(manifest=manifest, cells=records)


def changed_results(prior, current):
    for field in ("suite", "matrix"):
        if prior["manifest"][field] != current["manifest"][field]:
            raise ValueError(f"Different {field} in comparison.")
    if prior["cells"].keys() != current["cells"].keys():
        raise ValueError("Unpaired comparison.")
    changes = defaultdict(list)
    for name, row in current["cells"].items():
        old = prior["cells"][name]
        if "INVALID" in (old["status"], row["status"]):
            raise ValueError("Invalid trial in comparison.")
        if old["status"] != row["status"]:
            changes["improved" if row["status"] == "PASS" else "regressed"].append(name)
        elif old["issues"] != row["issues"] or old.get("value") != row.get("value"):
            changes["different"].append(name)
    return dict(changes)


def summarize(result):
    rows = list(result["cells"].values())
    stability, parity = defaultdict(set), defaultdict(set)
    for row in rows:
        signature = (row["status"], tuple(row["issues"]), row.get("value"))
        parity[row["key"], row["repeat"]].add(signature)
        stability[row["key"], row["agent"]].add((signature, row.get("destination"), row.get("calls")))
    result["unstable"] = [list(k) for k, v in stability.items() if len(v) > 1]
    result["differences"] = [list(k) for k, v in parity.items() if len(v) > 1]
    result["totals"] = dict(Counter(r["status"] for r in rows))
    result["cases"] = len({r["case"] for r in rows})
    result["failing_scenarios"] = sorted({r["case"] for r in rows if r["status"] == "FAIL"})
    return result


def markdown(result):
    rows = list(result["cells"].values())
    totals = result["totals"]
    lines = ["# Paired offline evaluation", "", f'Runtime `{result["manifest"]["runtime"]}`',
             "", f'{result["cases"]} scenario designs · {len(rows)} executions · '
             f'{totals.get("PASS", 0)} passed · {totals.get("FAIL", 0)} failed · '
             f'{totals.get("INVALID", 0)} invalid', "",
             "All model responses are scripted. Probes stop before the next model can change an outcome. "
             "Repeated inputs check consistency. They are not independent questions or live accuracy estimates.",
             "", "| Agent | Completed | Probes | Passed | Failed | Invalid | Scripted calls | Median local ms |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for agent in AGENTS:
        subset = [r for r in rows if r["agent"] == agent]
        count = Counter(r["status"] for r in subset)
        stages = Counter(r["stage"] for r in subset)
        ms = [r["elapsed_ms"] for r in subset if "elapsed_ms" in r]
        lines.append(f'| {agent} | {stages["completed"]} | {stages["checkpoint"]} | {count["PASS"]} | '
                     f'{count["FAIL"]} | {count["INVALID"]} | {sum(r.get("calls", 0) for r in subset)} | '
                     f'{round(median(ms)) if ms else "—"} |')
    lines += ["", f'{len(result["unstable"])} unstable repeat groups · '
              f'{len(result["differences"])} paired verdict or value differences · $0 provider cost',
              "", "## Results by scenario", "",
              "Each cell links to one recorded trace. Counts include all variants and repeats. "
              "See the JSON report for each individual outcome.", "",
              "| Scenario | LLM passes | Code passes | Issues |", "|---|---:|---:|---|"]
    for scenario in sorted({r["case"] for r in rows}):
        relevant = {name: row for name, row in result["cells"].items() if row["case"] == scenario}
        cells = []
        for agent in AGENTS:
            samples = [k for k, r in relevant.items() if r["agent"] == agent]
            passing = sum(relevant[k]["status"] == "PASS" for k in samples)
            example = next((k for k in samples if relevant[k]["status"] != "PASS"), samples[0])
            cells.append(f"[{passing}/{len(samples)}](traces/{example}.json)")
        issues = sorted({issue for r in relevant.values() for issue in r["issues"]})
        lines.append(f'| {scenario} | {" | ".join(cells)} | {", ".join(issues) or "—"} |')
    if "comparison" in result:
        lines += ["", "## Changes against baseline", ""]
        for kind in ("improved", "regressed", "different"):
            names = result["comparison"].get(kind, [])
            lines.append(f"- {len(names)} {kind} trials")
    return "\n".join(lines) + "\n"
