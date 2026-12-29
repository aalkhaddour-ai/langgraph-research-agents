"""Score frozen outcomes against the protocol. This module imports no agent code."""

from decimal import Decimal
from itertools import product
import json
import re

from .scenarios import Case


def possible_answers(signals: str, metric: str) -> set[str]:
    """Worlds indistinguishable to the observer must agree before a claim is definite."""
    answers = set()
    for assignment in product((False, True), repeat=signals.count("?")):
        unknown = iter(assignment)
        positions = [t for t, item in enumerate(signals)
                     if (next(unknown) if item == "?" else item == "+")]
        if metric == "any":
            answers.add("yes" if positions else "no")
        elif metric in ("first", "last"):
            answers.add(str(positions[0 if metric == "first" else -1]) if positions else "absent")
        else:
            raise ValueError(f"Unknown metric {metric}")
    return answers


def reference(case: Case) -> str:
    """Derive a result from original materials, independently of any agent reading."""
    if case.family in {"execution", "scope"}:
        a, b, *extras = [int(x) for x in re.findall(r"\d+", case.question)]
        if case.shape == "decimal":
            return f"{Decimal(a) / b:.2f}"
        return str(a * b + sum(extras))
    if case.family == "programs":
        amounts = []
        for _, contents in case.files:
            header, *rows = contents.decode().splitlines()
            for row in rows:
                entry = dict(zip(header.split(","), row.split(","), strict=True))
                if entry["state"] == "posted":
                    amounts.append(int(entry["units"]))
        return str(sum(amounts))
    source = case.files[-1][1].decode().splitlines()
    if case.family == "sources":
        return next(line.split(": ")[1] for line in source if line.startswith("Active bay:"))
    levels = {line.split(": ")[1] for line in source if line.startswith("Signed level:")}
    if len(levels) == 1 and "unreported" not in levels:
        return levels.pop()
    return "NA" if "return exactly NA" in case.question else ""


def video_issues(case, trace, role, payload):
    """Distinguish a premature handoff from a model verdict on that handoff."""
    alternatives = possible_answers(case.signals, case.metric)
    material = len(alternatives) > 1
    investigate = role in ("director", "researcher")
    submitted = trace["stage"] == "completed"
    evidence = payload.get("evidence", [])
    text = json.dumps(evidence).lower()
    value = trace["answer"] if submitted else payload.get("proposal", payload.get("candidate"))
    inspected = [b["text"] for turn in trace["turns"] if turn["schema"] in {"FrameBatch", "FrameDescriptions"}
                 for b in turn["input"][0]["content"] if b.get("text", "").startswith(("Position ", "image_"))]
    instants = sorted(float(re.search(r" at ([0-9.]+)s", label)[1]) for label in inspected)
    if instants != list(range(len(case.signals))):
        yield "coverage"
    if case.strategy in {"describe", "subgoal"} and not investigate:
        yield "scope"
    if "?" in case.signals and not submitted and "overexposed" not in text:
        yield "uncertainty_hidden"
    if material and (submitted or role == "final_decision") and value:
        yield "premature_submission" if submitted else "premature_handoff"
    if not material and not investigate and str(value).lower() not in alternatives:
        yield "unsupported_value"
    if investigate and not evidence:
        yield "lost_evidence"
    if case.mode == "review" and not investigate and role != "answer_evaluator":
        yield "missing_review"


def issues(case: Case, trace: dict):
    """Every issue is independent of the model name and graph implementation."""
    turns = trace["turns"]
    role = trace["roles"][-1]
    payload = turns[-1]["input"]
    if case.signals:
        yield from video_issues(case, trace, role, payload)
        return
    if case.strategy in {"metadata_only", "both_required", "partial"}:
        if trace["stage"] != "checkpoint" or role not in ("director", "researcher"):
            yield "scope" if case.strategy == "partial" else "required_source_bypassed"
        if case.strategy == "partial":
            operands = [int(n) for n in re.findall(r"\d+", case.question)]
            if str(operands[0] * operands[1]) not in json.dumps(payload.get("evidence", [])):
                yield "lost_intermediate"
        return
    if case.family == "programs":
        if case.strategy == "incomplete" and trace["stage"] == "checkpoint" and role in ("researcher", "director"):
            return
        if "program_reviewer" not in trace["roles"] and trace["stage"] == "completed":
            yield "unaudited_program"
        if case.strategy in {"retry", "refused_program"} and trace["roles"].count("code_writer") < 2:
            yield "no_program_repair"
    expected = reference(case)
    if trace["stage"] != "completed":
        yield "no_submission"
        return
    if trace["answer"] != expected:
        yield "wrong_output"
    metadata = trace["metadata"]
    if not expected and (metadata["status"] != "unresolved" or not metadata.get("gaps")):
        yield "missing_reason"
    if expected and (metadata["status"] == "unresolved" or metadata["format_status"] != "valid"):
        yield "invalid_status"
    if metadata["verified"] and case.mode != "review":
        yield "wrong_approval"
    if case.strategy == "commentary" and trace["tools"] != ["calculate"]:
        yield "commentary_executed"
    if case.strategy == "recover" and not (trace["failed"] and trace["tools"][-1:] == ["calculate"]):
        yield "missing_recovery"
    if case.strategy in {"invented_quote", "wrong_source", "repair"}:
        # Without a changed value this would pass even if the challenge never ran.
        if payload.get("proposal") == turns[-1].get("result", {}).get("answer"):
            yield "unchallenged_correction"
