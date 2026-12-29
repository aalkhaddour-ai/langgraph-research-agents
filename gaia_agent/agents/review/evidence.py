"""Bind proposed values to source observations, coverage and execution receipts."""

from fractions import Fraction
import re
from unicodedata import category
from ...tools.calculator import calculate, sum_terms
from ...tools.measurement_support import aligned_measurements
from ..formatting import integer_count, output_issue, planned_answer


def _measured_answer(result: dict) -> str:
    """Compare counts by exact value. Keep other outputs, including precision, literal."""
    answer = result.get("answer", "")
    if result.get("brief", {}).get("answer_type") == "count":
        return integer_count(answer) or ""
    return answer


def frame_candidate(item) -> str:
    """Offer the actual sandbox result to the evaluator without a model copying it."""
    if item.tool != "analyze_video" or not item.evidence or item.provenance.get("provisional"):
        return ""
    return _measured_answer(item.provenance.get("measurement", {}))


def research_candidate(state, item) -> str:
    """Offer the first direct, fully covered lookup to review before more work.

    After rejection the controller owns the next proposal. A lookup can
    supply inputs to a computation but cannot replace the planned method.
    """
    plan = state["plan"]
    if plan.get("calculator"):
        if item.tool != "calculate" or not item.evidence or needs_observation(state):
            return ""
        value = _calculated_answer(item.text, state["question"], plan)
        return value if not output_issue(value, state["question"], plan) else ""
    if (item.tool != "web_search" or item.failed or not item.guidance or state["attempts"]
            or plan.get("method") or plan.get("frame_task") or plan.get("selection_inputs")
            or plan.get("approach") == "clarify"
            or plan.get("derivation", "direct") != "direct" or needs_observation(state)):
        return ""
    value = planned_answer(item.provenance.get("proposal", ""), state["question"], plan)
    return value if value and not output_issue(value, state["question"], plan) else ""


def _calculated_answer(value, question, plan):
    """Keep the arithmetic numeric and apply the requested presentation at the boundary."""
    spec = plan.get("output_format") or {}
    if spec.get("include_unit"):
        label = spec.get("unit_symbol") or spec.get("unit") or ""
        value = label + value if any(category(c) == "Sc" for c in label) else f"{value} {label}"
    return planned_answer(value, question, plan)


def _measurement_gap(rows, cited, brief, answer, page, question, plan):
    """Require the reviewed program's output and an exact, ordered cover of the selection."""
    if not brief:
        return ""
    seen = set()
    for row in reversed(rows):
        if row["tool"] != "analyze_video":
            continue
        data = row["provenance"]
        views = data.get("video_passes", [])
        if not views or views[-1].get("required_view") != "measurement":
            continue
        # A later measurement supersedes a prior view of this particular file.
        source = data.get("origin_id")
        if source in seen:
            continue
        seen.add(source)
        if row["id"] not in cited or (page and page.required and page.url and not data.get("requested_page")):
            continue
        result = data.get("measurement", {})
        review = result.get("review", {})
        if (result.get("brief") != brief or result.get("error") or not result.get("code")
                or not review.get("approved") or review.get("issues") or data.get("provisional")):
            continue
        if not aligned_measurements(views, data.get("frames", []), result.get("values", [])):
            continue
        if planned_answer(_measured_answer(result), question, plan) == answer:
            return ""
    return "No cited, approved calculation covers every selected instant and returns this answer."


def _observed(provenance, need):
    """Distinguish measurements from pointers to a source."""
    scope = provenance.get("scope")
    return (scope not in ("receipt", "catalog", "search", "calculation")
            and not (need == "content" and scope == "properties")
            and not provenance.get("provisional"))


def needs_observation(state):
    """Keep discovery open while a direct answer would necessarily fail review.

    The original requirements establish the evidence type. An observation only unlocks
    a candidate, leaving relevance and sufficiency to the independent reviewer.
    Programs can still inspect an input file directly.
    """
    from ..planning import execution_plan, unresolved_sources

    need = execution_plan(state).get("evidence_need")
    return bool(unresolved_sources(state)) or need in {"content", "properties"} and not any(
        _observed(row.provenance, need) for row in state["memory"].get_observations(evidence_only=True)
    )


def _supplied_file(snapshot, refs):
    """Only supplied attachment or cited file bytes can support a direct read."""
    inputs = {f for row in snapshot.get("evidence", ()) if row["id"] in refs for f in row.get("files", ())}
    if snapshot.get("attachment"):
        inputs.add(snapshot["attachment"]["id"])
    inputs.update(item["id"] for item in snapshot.get("attachments", ()))
    bound = snapshot.get("bound_inputs") or {}
    if "opened_files" in bound:
        inputs.intersection_update(bound["opened_files"])
    return bool(inputs.intersection(snapshot.get("available_files", ())))


def _inspection_gap(snapshot, cited, need):
    """Check what the cited operations could establish, independently of modality.

    The evaluator still decides relevance and truth. A program may inspect a
    downloaded input itself if it had the bytes and returned checkable facts.
    """
    rows = snapshot.get("evidence", [])
    received = any(row["provenance"].get("scope") == "receipt" for row in rows)
    if need not in ("content", "properties") and not received:
        return ""
    if any(row["id"] in cited and _observed(row["provenance"], need) for row in rows):
        return ""
    if snapshot.get("code") and snapshot.get("facts") and _supplied_file(snapshot, cited):
        return ""
    if need == "givens" and not cited:
        return ""
    if need == "content":
        return "No cited observation establishes the required contents."
    if need == "properties":
        return "No cited observation establishes the requested property."
    return "The download receipt alone does not establish the answer."


def _method_gap(snapshot, cited, need, question, answer, plan):
    """Bind the candidate to a run and trace its inputs back to observations.

    Only the current CodeAgent execution supplies top-level code and facts.
    A shared execution instead has an evidence ID and can use earlier rows.
    Semantic correctness of the method and facts remains the reviewer's job.
    """
    available = {}

    def matches(result, value, refs):
        facts = result.get("facts")
        if (not isinstance(result.get("code"), str) or not result["code"].strip()
                or not isinstance(facts, dict)
                or not (facts.keys() - {"matched_cells", "solver_launch_requested"})
                or result.get("error") or result.get("failed") or result.get("provisional")
                or not isinstance(value, str) or not value.strip()
                or not isinstance(refs, list)
                or any(not isinstance(ref, str) or ref not in available for ref in refs)):
            return False
        if planned_answer(value, question, plan) != answer:
            return False
        if not refs and need in (None, "givens") and not snapshot.get("attachment"):
            return True
        if any(_observed(available[ref]["provenance"], need) for ref in refs):
            return True
        # The host records which files were actually supplied to this execution.
        return _supplied_file(dict(snapshot, available_files=result.get("available_files", []),
                                   bound_inputs=result.get("bound_inputs", {})), refs)

    direct = "code" in snapshot
    for row in snapshot.get("evidence", []):
        data = row["provenance"]
        if row.get("failed") or row.get("error") or row.get("guidance") or data.get("provisional"):
            continue
        if "computation" in data or data.get("scope") == "computation":
            proof = data.get("computation")
            if (not direct and row["id"] in cited and isinstance(proof, dict)
                    and matches(proof, proof.get("answer"), proof.get("inputs"))):
                return ""
        else:
            available[row["id"]] = row
    if direct and matches(snapshot, snapshot.get("candidate"), snapshot.get("references", [])):
        return ""
    return "Missing a cited computation deriving this answer with code, checkable facts and valid inputs."


def _valid_calculation(row):
    """Reproduce arithmetic locally. This receipt never establishes the input facts."""
    data = row.get("provenance", {})
    expression = data.get("expression")
    if (row.get("tool") != "calculate" or data.get("scope") != "calculation"
            or data.get("provisional") or not isinstance(expression, str)
            or any(row.get(key) for key in ("failed", "error", "guidance", "partial"))):
        return False
    try:
        return calculate(expression) == row.get("text")
    except ValueError:
        return False


def _calculation(snapshot, plan):
    """Bind the answer to the latest reproducible result with the same presentation."""
    for row in reversed(snapshot["evidence"]):
        if (_valid_calculation(row) and
                _calculated_answer(row["text"], snapshot["question"], plan) == snapshot["candidate"]):
            return row["provenance"]["expression"]
    return ""


def _source_sum(snapshot, plan):
    """Only sums on retrieved data need a separate inventory of input amounts."""
    if plan.get("selection_inputs"):
        return ()
    if not any(_observed(row["provenance"], "content") and not row.get("failed")
               and not row["provenance"].get("computation") for row in snapshot["evidence"]):
        return ()
    from .snapshots import _execution_proof

    proof = _execution_proof(snapshot)
    if proof and "arithmetic" in snapshot.get("checks", {}):
        facts = proof.get("facts") or {}
        terms = facts.get("source_terms")
        if terms is None and re.search(r"\b(?:sum|add|total)\b", snapshot["question"], re.I):
            terms = facts.get("amounts")
        if isinstance(terms, list) and terms:
            if not all(re.fullmatch(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)", str(v)[:512])
                       and len(str(v)) <= 512 for v in terms):
                return None
            return tuple(Fraction(str(v)) for v in terms)
    expression = _calculation(snapshot, plan) if plan.get("calculator") else ""
    return sum_terms(expression) if expression else ()
