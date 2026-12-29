"""Verify citations, formatting and the requested method before accepting a verdict."""

from ..contracts import Assessment
from ..formatting import output_issue, planned_answer, with_format_quotes
from .attribution import DocumentCitation, check_given
from .evidence import (
    _calculation, _inspection_gap, _measurement_gap, _method_gap, _observed, _valid_calculation,
)
from .grounding import check_basis
from .scores import _comparison_rows, stable_comparison


def _check_facts(review, question, snapshot, by_id):
    """Validate the attribution of material facts without deciding their meaning.

    The reviewer may record a gap or conflict in a row but omit it in the
    summary. Preserve that finding even if the overall verdict says sufficient.
    """
    available = set(review.supporting_evidence)
    supported = {ref for ref in available if _observed(by_id[ref]["provenance"], None)
                 or _valid_calculation(by_id[ref])}
    if snapshot.get("code") and snapshot.get("facts"):
        available.add("facts")  # CodeAgent supplies this run directly, without an e-ID.
        supported.add("facts")
    gaps, conflicts = [], []
    for index, check in enumerate(review.fact_checks):
        refs = check.references
        if not check.fact.strip():
            gaps.append("Empty fact in the review.")
        elif check.basis == "given":
            correction, guidance = check_given(check, question, snapshot, supported)
            if guidance:
                gaps.append(f"Unattributed premise: fact {index + 1} lacks a question quote. {guidance}")
            elif correction:
                review.fact_checks[index] = correction
        elif check.basis == "common_knowledge":
            if refs:
                gaps.append(f"Common knowledge must have no citations: {check.fact}")
        elif check.basis == "evidence":
            if not set(refs) <= available or supported.isdisjoint(refs):
                gaps.append(f"Missing supporting citation: {check.fact}")
        elif check.basis == "missing":
            gaps.append(check.fact)
        else:
            conflicts.append(check.fact)
    if gaps and not review.gaps.strip():
        review.gaps = " · ".join(gaps)
        review.objection = "attribution"
    if conflicts and not review.contradictions.strip():
        review.contradictions = " · ".join(conflicts)
        review.objection = "conflict"


def show_facts(review: Assessment, show) -> None:
    """Expose the same brief factual audit in either agent's notebook trace."""
    for check in review.fact_checks:
        source = " · ".join([check.basis, *check.references])
        if isinstance(check, DocumentCitation):
            source += " · exact document quotation reattributed from given"
        show("Fact", f"{check.fact} ({source})")
    if review.derived_answer:
        show("Answer from facts", review.derived_answer)


def review_candidate(review: Assessment, snapshot: dict, page, plan: dict) -> Assessment:
    """Apply the same contract to both agents without priming the neutral evaluator."""
    review = check_basis(review.model_copy(deep=True), snapshot, plan)
    checked = checked_review(review, snapshot, page, snapshot["question"], snapshot["candidate"],
                          answer_type=plan.get("answer_type"), count_label=plan.get("count_label"),
                          output_format=plan.get("output_format"), sort_order=plan.get("sort_order"),
                          method_required=bool(set(plan.get("method") or {}) - {"proof_required", "proof_request"}),
                          frame_task=plan.get("frame_task"),
                          evidence_need=plan.get("evidence_need"))
    if checked.grade == "weak" and checked.sufficient:
        return checked.model_copy(update={"sufficient": False, "gaps": "Weak support requires another check."})
    if checked.sufficient and plan.get("calculator") and not _calculation(snapshot, plan):
        return checked.model_copy(update={"sufficient": False, "objection": "method",
            "gaps": "No calculator result matches the candidate.",
            "next_check": "Calculate the answer from the established operands."})
    method = plan.get("method") or {}
    if checked.sufficient and method.get("proof_required") and checked.grade != "proven":
        return checked.model_copy(update={"sufficient": False, "objection": "method",
            "gaps": "The requested proof is missing.",
            "next_check": "Provide a verifiable certificate or exhaustive derivation."})
    if method.get("ranked_search") and checked.sufficient:
        facts = [snapshot.get("facts", {})] if snapshot.get("code") else [
            row["provenance"]["computation"].get("facts", {}) for row in snapshot["evidence"]
            if row["id"] in checked.supporting_evidence and row["provenance"].get("computation")
            and planned_answer(row["text"], snapshot["question"], plan) == snapshot["candidate"]]
        if not any(stable_comparison(f, snapshot["candidate"]) for f in facts):
            if not any(_comparison_rows(f) for f in facts):
                return checked.model_copy(update={"sufficient": False, "grade": "weak", "objection": "comparison",
                    "gaps": "Missing or ambiguous ranked search report.",
                    "next_check": "Provide comparisons and a score_basis description together in facts['checks']."})
            return checked.model_copy(update={"sufficient": False, "grade": "weak", "objection": "comparison",
                "gaps": "The comparisons do not establish a stable positive winner with a clear lead.",
                "next_check": "Check the two best scores at three or more increasing work limits on the same scale."})
        if not method.get("proof_required"):
            checked.grade = "strong"
        checked.concerns.append("A bounded comparison alone does not establish an exhaustive proof.")
    return checked


def checked_review(review: Assessment, snapshot: dict, page, question: str, answer: str,
                   *, sort_order=None, evidence_need=None, frame_task=None, answer_type=None,
                   method_required=False, output_format=None, count_label=None) -> Assessment:
    """Never promote a verdict. Validate cited IDs, coverage and exact ordering."""
    evidence = snapshot.get("evidence", [])
    by_id = {row["id"]: row for row in evidence}
    cited = review.supporting_evidence
    # 'facts' is a local reference for fact_checks, not a stored observation.
    # Accept it only for a real, current execution, never for a delegated claim.
    if "facts" in cited and snapshot.get("code") and snapshot.get("facts"):
        cited = [ref for ref in cited if ref != "facts"]
        review = review.model_copy(update={"supporting_evidence": cited})
    if set(cited).intersection(snapshot.get("non_evidence", ())):
        return Assessment(
            sufficient=False, confidence="low", supporting_evidence=[], support="",
            concerns=[], gaps="A receipt or diagnostic cannot support this claim.", contradictions="", objection="input",
        )
    if not set(cited).issubset(by_id):
        return Assessment(
            sufficient=False, confidence="low", supporting_evidence=[], support="",
            concerns=["Review cited unavailable evidence."], gaps="", contradictions="", objection="attribution",
        )
    # Keep the received response intact when recording local citation repairs.
    review = review.model_copy(deep=True)
    _check_facts(review, question, snapshot, by_id)
    if cited and all(by_id[ref]["provenance"].get("provisional") for ref in cited) and not review.gaps.strip():
        review.gaps = "All cited observations still need a closer check."
        review.objection = "input"
    # Only the store can attest to an exact URL and revision. The independent
    # reviewer judges named sources that have no explicit URL in the question.
    issue = ""
    if page and page.required and page.url:
        if not any(by_id[ref]["provenance"].get("requested_page") for ref in cited):
            issue = "The requested page and version have no direct supporting citation."
    plan = dict(answer_type=answer_type, count_label=count_label, sort_order=sort_order, output_format=output_format)
    plan = with_format_quotes(plan, snapshot)
    if snapshot.get("output_contract"):
        plan["output_contract"] = snapshot["output_contract"]
    # Current controllers validate presentation before review. Legacy standalone
    # callers of this function still need the old output guard.
    structured = review.grounds is not None
    formatting = "" if structured else output_issue(answer, question, plan)
    # The strict response schema requires both fields. Legacy reviews without
    # either field can still be replayed. Never transfer approval to a correction.
    if review.sufficient and (review.fact_checks or "derived_answer" in review.model_fields_set):
        derived = planned_answer(review.derived_answer, question, plan)
        compared = planned_answer(answer, question, plan) if structured else answer
        if not derived or derived != compared:
            formatting = formatting or "The checked facts did not yield this exact candidate."
    inspection = _inspection_gap(snapshot, cited, evidence_need)
    measurement = _measurement_gap(evidence, cited, frame_task, answer, page, question, plan)
    method = (_method_gap(snapshot, cited, evidence_need, question, answer, plan)
              if method_required else "")
    # Give host vetoes stable reasons independent of the model's wording.
    for gap, reason in ((issue, "attribution"), (inspection, "input"), (measurement, "coverage"),
                        (method, "method"), (formatting, "conflict")):
        if gap:
            review.objection = reason
            break
    review.gaps = " ".join(filter(None, [issue, inspection, measurement, method, formatting, review.gaps.strip()]))
    if review.gaps.strip() or review.contradictions.strip():
        status = review.semantic_status
        if status != "ambiguous" and review.contradictions.strip():
            status = "contradicted"
        return review.model_copy(update={"sufficient": False, "semantic_status": status})
    return review


def repeated_objection(attempt, history):
    """Rewrites and fresh IDs for the same generated table are not new observations."""
    def key(item):
        review = item.get("assessment") or {}
        reason = review.get("objection")
        if not reason or reason == "none":
            reason = review.get("gaps"), review.get("contradictions")
        return (item["candidate"], item.get("source_ids", item["evidence_ids"]),
                item.get("checks"), reason)

    return any(key(previous) == key(attempt) for previous in history
               if previous.get("assessment") and not previous["assessment"]["sufficient"])
