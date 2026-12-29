"""Choose the review path and repair an attribution error at most once."""

from copy import deepcopy

from openai import APITimeoutError
from pydantic import Field, create_model
from ...models import BudgetExhausted
from ...prompts.shared import SCRIPT_REVIEW
from ...tools.calculator import same_amounts
from ..contracts import Assessment
from ..formatting import planned_answer
from .attribution import check_given
from .checks import review_candidate
from .evidence import _method_gap, _source_sum
from .grounding import INVALID_BASIS
from .ranked import assess_ranked
from .snapshots import ranked_only
from .obligations import review_policy, reviewer_input, semantic_schema, unmatched_sources, verify_obligations
from .selection import (
    Classification, _selection_review, complete_selection, disputed_items, independent_inputs,
)


def _repair_feedback(checked: Assessment, snapshot: dict) -> str:
    """Provide one bounded repair with host diagnostics, never source text or previous verdicts."""
    if checked.gaps.startswith(INVALID_BASIS):
        return ("Give grounded reasons for the verdict using exact task quotes or visible cited observations. "
                "Only a material requirement can block approval. Compare disputed readings by their results.")
    # A positive review may have omitted the link between a named source
    # and a cited reading. A negative judgment still goes back to research.
    if checked.sufficient and "named_sources" in snapshot.get("checks", {}):
        if unmatched_sources(snapshot["requirements"], snapshot["evidence"], checked.model_dump()):
            return ("For each required name, cite its exact reading in source_matches and supporting_evidence. "
                    "Reject the candidate if a source cannot be identified in the available evidence.")
    if "Unattributed premise:" in checked.gaps:
        missing_quotes = []
        for index, check in enumerate(checked.fact_checks, 1):
            if check.basis == "given":
                # Surface possible matches, even if a separate required-source
                # check placed an inspection error before the attribution gap.
                _, guidance = check_given(check, snapshot["question"], snapshot, set())
                if guidance:
                    missing_quotes.append(f"Fact {index} lacks a question quote. {guidance}")
        if missing_quotes:
            return (" ".join(missing_quotes[:5]) +
                    " For each given, copy each references item as a separate contiguous substring of the"
                    " top-level question field. Put paraphrases in fact. Program assumptions, inferred"
                    " constraints and checklist wording cannot supply a question quotation.")
    if checked.gaps.startswith("Missing supporting citation:"):
        return "Each evidence fact must cite a visible observation in supporting_evidence."
    if checked.gaps.startswith(("Empty fact in the review.", "Incomplete classification audit.")):
        return checked.gaps.partition(".")[0] + "."
    if snapshot["evidence"] and "Review cited unavailable evidence." in checked.concerns:
        return "Unknown evidence ID."
    return ""


def assess(models, instructions, snapshot, page, plan):
    """Apply the same independent task guards after every specialized review."""
    if missing := snapshot.get("unavailable_inputs"):
        return Assessment(sufficient=False, grade="weak", confidence="low", support="", concerns=[],
                          gaps="Unavailable execution evidence: " + ", ".join(missing),
                          contradictions="", supporting_evidence=[], objection="attribution",
                          next_check="Resolve retired or stale inputs and reduce oversized computation reports.")
    policy = review_policy(snapshot, plan)
    instructions += ("\nCheck the task itself even if the checklist missed an obligation. If the answer"
                     " depends on arithmetic, independently verify each input and recompute it. Identify"
                     " the specific unsupported step for any rejection.")
    checks = snapshot.get("checks") or {}
    if "guarantee" in checks:
        instructions += ("\nEstablish the requested property for every applicable case. A leading score or"
                         " successful example alone is insufficient. A proof in the answer is necessary"
                         " only if the task explicitly asks to submit one.")
    if "proof" in checks:
        instructions += "\nValidate the requested written proof in the candidate itself."
    if "arithmetic" in checks:
        instructions += ("\nReconstruct all operands independently from sources or givens, including signs,"
                         " units, duplicates and exclusions. Verify the operation and recompute the result.")
    if "selection" in checks:
        instructions += "\nAudit the complete inventory, including exclusions and repeated occurrences."
    result = _assess(models, instructions, snapshot, page, policy)
    return verify_obligations(result, snapshot, policy)


def _assess(models, instructions, snapshot, page, plan):
    """Repair a malformed attribution once, without routing it to research.

    Do not send previous verdicts or the proposed corrections to the reviewer.
    Only the specific validation errors and the original evidence are needed.
    """
    checks = snapshot.get("checks") or {}
    if (plan.get("method") or {}).get("ranked_search"):
        # A specialist checklist cannot waive an unrelated obligation.
        if ranked_only(checks, plan):
            return assess_ranked(models, snapshot, page, plan)
        instructions += ("\nCheck bounded search inputs, legal alternatives and the common scoring direction."
                         " Require the same stable winner across increasing work limits."
                         " Include all material limits and any independent guarantee evidence.")
    if plan.get("derivation") == "script_output":
        instructions += SCRIPT_REVIEW
    if plan.get("calculator"):
        instructions += ("\nVerify each operand from the question or cited source. The calculator only "
                         "establishes the expression's value. Describe the operation in support.")
    if plan.get("selection_unit") and not any(
        row["id"] == plan.get("selection_source") and not row.get("partial") and not row.get("failed")
        and not row["provenance"].get("excerpt_of") and not row["provenance"].get("provisional")
        and row["provenance"].get("inventory") == dict(unit=plan["selection_unit"], items=plan.get("selection_inputs"))
        for row in snapshot["evidence"]
    ):
        return Assessment(sufficient=False, grade="weak", confidence="low", support="", concerns=[],
                          gaps="A complete inventory is missing.", contradictions="", supporting_evidence=[],
                          objection="coverage", next_check="Read all counted units from the requested source.")
    proof = snapshot
    if plan.get("selection_inputs"):
        snapshot = dict(snapshot, evidence=independent_inputs(snapshot["evidence"]),
                        selection_rule=plan.get("selection_rule") or snapshot["question"])
        for key in ("code", "facts", "references"):
            snapshot.pop(key, None)
        instructions += "\nApply the predicate independently. A generated decision table is not a source."
    schema = semantic_schema(Assessment.for_evidence([row["id"] for row in snapshot["evidence"]]), checks)
    terms = _source_sum(snapshot, plan)
    if terms is None:
        return Assessment(sufficient=False, grade="weak", confidence="low", support="", concerns=[],
                          gaps="A source sum contains invalid operand records.", contradictions="",
                          supporting_evidence=[], objection="input", next_check="Record each signed input amount.")
    if terms:
        schema = create_model("SumAssessment", __base__=schema, source_terms=(list[str], Field(
            description="Every signed amount to add from the original sources, as plain decimal strings. "
                        "Preserve duplicates. Use [] if the inputs cannot be established.")))
        instructions += ("\nThis calculation adds amounts. Extract them independently from the original "
                         "data. Include each qualifying occurrence, even zero. Do not invent subtotals.")
    presentation = {k: plan[k] for k in ("answer_type", "output_format", "sort_order", "count_label")
                    if plan.get(k)}
    if presentation:
        snapshot = dict(snapshot, presentation=presentation)
    items = plan.get("selection_inputs")
    if items:
        program = proof if proof.get("code") else next((
            row["provenance"]["computation"] for row in reversed(proof["evidence"])
            if row["provenance"].get("computation")
        ), {})
        if ("classifications" in program.get("facts", {})
                and not (plan.get("method") or {}).get("proof_required")
                and not {"guarantee", "ranking", "media", "arithmetic", "named_sources"} & checks.keys()):
            return _selection_review(models, proof, snapshot, plan, page, program)
        schema = create_model("Assessment", __base__=schema, classifications=(list[Classification], ...))
        snapshot = dict(snapshot, items=items)
        instructions += ("\nAudit every supplied item including exclusions against the original question. "
                         "Check completeness, then derive the answer from these decisions in the requested order.")
    # Keep the original receipts for local replay. Hide the proposed addends
    # from the independent reader so it cannot simply copy a partial list.
    request = reviewer_input(snapshot)
    if terms:
        request = deepcopy(request)
        request = dict(request, evidence=[
            dict(row, provenance={"scope": "calculation"}) if row.get("tool") == "calculate" else row
            for row in request["evidence"]])
        for proof_data in [request, *(row["provenance"].get("computation") or {}
                                      for row in request["evidence"])]:
            if "facts" in proof_data:
                proof_data["facts"] = {k: v for k, v in proof_data["facts"].items()
                                       if k not in {"source_terms", "amounts"}}
    for attempt in range(2):
        try:
            raw = models.structured("answer_evaluator", instructions, request, schema)
        except (BudgetExhausted, APITimeoutError):
            if attempt:
                break
            raise
        # A separate deterministic check still binds any required computation
        # to its inputs. The reviewer never sees the generated category table.
        checked = review_candidate(raw, snapshot, page, dict(plan, method=None) if items else plan)
        if terms and checked.sufficient and not same_amounts(terms, raw.source_terms):
            checked = checked.model_copy(update=dict(sufficient=False, objection="coverage",
                gaps="The calculation inputs differ from the independently extracted amounts.",
                next_check="Recheck the selected values, including repeats, or compute directly from the source in Python."))
        if items and plan.get("method") and checked.sufficient:
            refs = [*checked.supporting_evidence, *(row["id"] for row in proof["evidence"]
                    if row["provenance"].get("computation"))]
            gap = _method_gap(proof, refs, plan.get("evidence_need"), proof["question"], proof["candidate"], plan)
            if gap:
                checked = checked.model_copy(update={"sufficient": False, "gaps": gap, "objection": "method"})
        if items:
            rows = getattr(checked, "classifications", [])
            if not complete_selection(items, rows):
                checked = checked.model_copy(update={"sufficient": False, "objection": "coverage", "gaps":
                    "Incomplete classification audit. " + checked.gaps})
            elif plan.get("selection_source") and plan["selection_source"] not in checked.supporting_evidence:
                checked = checked.model_copy(update={"sufficient": False, "objection": "attribution", "gaps":
                    "Cite the source inventory used to classify every unit."})
            elif ((plan.get("answer_type") == "count" and snapshot["candidate"] != str(sum(r.included for r in rows)))
                  or disputed_items(plan, snapshot["candidate"], [r.model_dump() for r in rows])):
                checked = checked.model_copy(update={"sufficient": False, "objection": "conflict", "gaps":
                    "The selection conflicts with the independently classified items.",
                    "next_check": "Check the disputed decisions against the original rule."})
        feedback = _repair_feedback(checked, snapshot)
        # The run budget already protects selection when fallback is enabled.
        # Strict review can use its last request for this correction.
        if not feedback or attempt or not models.available():
            break
        instructions += ("\nRepair the audit using this same evidence. Cite only exact question excerpts "
                         "as givens. Attribute observed facts to their sources. Keep real gaps unresolved. "
                         "Validation feedback: " + feedback)
    if not checked.sufficient and (not checked.next_check.strip()
                                   or (raw.sufficient and checked.next_check == raw.next_check)):
        # A host validation can veto a positive model verdict. Name a local
        # check instead of asking the researcher for unspecified new evidence.
        if checked.derived_answer and planned_answer(checked.derived_answer, snapshot["question"], plan) != snapshot["candidate"]:
            checked.next_check = ("Check the result against the facts. Submit only the requested answer in text. "
                                  "Omit any unrequested labels, evidence and explanation.")
        elif checked.gaps or checked.contradictions:
            checked.next_check = "Check the source inputs against this finding: " + (checked.gaps or checked.contradictions)
        else:
            checked.next_check = "Audit each material claim against its cited observation before revising."
    return checked
