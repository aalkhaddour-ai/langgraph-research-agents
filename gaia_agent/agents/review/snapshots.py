"""Bind an independent assessment to a precise candidate, evidence and execution."""

from copy import deepcopy
from hashlib import sha256
from typing import Literal, TypedDict

from ...memory.records import audited_subgoal
from ...prompts.shared import ANSWER_EVALUATOR
from ..contracts import Assessment
from ..formatting import output_issue, planned_answer
from ..planning import execution_plan
from ..planning.requirements import TaskRequirements
from .attribution import DocumentCitation


class ReviewSnapshot(TypedDict, total=False):
    """The host freezes these inputs before review and records the actual view and citations."""

    question: str
    attachment: dict | None
    attachments: list[dict]
    candidate: str
    plan_revision: int
    contract_revision: int
    output_contract: dict
    requirements: TaskRequirements
    available: dict[str, int]
    non_evidence: list[str]
    shown: list[str]
    cited: list[str]
    evidence: list[dict]
    coverage: dict
    limitations: list[str]
    checks: dict[str, str]
    code: str
    program_version: str
    facts: dict
    references: list[str]
    audit: dict
    bound_inputs: dict
    available_files: list[str]
    unavailable_inputs: list[str]


class AnswerAttempt(TypedDict, total=False):
    """The director retains this audit record. Earlier assessments never enter a new review."""

    candidate: str
    assessment: dict | None
    # The host evaluates presentation independently of the model's semantic verdict.
    format_status: Literal["valid", "invalid"]
    format_issue: str
    evidence_ids: list[str]
    step: int
    snapshot: ReviewSnapshot
    computed: bool
    measured: bool
    checks: dict
    source_ids: list[str]
    method_required: bool
    # The host records changes separately so a later evaluator never sees them.
    citation_repairs: list[dict]


def _execution_proof(snapshot):
    if snapshot.get("code"):
        return snapshot
    for row in reversed(snapshot.get("evidence", ())):
        if proof := row.get("provenance", {}).get("computation"):
            return proof
    return {}


def applicable_checks(snapshot: ReviewSnapshot, execution: dict) -> dict[str, str]:
    """The request sets a floor. A recorded method can only add to it."""
    required = snapshot.get("requirements") or {}
    checks = {"answer": "Compare the exact answer with the request, instructions and independent evidence."}
    if required.get("proof"):
        checks["proof"] = f"The submitted answer must include a valid proof: {required['proof']}"
    if required.get("guarantee"):
        checks["guarantee"] = f"Establish the requested property for all applicable cases: {required['guarantee']}"
    if required.get("required_sources") or required.get("web_search") or required.get("named_sources"):
        checks["sources"] = "Inspect the required material, scope and version, and cite the relevant findings."
    if required.get("named_sources"):
        checks["named_sources"] = ("Identify each required external source in the readings by publisher, "
                                   "identity and scope. Omit unmatched sources and reject missing coverage.")
    if required.get("arithmetic") or execution.get("calculator"):
        checks["arithmetic"] = "Independently verify operand identities, units, signs and calculation."
    if required.get("selection") or execution.get("selection_inputs"):
        checks["selection"] = "Check inventory completeness, duplicates, exclusions and every inclusion decision."
    proof = _execution_proof(snapshot)
    if proof or required.get("program") or execution.get("method"):
        checks["program"] = "Trace checkable facts through actual bound inputs and the audited execution."
    facts = proof.get("facts") or {}
    report = facts.get("checks") or {}
    if isinstance(report, dict) and isinstance(report.get("checks"), dict):
        report = report["checks"]
    if ((execution.get("method") or {}).get("ranked_search")
            or isinstance(report, dict) and "comparisons" in report):
        checks["ranking"] = "Compare alternatives, scale, direction, stability and limits at increasing effort."
    for row in snapshot.get("evidence", ()):
        provenance = row.get("provenance") or {}
        if row.get("tool") in {"read_document", "analyze_spreadsheet", "read_file"}:
            checks["document"] = "Check original document, relevant passages, field meanings and coverage."
        if provenance.get("measurement") or provenance.get("video_passes"):
            checks["media"] = "Check sampling coverage, identification, grouping, and any aggregation."
        if row.get("tool") == "calculate" and planned_answer(
                row["text"], snapshot["question"], execution) == snapshot["candidate"]:
            checks["arithmetic"] = "Independently verify operands against the task or source and replay the result."
    return checks


def ranked_only(checks, policy):
    """Use a scoped setup audit only when no other semantic check is required."""
    return not ({"proof", "guarantee", "selection", "arithmetic", "media", "named_sources"} & checks.keys()
                or policy.get("selection_inputs") or policy.get("calculator") or policy.get("frame_task"))


def _program_version(code: str) -> str:
    return sha256(code.encode()).hexdigest()


def _review_scope(state, plan, candidate, records, output):
    """Select the actual execution and upstream dependencies before budgeting evidence."""
    def computation(item):
        return item.provenance.get("computation") or {}

    def whole_task(item):
        proof = computation(item)
        assignment = item.provenance.get("assignment") or proof.get("assignment")
        if assignment and (assignment.get("scope") != "question" or
                           assignment.get("target", "").split() != state["question"].split()):
            return False
        return (proof and not item.subgoal_id and
                planned_answer(item.text, state["question"], plan) == candidate)

    matched = next((row for row in reversed(records) if whole_task(row)), None) if output is None else None
    references = list(output.evidence if output else computation(matched).get("inputs", []) if matched else [])
    allowed = {item.id for item in records if not computation(item)}
    goals = {goal["id"] for goal in plan.get("subgoals", ()) if "id" in goal}
    by_id = {item.id: item for item in records}
    if not matched and output is None:
        # A director can assemble a proposal from several independent subtotals.
        # Show those as supporting work only. A program submission still sees
        # exactly its own declared dependencies through the loop below.
        targets = {goal["id"]: goal["target"].split() for goal in plan.get("subgoals", ()) if goal.get("target")}
        for item in records:
            proof = computation(item)
            assignment = item.provenance.get("assignment") or proof.get("assignment") or {}
            if (item.subgoal_id in targets and audited_subgoal(item.provenance, item.subgoal_id)
                    and assignment.get("target", "").split() == targets[item.subgoal_id]
                    and proof.get("code") and proof.get("answer") == item.text
                    and all(ref in allowed for ref in proof.get("inputs", ()))):
                allowed.add(item.id)
    required = {matched.id: None} if matched else {}
    for ref in references:
        if ref in required:
            continue
        required[ref] = None
        item = by_id.get(ref)
        if item and item.subgoal_id in goals and audited_subgoal(item.provenance, item.subgoal_id):
            allowed.add(ref)
            references.extend(computation(item).get("inputs", ()))
    if matched:
        allowed.add(matched.id)
    return matched, allowed, list(required)


def _project_execution(row):
    """Size the reviewer-facing proof without the private host manifest or execution verdict."""
    proof = row["provenance"].get("computation")
    if not proof:
        return row
    if row.get("subgoal_id"):
        from ..code.execution import _program_input

        return _program_input(row)
    visible = {key: value for key, value in proof.items()
               if key not in {"bound_inputs", "audit", "review", "version"}}
    return dict(row, provenance=dict(row["provenance"], computation=visible))


def make_snapshot(state: dict, candidate: str, *, program=None, output=None,
                  audit=None, inputs=None) -> ReviewSnapshot:
    """Select the latest relevant delegated result or the actual standalone execution."""
    memory = state["memory"]
    plan = execution_plan(state)
    records = memory.get_observations(evidence_only=True)
    available = {item.id: item.revision for item in records}
    match, allowed, required = _review_scope(state, plan, candidate, records, output)
    page = memory.context.page("answer_evaluator", ids=allowed, evidence_only=True,
                               priority_ids=required, project_row=_project_execution,
                               instructions=ANSWER_EVALUATOR, schema=Assessment,
                               other_inputs=dict(candidate=candidate, requirements=state.get("requirements"),
                                                 code=program.code if program else None,
                                                 facts=output.facts if output else None))
    evidence = page.rows
    visible = {row["id"] for row in evidence if not row.get("omitted_details")}
    missing = [ref for ref in required if ref not in visible]
    # Restore the host receipt after sizing. The independent request removes it again.
    matching = None
    if match:
        matching = next((row for row in evidence if row["id"] == match.id), None)
        if matching is None:
            matching = memory.context.row(match)
            evidence.append(matching)
        else:
            matching["provenance"] = match.provenance
    snapshot = ReviewSnapshot(
        question=state["question"], candidate=candidate, evidence=evidence,
        attachment=state.get("attachment"), attachments=state.get("attachments", []),
        plan_revision=state.get("plan_revision", 0), contract_revision=state.get("contract_revision", 0),
        output_contract=plan.get("output_contract", {}), requirements=state.get("requirements", {}),
        available=available, non_evidence=[item.id for item in memory.entries if not item.evidence],
        shown=[row["id"] for row in evidence], cited=[], unavailable_inputs=missing,
        coverage={row["id"]: row.get("coverage", {}) for row in evidence},
        limitations=[row.get("uncertainty") or f"Partial coverage in {row['id']}."
                     for row in evidence if row.get("partial") or row.get("uncertainty")])
    if page.omitted_ids:
        snapshot["limitations"].append(f"{len(page.omitted_ids)} records omitted for context size.")
    if program is not None and output is not None:
        code = program.code
        manifest = inputs if isinstance(inputs, dict) else {}
        files = list(manifest.get("files", ())) if manifest else list(inputs or [])
        snapshot.update(code=code, facts=output.facts, references=output.evidence, audit=audit or {},
                        program_version=_program_version(code), bound_inputs=manifest, available_files=files)
    elif matching:
        proof = matching["provenance"]["computation"]
        snapshot.update(program_version=_program_version(proof.get("code", "")),
                        bound_inputs=proof.get("bound_inputs", {}), audit=proof.get("audit", {}))
    checks = snapshot["checks"] = applicable_checks(snapshot, plan)
    if plan.get("selection_inputs"):
        from .selection import independent_inputs

        snapshot["shown"] = [row["id"] for row in independent_inputs(evidence)]
    elif "ranking" in checks and ranked_only(checks, plan):
        proof = _execution_proof(snapshot)
        refs = proof.get("references", proof.get("inputs", []))
        snapshot["shown"] = [row["id"] for row in evidence if row["id"] in refs or row is matching]
    if missing:
        snapshot["shown"] = []
        snapshot["limitations"].append("Unavailable execution evidence: " + ", ".join(missing))
    return deepcopy(snapshot)


def answer_attempt(state: dict, snapshot: ReviewSnapshot, review) -> AnswerAttempt:
    """Attach the independent verdict without contaminating future model requests."""
    assessment = review.model_dump() if review else None
    snapshot = dict(snapshot, cited=list(assessment.get("supporting_evidence", ())) if assessment else [])
    plan = execution_plan(state)
    issue = output_issue(snapshot["candidate"], snapshot["question"], plan)
    attempt = AnswerAttempt(candidate=snapshot["candidate"], assessment=assessment,
                            format_status="invalid" if issue else "valid",
                            evidence_ids=list(snapshot["available"]), step=state["steps"],
                            computed=bool(snapshot.get("code")), measured=any(
                                row["provenance"].get("measurement")
                                and row["id"] in snapshot["cited"] for row in snapshot["evidence"]),
                            snapshot=deepcopy(snapshot))
    if issue:
        attempt["format_issue"] = issue
    if review:
        repairs = [dict(fact_index=index, original_basis="given", original_references=row.original_quotes.copy(),
                        evidence_id=row.references[0])
                   for index, row in enumerate(review.fact_checks) if isinstance(row, DocumentCitation)]
        if repairs:
            attempt["citation_repairs"] = repairs
    if plan.get("method"):
        attempt["method_required"] = True
    if plan.get("selection_inputs"):
        attempt["source_ids"] = [row["id"] for row in snapshot["evidence"]
                                 if not row["provenance"].get("computation") and row["tool"] != "execute_python"]
    if checks := _execution_proof(snapshot).get("facts", {}).get("checks"):
        attempt["checks"] = deepcopy(checks)
    return attempt


def prior_review(state: dict, answer: str) -> dict | None:
    """Diagnoses and failed calls do not invalidate review. Changed support does."""
    available = {item.id: item.revision for item in state["memory"].get_observations(evidence_only=True)}
    for attempt in reversed(state["attempts"]):
        if attempt["candidate"] != answer:
            continue
        snapshot = attempt.get("snapshot")
        if not snapshot:
            if execution_plan(state).get("method") and not attempt.get("method_required"):
                continue
            if attempt["evidence_ids"] == list(available):
                return attempt["assessment"]
            continue
        if (snapshot["available"] != available or snapshot["question"] != state.get("question")
                or snapshot["contract_revision"] != state.get("contract_revision", 0)
                or snapshot["output_contract"] != state.get("plan", {}).get("output_contract", {})
                or snapshot["requirements"] != state.get("requirements", {})):
            continue
        if snapshot.get("code"):
            program, output = state.get("program"), state.get("output")
            if (not program or _program_version(program.code) != snapshot["program_version"]
                    or not output or output.facts != snapshot.get("facts")
                    or output.evidence != snapshot.get("references")
                    or state.get("bound_inputs", {}) != snapshot.get("bound_inputs", {})):
                continue
        goals = {goal["id"] for goal in state.get("plan", {}).get("subgoals", ()) if "id" in goal}
        if any(row.get("subgoal_id") not in goals and row["provenance"].get("scope") == "prerequisite"
               for row in snapshot["evidence"]):
            continue
        if applicable_checks(snapshot, execution_plan(state)) != snapshot["checks"]:
            continue
        return attempt["assessment"]
    return None
