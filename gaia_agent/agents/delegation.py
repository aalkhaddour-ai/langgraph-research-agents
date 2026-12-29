"""Assignment boundaries shared by researchers, tools and delegated programs."""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from ..memory.records import OperationResult, audited_subgoal
from ..tools.capabilities import validate_evidence_request
from ..tools.contracts import Assignment, ScopedCandidate
from ..tools.failures import source_key
from .formatting import output_issue, planned_answer
from .planning import execution_plan, mandatory_computation, unresolved_sources

if TYPE_CHECKING:
    from ..memory.working_memory import WorkingMemory
    from .code.state import Output, Program, Request


def delegation_sources(step) -> list[dict]:
    """Pass lightweight references once and preserve the director's relevance notes."""
    unique = {}
    for item in getattr(step, "sources", None) or ():
        note = item.model_dump()
        key = source_key(item.source.strip())
        if key and item.relevance.strip():
            unique.setdefault(key, note)
    if getattr(step, "source", ""):
        unique.setdefault(source_key(step.source), dict(source=step.source, relevance="Supplied reference"))
    return list(unique.values())


def _same_target(left, right):
    return " ".join(left.split()) == " ".join(right.split())


def assignment_for(step, state: dict) -> Assignment:
    """Resolve an explicit assignment. Unclear targets remain intermediate."""
    question = state["question"]
    assigned = getattr(step, "assignment", None)
    if isinstance(assigned, Assignment):
        if assigned.scope == "question" and _same_target(assigned.target, question):
            return assigned
        if assigned.scope == "subgoal" and any(
                goal["id"] == assigned.subgoal_id and _same_target(assigned.target, goal["target"])
                for goal in state.get("plan", {}).get("subgoals", ())):
            return assigned
        return Assignment(scope="research", target=assigned.target)
    plan = execution_plan(state)
    # Previously recorded single-purpose operations predate scoped responses.
    if ((state.get("planning_metadata") or {}).get("recording")
        and (step.action == "compute" or step.action == "execute_python" and plan.get("method")
             or step.action == "calculate" and plan.get("calculator")
             or step.action == "analyze_video" and plan.get("frame_task")
             or step.action == "web_search" and not state.get("attempts")
             and plan.get("derivation", "direct") == "direct" and not plan.get("calculator")
             and not plan.get("frame_task") and not mandatory_computation(state))
    ):
        return Assignment(scope="question", target=question)
    return Assignment(scope="research", target=step.text.strip() or question)


def audited_answer(state, proof):
    """Match a host-recorded, whole-task program and its still-current inputs."""
    audit = proof.get("audit") or {}
    target = proof.get("assignment") or {}
    if (target.get("scope") != "question" or not _same_target(target.get("target", ""), state["question"])
            or not audit.get("approved") or audit.get("issues") or not proof.get("code")
            or not proof.get("answer") or proof.get("error")):
        return None
    bound = proof.get("bound_inputs") or {}
    bound_versions = {row["id"]: row.get("revision", 1) for row in bound.get("observations", ())
                      if not row.get("failed") and not row.get("guidance")}
    refs = proof.get("inputs", [])
    active = {item.id: item.revision for item in state["memory"].get_observations(refs, evidence_only=True)}
    if any(ref not in active or bound_versions.get(ref) != active[ref] for ref in refs):
        return None
    return planned_answer(proof["answer"], state["question"], execution_plan(state))


def _calculation_needs_decision(plan, memory) -> bool:
    """Keep interpretation and any open dependencies with the director.

    An expression can establish a subtotal. Its assignment alone cannot establish
    coverage of other steps. An explicit proposal or audited program may still
    resolve several steps together without first recording separate observations.
    """
    # A number can select a label without being the label. Even a literal
    # consisting of digits needs an explicit choice. Only offer a normalized
    # scalar when the output type allows it.
    if (plan.get("output_contract") or {}).get("kind") not in {None, "integer", "decimal", "count"}:
        return True
    dependencies = {ref for goal in plan.get("subgoals") or () for ref in goal.get("depends_on", ())}
    if not dependencies:
        return False
    supported = set()
    for finding in memory.get_observations(evidence_only=True):
        if finding.subgoal_id not in dependencies:
            continue
        if finding.kind == "contradiction":
            return True
        if finding.coverage.get("complete") is False or finding.provenance.get("provisional"):
            continue
        computed = finding.provenance.get("scope") == "computation" or "computation" in finding.provenance
        if computed and not audited_subgoal(finding.provenance, finding.subgoal_id):
            continue
        supported.add(finding.subgoal_id)
    return not dependencies.issubset(supported)


def eligible_candidate(state: dict, candidate: ScopedCandidate | None, assignment: Assignment | None) -> str | None:
    """Assess scope and formatting for the director. This never authorizes submission."""
    if (not candidate or not assignment or candidate.assignment != assignment or assignment.scope != "question"
            or not _same_target(assignment.target, state["question"]) or state.get("pending_context")
            or state.get("pending_program") or unresolved_sources(state)):
        return None
    references = set(candidate.references)
    rows = state["memory"].get_observations(references, evidence_only=True)
    if not references or {row.id for row in rows} != references:
        return None
    if any(row.provenance.get("provisional") for row in rows):
        return None
    plan = execution_plan(state)
    if plan.get("evidence_need") in {"properties", "content"}:
        from .review import needs_observation

        if needs_observation(state):
            return None
    value = candidate.answer
    if any(row.provenance.get("scope") == "calculation" for row in rows):
        from .review.evidence import _calculated_answer

        if _calculation_needs_decision(plan, state["memory"]):
            return None
        value = _calculated_answer(value, state["question"], plan)
    value = planned_answer(value, state["question"], plan)
    if mandatory_computation(state) and not any(
            audited_answer(state, row.provenance.get("computation", {})) == value for row in rows):
        return None
    return None if output_issue(value, state["question"], plan) else value


def operation_report(state: dict, operation: OperationResult) -> dict:
    """Summarize what ran and where to find the support, separately from any proposed value."""
    claim = operation.candidate
    assignment = claim.assignment if claim else state.get("assignment")
    report = dict(tool=operation.tool, status=operation.status, event_id=operation.event_id,
                  observation_ids=operation.observation_ids)
    if assignment:
        report["scope"] = assignment.scope
        if assignment.subgoal_id:
            report["subgoal_id"] = assignment.subgoal_id
    if operation.failure:
        report["failure"] = operation.failure
    if operation.artifact_ids:
        report["artifact_ids"] = operation.artifact_ids
    if operation.requested_task and operation.requested_task != state["question"]:
        report["requested_task"] = operation.requested_task
    if operation.coverage:
        report["coverage"] = operation.coverage
    if operation.uncertainty:
        report["uncertainty"] = operation.uncertainty
    if claim and not operation.failed:
        scoped = eligible_candidate(state, claim, state.get("assignment"))
        report.update(result=scoped or claim.answer, scope_matches_task=bool(scoped),
                      references=claim.references)
    return report


@dataclass(frozen=True)
class DelegatedResult:
    """An audited computation, parent-authorized input request or explicit blocker."""

    status: Literal["audited", "need", "blocked"]
    assignment: Assignment
    program: "Program | None" = None
    output: "Output | None" = None
    request: "Request | None" = None
    reason: str = ""
    proof: dict | None = None


def record_audited_result(memory: "WorkingMemory", result: DelegatedResult, *, step: int) -> OperationResult:
    """Return one linked computation report, including for non-final assignments."""
    if result.status != "audited" or not result.output or not result.proof:
        raise ValueError("Only a successfully audited computation can create a result.")
    assignment = result.assignment
    operation = memory.recorder.record(
        "execute_python", result.output.answer, step=step, subgoal_id=assignment.subgoal_id,
        requested_task=assignment.target,
        provenance=dict(scope="computation", computation=result.proof, assignment=assignment.model_dump()),
    )
    claim = ScopedCandidate(assignment=assignment, answer=result.output.answer,
                            references=list(operation.observation_ids))
    return memory.recorder.assign_candidate(operation, claim)


def delegated_result(state: dict, controller, assignment: Assignment) -> DelegatedResult:
    """Translate a delegate's explicit outcome independently of any graph node name."""
    program, output = state.get("program"), state.get("output")
    status = state.get("delegated_status")
    reason = state.get("reason") or state.get("notice") or "No audited computation is available."
    if status == "need" and output and output.request and program:
        try:
            validate_evidence_request(output.request)
        except ValueError as error:
            reason = str(error)
        else:
            return DelegatedResult("need", assignment, program, output, output.request)
    if status == "audited" and program and output and output.answer.strip() and controller.programs:
        record = controller.programs[-1]
        audit = record.get("review") or {}
        if (audit.get("approved") and not audit.get("issues")
                and record.get("code") == program.code and not output.problem and output.request is None):
            proof = dict(answer=output.answer, inputs=output.evidence, facts=output.facts,
                         assignment=assignment.model_dump(),
                         code=program.code, version=len(controller.programs), audit=dict(audit),
                         bound_inputs=state.get("bound_inputs", {}), **controller.audit_note(execution_plan(state)))
            if controller.recording.files:
                proof["available_files"] = controller.recording.available_files()
                if "opened_files" in controller.recording.steps[-1]:
                    proof["opened_files"] = controller.recording.steps[-1]["opened_files"]
            return DelegatedResult("audited", assignment, program, output, proof=proof)
    return DelegatedResult("blocked", assignment, program=program, reason=reason)
