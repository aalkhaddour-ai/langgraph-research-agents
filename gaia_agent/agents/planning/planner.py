"""One planning turn and pure validation of revision history."""

from copy import deepcopy

from ..format_constraints import grounded_constraints, grounded_hints
from .contracts import ContextRequired, Plan, PlannerResponse, PlanReady, planner_schema
from .prompts import planner_instructions
from .requirements import instruction_sources, task_requirements
from .revisions import correction_decision, stable_ids


def propose_plan(models, capabilities, context: dict, *, instructions=None) -> PlanReady | ContextRequired:
    """Return one planning outcome without inspecting sources or calling any tools."""
    result = models.structured("planner", instructions or planner_instructions(capabilities), context, planner_schema())
    if isinstance(result, PlannerResponse):
        return result.outcome
    if isinstance(result, Plan):
        return PlanReady(plan=result)
    if isinstance(result, (PlanReady, ContextRequired)):
        return result
    return PlannerResponse.model_validate(result).outcome


def request_context(request: ContextRequired, state: dict) -> dict:
    """A pending inspection is retained through recovery. No change means no repeat."""
    signature = dict(missing=" ".join(request.missing.casefold().split()),
                     sources=sorted(set(request.sources)))
    evidence = [(item.id, getattr(item, "revision", 1)) for item in state["memory"].entries if item.evidence]
    history = state.get("context_history", [])
    if any(row["request"] == signature and row["evidence"] == evidence for row in history):
        raise ValueError(f"Planning needs new information before repeating this request: {request.missing}")
    return dict(pending_context=request.model_dump(),
                context_history=[*history, dict(request=signature, evidence=evidence)])


def record_plan(outcome: PlanReady | Plan, state: dict, plans: list, show=lambda *_: None) -> dict:
    """Validate, record a revision and update only planning fields. No execution side effects."""
    if isinstance(outcome, Plan):
        outcome = PlanReady(plan=outcome)
    if not isinstance(outcome, PlanReady):
        raise ValueError("Only a complete plan can become active.")
    proposal = outcome.plan
    active = Plan.model_validate(proposal.model_dump()).model_dump(exclude_none=True)
    old = state.get("plan") or {}
    previous = old.get("output_contract")
    proposed = active["output_contract"]
    if proposed.get("ordering"):
        rules = grounded_constraints(instruction_sources(state), proposed)
        if any(rule["kind"] == "ordering" and rule["value"] == "preserve" for rule in rules):
            proposed.pop("ordering")  # The requested key is absent from the returned items.
    if proposed.get("format_constraints"):
        proposed["format_constraints"] = grounded_hints(instruction_sources(state), proposed)
    if not proposed.get("format_constraints"):
        proposed.pop("format_constraints", None)  # Keep existing plans and traces compact.
    if not proposal._recording:
        stable_ids(active, plans or [old])
    revision = state.get("plan_revision", 0) + 1
    contract_revision = state.get("contract_revision", 1)
    history = state.get("contract_history", [])
    if previous is not None and previous != proposed:
        decision = correction_decision(previous, proposed, outcome.correction, instruction_sources(state))
        history = [*history, dict(decision, plan_revision=revision)]
        if decision["accepted"]:
            contract_revision += 1
        else:
            active["output_contract"] = deepcopy(previous)
    for field in ("constraints", "givens"):
        before = old.get("understanding", {}).get(field, [])
        active["understanding"][field] = list(dict.fromkeys([*before, *active["understanding"][field]]))
    metadata = {"version": 1}
    if facts := list(dict.fromkeys(fact for fact in outcome.external_facts if fact)):
        metadata["external_facts"] = facts
    if recording := proposal._recording:
        metadata.update(recording=recording.model_dump(exclude_unset=True))
    if "source_mentions" in outcome.model_fields_set:
        mentions = outcome.source_mentions
    else:
        mentions = outcome.required_external_sources
    requirements = task_requirements(state, active, contract_revision, recording, named_sources=mentions)
    show("Goal", active["understanding"]["goal"])
    for item in active["understanding"]["givens"]:
        show("Given", item)
    for goal in active["subgoals"]:
        after = " after " + ", ".join(goal["depends_on"]) if goal["depends_on"] else ""
        show(f"Subgoal {goal['id']}{after}", goal["target"] + " · " + goal["success_criteria"])
    show("Plan", f"revision {revision} · {active['understanding']['goal']}")
    show("Answer format", active["output_contract"])
    plans.append(deepcopy(active))
    change = dict(revision=revision, reason=outcome.reason, contract_revision=contract_revision)
    return dict(plan=active, planning_metadata=metadata, plan_revision=revision,
                plan_changes=[*state.get("plan_changes", []), change],
                contract_revision=contract_revision, contract_history=history,
                pending_context=None, requirements=requirements, notice="", stalled=0,
                plan_checkpoint=(len(state["memory"].entries), len(state["attempts"])))
