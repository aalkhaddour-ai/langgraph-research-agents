"""The language model chooses an action. The director enforces run policy."""

from ...models import InvalidModelDecision
from ...tools.contracts import ENVIRONMENT_TOOLS, Assignment, ResearchStep
from ...tools.capabilities import validate_evidence_request
from ..code.graph import build_code_agent_graph
from ..code.controller import CodeAgentController
from ..answer_selection import DEFAULT_ANSWER_MODE
from ..director import Director, STOP
from ..delegation import assignment_for, audited_answer, delegated_result, delegation_sources, record_audited_result
from ..formatting import is_non_answer
from ..planning import (calculator_step, execution_plan, initial_lookup, inventory_update,
                        mandatory_computation, method_ready)
from .. import review
from ..review import assess, repeated_objection, show_facts
from ..workflow import invoke_workflow
from . import prompts
from .state import Action, EvidenceAction, LLMAgentState, Lookup


class LLMAgentController(Director):
    """Own model-directed action selection, delegated work and answer selection."""

    inspection_key = "decision"

    def __init__(self, models, toolbox, *, force_best_answer=True, trace=False,
                 answer_mode=DEFAULT_ANSWER_MODE):
        super().__init__(models, toolbox, force_best_answer=force_best_answer, trace=trace, answer_mode=answer_mode)
        self.code_controller = None
        self._whole_program_checkpoint = None

    def _select(self, state, instructions, schema, **guidance):
        instructions, context, permitted = self._action_request(state, "director", instructions, schema, **guidance)
        return self.models.structured("director", instructions, context, permitted)

    def _choose(self, state):
        """Admit an unambiguous initial operation or decide from the current findings."""
        plan = execution_plan(state)
        entries, attempts = state["memory"].entries, state["attempts"]
        if state.get("plan_checkpoint") == (len(entries), len(attempts)) and not state.get("stalled"):
            if step := initial_lookup(state, self.toolbox):
                self._show("Source", f"{step.source} · through {step.as_of}" if step.as_of else step.source)
                return step
        guidance = self._review_guidance(state)
        pending = self._needs_observation(state, plan, role="director")
        repeated = bool(state.get("stalled") and guidance)
        if attempts and attempts[-1]["step"] == state["steps"]:
            assessment = attempts[-1]["assessment"]
            if guidance:
                if plan.get("method") and self.toolbox.allow_code:
                    guidance["next_step"] += (" Gather missing inputs first. If the computation needs revision,"
                                            " use compute to request a revised solver in text."
                                            " Describe the correction. The coding agent writes the program.")
            elif assessment and assessment["sufficient"]:
                # The director already proposed the exact answer. A clean,
                # current review of direct evidence needs no extra copy turn.
                candidate = attempts[-1]["candidate"]
                cited = set(assessment["supporting_evidence"])
                direct = {row["id"] for row in self.snapshots[-1].get("evidence", [])
                          if not row["partial"] and not row["provenance"].get("provisional")
                          and row["provenance"].get("scope") not in {"receipt", "catalog", "search"}}
                if (cited and cited <= direct and assessment["confidence"] == "high"
                        and self._verified(state, candidate)):
                    return Action(action="finish", text=candidate, source="", offset=0, video=None)
                # Uncertain or indirect support still merits a second look.
                return self._select(state, prompts.CONFIRM, Action, **guidance)
        if state.get("stalled", 0) >= self.budget.profile.stall_threshold:
            guidance["next_step"] = ("Reassess unresolved dependencies. Change the method or request a new plan. "
                                     + guidance.get("next_step", "")).strip()
        if plan.get("calculator"):
            prompt, schema = calculator_step(state, pending, collect=Lookup, decide=Action)
            return self._select(state, prompt, schema, **guidance)
        if pending:
            return self._select(state, prompts.ACQUIRE, Lookup, **guidance)
        if repeated:
            return self._select(state, prompts.RECOVER, EvidenceAction, **guidance)
        return self._select(state, prompts.DIRECTOR, Action, **guidance)

    def _direct(self, state: LLMAgentState) -> dict:
        """Check completed operations first, then admit exactly one new action."""
        decision = state.get("decision")
        if decision and decision.action == "finish" and self._verified(state, decision.text):
            return self._selected(state, decision.text, "supported", "Independent review passed")
        if state.get("outcome") == "stop":
            return self._decide(state, state["reason"])
        if state.get("pending_program"):
            pending = state["pending_program"]
            if state.get("outcome") == "need":
                validate_evidence_request(pending.request)
                return dict(route="tool_executor", decision=pending.request)
            if state.get("outcome") == "acquired":
                return dict(route="code_delegate")
        if state.get("stalled", 0) >= self.budget.profile.blocker_threshold:
            return self._decide(state, "Repeated actions without new evidence")
        if not self.budget.can_start_operation(reserve=self.after_proposal):
            return self._decide(state)
        entries = state["memory"].entries
        if (state.get("outcome") == "planned" and self.toolbox.allow_code and method_ready(state)
                and self._whole_program_checkpoint != (len(self.plans), len(entries))
                and (state["plan_checkpoint"][0] < len(entries) or not initial_lookup(state, self.toolbox))):
            return self._compute(state)
        try:
            with self.budget.reserve_required_calls(self.after_proposal):
                action = self._choose(state)
        except InvalidModelDecision:
            return self._skip(state, self._decision_feedback(state))
        except STOP:
            return self._decide(state)
        self._show("Director", action.action)
        if action.action == "blocked":
            if feedback := self._recovery_feedback(state, action.text, role="director"):
                return self._skip(state, feedback)
            return self._decide(state, "Recovery blocked: " + action.text.strip(), blocked=True)
        index, attempts = state["plan_checkpoint"]
        new = entries[index:]
        plan = execution_plan(state)
        if self.toolbox.allow_code and (action.action == "compute" or
                                       action.action == "execute_python" and plan.get("method")):
            return self._compute(state, action)
        first_step = not new and len(state["attempts"]) == attempts
        if (first_step and action.action == "web_search" and plan.get("approach") in ("reason", "compute")
                and not plan["understanding"].get("open_questions")):
            return self._skip(state, "The plan is self-contained. Use the givens or compute locally first.")
        if action.action in ("evaluate", "finish"):
            return self._offer(state, action, new)
        if action.action == "replan":
            if len(state["attempts"]) == attempts and not any((i.error or {}).get("code") != "duplicate" for i in new):
                return self._skip(state, "No change since the plan. Investigate a different question.")
            return dict(route="planner", notice=action.text, steps=state["steps"] + 1)
        assignment = assignment_for(action, state)
        target = "delegated_researcher" if action.action == "investigate" else "tool_executor"
        return dict(route=target, assignment=assignment, decision=action.model_copy(update={"assignment": assignment}),
                    steps=state["steps"] + 1, notice="")

    def _offer(self, state, action, new):
        if execution_plan(state).get("approach") == "clarify" and not any(item.evidence for item in new):
            return self._skip(state, "Resolve the unclear term using the supplied material or a focused lookup.")
        action.text = self._candidate(state, action.text)
        if self.toolbox.allow_code and mandatory_computation(state) and not any(
                row.evidence and audited_answer(state, row.provenance.get("computation", {})) == action.text
                for row in new):
            if self._whole_program_checkpoint == (len(self.plans), len(state["memory"].entries)):
                return self._skip(state, "No matching result. Gather missing inputs or revise the method.")
            self._ensure_code_controller()
            self.code_controller.selection_proposal = action.text
            return self._compute(state)
        if is_non_answer(state["question"], action.text):
            return self._recover_non_answer(state)
        if self._verified(state, action.text):
            return self._selected(state, action.text, "supported", "Independent review passed")
        if self._prior_review(state, action.text):
            return self._skip(state, "Already evaluated. Seek new evidence or revise the candidate.")
        bindings = dict(source_matches=action.step.source_matches) if self._bind_sources(state) else {}
        return self._proposal(state, action.text, conclusion=getattr(action, "conclusion", None),
                              decision=action, steps=state["steps"] + 1, **bindings)

    def _compute(self, state, action=None):
        if not self.budget.can_start_operation(calls=3, reserve=self.after_proposal):
            return self._decide(state, "Insufficient budget for program, audit and director decision")
        assignment = assignment_for(action, state) if action else Assignment(scope="question", target=state["question"])
        updates = dict(route="code_delegate", assignment=assignment, notice=action.text if action else "")
        return updates | self._computation_settings(state, action, assignment)

    def _skip(self, state, reason):
        self._show("Skipped", reason)
        return dict(route="director", outcome="stalled", steps=state["steps"] + 1,
                    notice=reason, stalled=state.get("stalled", 0) + 1)

    def tool_executor(self, state: LLMAgentState) -> dict:
        """Execute one authorized action and return its own linked outcome."""
        memory, action = state["memory"], state["decision"]
        if self.toolbox.allow_code and action.action in (*ENVIRONMENT_TOOLS, "execute_python"):
            self._ensure_code_controller()
        pending = state.get("pending_program")
        try:
            progress = memory.progress
            reserve = self._tool_call_reserve(state, resume_program=bool(pending))
            with self.budget.reserve_required_calls(reserve):
                item = self.toolbox.run(action.with_question(state["question"]), memory)
        except STOP:
            return dict(outcome="stop", reason="No more specialist calls.")
        updates = dict(operation=item, memory=memory)
        if state.get("pending_context"):
            return dict(**updates, outcome="inspected" if item.observation_ids else "inspection_needed",
                        steps=state["steps"] + 1)
        if pending:
            self.code_controller.executions[-1]["observation"] = item.id
            if not item.failed:
                return dict(**updates, outcome="acquired", steps=state["steps"] + 1)
            updates.update(pending_program=None)
        return dict(**updates, **inventory_update(state, item), outcome="observed",
                    stalled=self._stalls_after_tool(state, item, progress),
                    notice=item.text if item.failed else "")

    def _ensure_code_controller(self):
        if self.code_controller is None:
            self.code_controller = CodeAgentController(
                self.models, self.toolbox, force_best_answer=self.force_best_answer, trace=self.trace,
                answer_mode=self.answer_mode, delegate=True,
            )

    def _repeated_computation(self, state, result):
        """Check the rejected proof before a fresh record ID can hide the repetition."""
        if result.assignment.scope != "question" or not state["attempts"]:
            return False
        candidate = self._candidate(state, result.output.answer)
        prior = self._prior_review(state, candidate)
        if not prior or prior["sufficient"]:
            return False

        def proof_key(proof):
            # Ignore version and the preceding operation receipt. Retain the
            # actual inputs, program, output, assignment and audit findings.
            manifest = proof.get("bound_inputs", {})
            return ({k: v for k, v in proof.items() if k not in {"version", "bound_inputs"}},
                    {k: v for k, v in manifest.items() if k != "operation"})

        current = proof_key(result.proof)
        return any(current == proof_key(row.provenance["computation"])
                   for row in state["memory"].get_observations(evidence_only=True)
                   if row.provenance.get("computation"))

    def code_delegate(self, state: LLMAgentState) -> dict:
        """Resume a pending version after the parent has supplied its missing input."""
        self._ensure_code_controller()
        initial = dict(state, reason=state.get("notice", ""), continue_window=False,
                       program_assignment=state["assignment"])
        if pending := state.get("pending_program"):
            initial.update(program=pending.program, output=pending.output, continue_window=True, outcome="acquired")
        result = invoke_workflow(build_code_agent_graph, self.code_controller, initial, delegate=True)
        assignment = state["assignment"]
        response = delegated_result(result, self.code_controller, assignment)
        memory = state["memory"]
        updates = dict(delegated_result=response, pending_program=None, steps=max(state["steps"] + 1, result["steps"]),
                       memory=memory, notice=response.reason, outcome="observed")
        if response.status != "need":
            updates["assignment_method"] = None
        if response.status == "need":
            updates.update(pending_program=response, outcome="need")
        elif response.status == "audited" and self._repeated_computation(state, response):
            operation = memory.recorder.record("execute_python", response.output.answer, guidance=True,
                                               step=updates["steps"], provenance=dict(scope="duplicate"))
            updates.update(operation=operation, stalled=state.get("stalled", 0) + 1,
                           notice="This computation already failed review. Change the method or evidence.")
        elif response.status == "audited":
            progress = memory.progress
            updates["operation"] = record_audited_result(memory, response, step=updates["steps"])
            updates["stalled"] = state.get("stalled", 0) + 1 if memory.progress == progress else 0
            if assignment.scope != "question":
                updates["notice"] = "The audited result addresses only the assigned task. Continue with the remaining work."
        else:
            updates.update(outcome="blocked", stalled=state.get("stalled", 0) + 1, operation=None)
        # Solving a subgoal leaves the full program outstanding, even when
        # the two answers happen to be identical.
        if assignment.scope == "question":
            self._whole_program_checkpoint = len(self.plans), len(memory.entries)
        return updates

    def delegated_researcher(self, state: LLMAgentState) -> dict:
        """Research a focused question with lightweight references and no prior verdicts."""
        task, memory = state["decision"], state["memory"]
        question = task.text.strip() or state["question"]
        # A delegation may cover the whole task. Its individual lookups are
        # intermediate evidence until the director considers the handoff.
        assignment = state["assignment"]
        if assignment.scope == "question":
            assignment = Assignment(scope="research", target=question)
        sources = delegation_sources(task)
        relevant = set()
        for reference in sources:
            source = reference["source"]
            relevant.update(self.toolbox.related_ids(source))
            relevant.update(item.id for item in memory.entries if source in item.files)
        self._show("Delegated research", question)
        count = failures = 0
        initial_progress = memory.progress
        operation = None
        status = "blocked"
        reason = "The research budget ran out before the target was resolved."
        with self.budget.reserve_required_calls(self.after_proposal + 1):
            while self.models.available() and failures < self.budget.profile.stall_threshold:
                # The last lookup may have used the remaining discovery allowance.
                schema = self.toolbox.capabilities.schema(ResearchStep, role="delegated_researcher")
                context = dict(question=question, sources=sources,
                               source=sources[0]["source"] if len(sources) == 1 else "",
                               python_available="execute_python" in schema.variants, **self.budget.progress())
                instructions = prompts.DELEGATED_RESEARCHER + self.toolbox.capabilities.action_guide(schema)
                context["observations"] = memory.context.findings(
                    "delegated_researcher", ids=relevant, instructions=instructions, schema=schema,
                    other_inputs=context, attachments=[])
                try:
                    step = self.models.structured("delegated_researcher", instructions, context, schema)
                    if step.action in {"completed", "blocked"}:
                        status, reason = step.action, step.text.strip()
                        break
                    progress = memory.progress
                    step = step.model_copy(update={"assignment": assignment})
                    operation = self.toolbox.run(step.with_question(question), memory)
                    count += 1
                    relevant.update(operation.observation_ids)
                    relevant.add(operation.id)
                    failures = failures + 1 if memory.progress == progress else 0
                except InvalidModelDecision:
                    reason = "The delegated researcher returned no valid step."
                    break
                except STOP:
                    break
        if failures >= self.budget.profile.stall_threshold:
            reason = "Repeated attempts added no new information. Change the approach."
        if status == "completed" and not memory.get_observations(relevant, evidence_only=True):
            status, reason = "blocked", "No supporting observations were recorded for the target."
        # A handoff is a routing hint. Only the tool recorder may add evidence.
        stalled = memory.progress == initial_progress
        return dict(memory=memory, operation=operation, outcome="observed" if status == "completed" else "blocked",
                    steps=state["steps"] + max(0, count - 1),
                    stalled=state.get("stalled", 0) + 1 if stalled else 0,
                    notice=f"Delegated research {status}. {reason}")

    def answer_evaluator(self, state: LLMAgentState) -> dict:
        """Review one candidate independently against the active task revision."""
        answer = state["decision"].text.strip()
        snapshot = review.make_snapshot(state, answer)
        plan = execution_plan(state)
        try:
            assessment = assess(self.models, prompts.ANSWER_EVALUATOR, snapshot, self.toolbox.page, plan)
        except STOP:
            assessment = None
        self.snapshots.append(snapshot)
        if assessment:
            show_facts(assessment, self._show)
            status = "supported" if assessment.sufficient else "insufficient"
            self._show("Review", f"{status} · {assessment.confidence} confidence")
            if assessment.supporting_evidence:
                self._show("Supporting observations", ", ".join(assessment.supporting_evidence))
            for concern in [*assessment.concerns, assessment.contradictions, assessment.gaps]:
                if concern.strip():
                    self._show("Concern", concern)
        attempt = review.answer_attempt(state, snapshot, assessment)
        repeated = bool(assessment and not assessment.sufficient and repeated_objection(attempt, state["attempts"]))
        return dict(attempts=[*state["attempts"], attempt], outcome="evaluated" if assessment else "stop",
                    reason="" if assessment else "Independent evaluation could not finish",
                    stalled=state.get("stalled", 0) + 1 if repeated else 0, notice="")
