"""Common run policy for model-directed and Python-directed workflows."""

from functools import partial

from openai import APITimeoutError

from ..budget import BudgetExhausted, RunBudget, PROFILES
from ..memory.context import verdicts
from ..models import InvalidModelDecision
from ..tools.contracts import InvestigationConclusion
from . import planning, review
from .answer_selection import (
    DEFAULT_ANSWER_MODE, NoConcreteAnswer, decide, decision_input, final_input,
    reading_input, select_reading,
)
from .conclusion import can_retain_conclusion, support_issue
from .delegation import audited_answer, operation_report
from .formatting import has_strict_format, output_issue, planned_answer
from .planning.requirements import (allows_answer_without_reading, annotate_titles, check_mentions, eligible_reading,
                                    keeps_required_records, missing_record_details, opened_input_ids,
                                    source_repair_targets)
from .planning.revisions import InvalidPlanRevision
from .review.obligations import unmatched_sources
from .workflow import window_boundary


STOP = (BudgetExhausted, APITimeoutError)


class Director:
    """Services are bound once to a run. Every node returns only changed fields."""

    def __init__(self, models, toolbox, *, force_best_answer=True, trace=False,
                 answer_mode=DEFAULT_ANSWER_MODE):
        self.models, self.toolbox = models, toolbox
        self.budget = getattr(models, "budget", None)
        if not isinstance(self.budget, RunBudget):
            # Third-party scripted model providers may supply no accounting interface.
            self.budget = RunBudget(PROFILES["low"])
        self.force_best_answer, self.trace, self.answer_mode = force_best_answer, trace, answer_mode
        self.after_proposal = int(force_best_answer) + int(answer_mode == "review")
        self.plans, self.snapshots = [], []
        self.decision_context = None
        self.window_steps = 0
        self._challenged_attempt = 0
        self._setup_retry_progress = None

    def _show(self, label, value):
        if self.trace:
            print(f"{label} → {value}", flush=True)

    def _progress(self, state):
        checkpoint, _ = state.get("plan_checkpoint", (0, 0))
        entries = state["memory"].entries
        distinct, new = state["memory"].evidence_counts(checkpoint)
        return dict(successful_observations=distinct,
                    failed_operations=sum(i.failed for i in entries),
                    new_evidence_since_plan=new,
                    blocked_repeats=state.get("stalled", 0), notice=state.get("notice", ""))

    def _needs_observation(self, state, plan, *, role):
        """Keep hard source obligations separate from an initial opportunity to check a fact."""
        if (state.get("outcome") in {"observed", "audited"} and not self._source_blocker(state)
                and any(opened_input_ids(proof) for _, proof, _ in self._audited_program_results(state))):
            # A program can directly inspect its authorized file. A second
            # reading is a director choice once those access receipts exist.
            return False
        if review.needs_observation(dict(state, plan=plan)):
            return True
        # A plan can identify a missing fact without dictating how to find it.
        # After an actual attempt the director can change course, including on failure.
        if not self._initial_external_facts(state):
            return False
        return "web_search" in self.toolbox.capabilities.choices(role)

    @staticmethod
    def _initial_external_facts(state):
        if state["memory"].events or state["attempts"]:
            return []
        return (state.get("planning_metadata") or {}).get("external_facts", [])

    def _last_operation(self, state) -> dict:
        """Show the current result only on the next decision, never on a later repair."""
        if state.get("outcome") == "observed" and (operation := state.get("operation")):
            return operation_report(state, operation)
        if state.get("outcome") == "audited":
            value = planned_answer(state["output"].answer, state["question"], planning.execution_plan(state))
            if receipt := self._program_receipt(state, value):
                return dict(tool="execute_python", status="success", scope="question",
                            result=receipt.pop("answer"), scope_matches_task=True, **receipt)
        return {}

    def _context(self, state, role, *, instructions, schema, **guidance):
        """Size findings after the role, request schema and other fields are known."""
        memory = state["memory"]
        variants = getattr(schema, "variants", None)
        python_available = self.toolbox.allow_code if variants is None else bool(
            {"compute", "execute_python"}.intersection(variants))
        context = dict(question=state["question"], attachment=state.get("attachment"),
                       attachments=state.get("attachments", []), plan=state.get("plan"),
                       requirements=state.get("requirements"), **guidance,
                       python_available=python_available, **self.budget.progress())
        if state.get("task_instruction_sources"):
            context["task_instruction_sources"] = state["task_instruction_sources"]
        if self._pending_format_repair(state):
            context["last_format_rejection"] = state["format_rejections"][-1]
        project_row = None
        priority_ids = ()
        evidence_budget = None
        if role == "planner":
            context.update(pending_context=state.get("pending_context"), progress=self._progress(state),
                           attempts=verdicts(state["attempts"]),
                           notice=state.get("notice") or state.get("reason", ""))
        else:
            if facts := self._initial_external_facts(state):
                context["external_facts"] = facts
            requirements = state.get("requirements") or {}
            can_cite = self._bind_sources(state) and variants and not {"finish", "evaluate"}.isdisjoint(variants)
            if can_cite:
                project_row = partial(annotate_titles, requirements)
            if can_cite and requirements.get("described_sources"):
                context["citation_rule"] = (
                    "For each described_sources entry use its exact wording as source. Fill identity_quote "
                    "with a verbatim heading, row or sentence identifying the record in that reading. "
                    "Use a separate match per source_identifiers group. A publisher_quote can establish "
                    "the issuing organization on the same document. Verify the actual record and facts.")
            operation = state.get("operation")
            if (state.get("outcome") == "observed" and operation and operation.observation_ids
                    and not state.get("pending_context")):
                if state.get("stalled"):
                    context["last_result"] = ("This operation repeated known material. It adds no independent support. "
                                              "Use what is established or change the source or method.")
                if variants is None or {"finish", "evaluate"}.intersection(variants):
                    context.setdefault("next_step", "Propose the bare answer if the findings establish it. "
                                       "Only pursue a specific missing relationship that could change it.")
            context.update(searches_already_tried=self.toolbox.searches, read_limits=self.toolbox.read_limits,
                           notice=state.get("notice") or state.get("reason", ""), progress=self._progress(state),
                           attempts=verdicts(state["attempts"]))
            if report := self._last_operation(state):
                priority_ids = report.get("observation_ids") or report.get("references", ())
                context["last_operation"], evidence_budget = memory.context.operation_view(
                    report, role, instructions=instructions, schema=schema, other_inputs=context, attachments=[])
        context["evidence"] = memory.context.findings(
            role, instructions=instructions, schema=schema, other_inputs=context, attachments=[],
            project_row=project_row, priority_ids=priority_ids, token_budget=evidence_budget)
        return context

    @staticmethod
    def _title_retry_ids(state, evidence):
        """Only narrow a single literal title whose full set of eligible readings is visible."""
        requirements = state["requirements"]
        names = requirements["named_sources"]
        if len(names) != 1 or requirements.get("described_sources") or requirements.get("source_identifiers"):
            return ()
        title = names[0]
        visible = {row["id"] for row in evidence if title in row.get("matching_titles", {})
                   and not row.get("partial")}
        if not visible:
            return ()
        memory = state["memory"]
        missing_editions = set(requirements.get("source_qualifiers", {}).get(title, ()))
        eligible = []
        for item in memory.get_observations(evidence_only=True):
            # Projected provenance may contain offsets only. Check the original
            # spans and require coverage of all requested editions across them.
            row = memory.context.row(item)
            matches = annotate_titles(requirements, row).get("matching_titles", {})
            if title in matches:
                if item.id not in visible:
                    return ()
                missing_editions.difference_update(matches[title])
                eligible.append(item.id)
        return () if missing_editions else tuple(eligible)

    def _action_request(self, state, role, instructions, schema, **guidance):
        """Keep all alternative actions and the ordinary evidence budget on a citation retry."""
        registry = self.toolbox.capabilities
        options = dict(role=role, bind_sources=self._bind_sources(state), allow_blocked=self._allow_blocked(state))
        permitted = registry.schema(schema, **options)
        instructions += registry.action_guide(permitted)
        context = self._context(state, role, instructions=instructions, schema=permitted, **guidance)
        normal = instructions, context, permitted
        if state.get("outcome") != "stalled" or not options["bind_sources"]:
            return normal
        submissions = {"finish", "evaluate"}
        if submissions.isdisjoint(permitted.variants) or not permitted.variants.keys() - submissions:
            return normal
        ids = self._title_retry_ids(state, context["evidence"])
        if not ids:
            return normal
        narrowed = registry.schema(schema, **options, source_evidence_ids=ids)
        if narrowed.variants.keys() != permitted.variants.keys():
            return normal
        retry = dict(context, citation_rule="The title matches " + ", ".join(ids) +
                     ". Cite only a supporting reading. If none supports the answer, choose another available step.")
        del retry["evidence"]
        # The enum and hint take space. Never displace evidence or call another
        # model to fit them. Revert to the ordinary request if the view changes.
        retry["evidence"] = state["memory"].context.findings(
            role, instructions=instructions, schema=narrowed, other_inputs=retry, attachments=[],
            project_row=partial(annotate_titles, state["requirements"]), summarize=False)
        if retry["evidence"] != context["evidence"]:
            return normal
        return instructions, retry, narrowed

    def planner(self, state):
        """Interpret the task, with one budgeted correction for an unusable decision."""
        source_issue = dict(outcome="source_unresolved", pending_context=None,
                            reason="A required source could not be tied to the caller's instructions.")
        correcting_source = False
        retained = []
        targets = []
        try:
            with self.budget.reserve_required_calls(self.after_proposal + 1):
                capabilities = self.toolbox.capabilities
                instructions = planning.planner_instructions(capabilities)
                for attempt in range(2):
                    repair = {"retained_sources": [item.model_dump() for item in retained]} if retained else {}
                    if targets:
                        repair["source_repairs"] = targets
                    context = self._context(state, "planner", instructions=instructions,
                                            schema=planning.planner_schema(), **repair)
                    try:
                        result = planning.propose_plan(self.models, capabilities, context, instructions=instructions)
                    except InvalidModelDecision:
                        if correcting_source:
                            return source_issue
                        if attempt or not self.budget.can_start_operation():
                            raise
                        feedback = planning.prompts.INVALID_PLAN
                    else:
                        validated, invalid = (check_mentions(state, result.source_mentions)
                                              if isinstance(result, planning.PlanReady) else ([], False))
                        if targets and not keeps_required_records(targets, validated):
                            return source_issue
                        if invalid:
                            if attempt or not self.budget.can_start_operation():
                                return source_issue
                            correcting_source = True
                            retained = validated
                            targets = source_repair_targets(state, result.source_mentions)
                            feedback = planning.prompts.INVALID_SOURCE
                        elif (not attempt and planning.policy.missing_inspection_target(result, state)
                              and self.budget.can_start_operation()):
                            feedback = planning.prompts.MISSING_TARGET
                        else:
                            if retained:
                                if not isinstance(result, planning.PlanReady):
                                    return source_issue
                                # Protect the verified portion even if repair returns
                                # an empty list or changes a required role to optional.
                                additions = [item for item in retained if item not in result.source_mentions]
                                result = result.model_copy(update={"source_mentions": [*result.source_mentions, *additions]})
                            break
                    # The correction consumes a fresh request, never a tool call.
                    # Rebuild the context without echoing the invalid payload.
                    instructions += "\n" + feedback
            if isinstance(result, planning.ContextRequired):
                return dict(**planning.request_context(result, state), outcome="inspection_needed")
            update = planning.record_plan(result, state, self.plans, self._show)
            return dict(**update, outcome="planned")
        except InvalidPlanRevision as error:
            # Validation happens before the new revision is installed. Preserve
            # the previous plan and all work attributed to its original IDs.
            return dict(outcome="revision_rejected", pending_context=None,
                        reason=f"Replan rejected. {error} Continue with the current plan.")
        except STOP:
            if correcting_source:
                return source_issue
            return dict(outcome="stop", reason="Planning budget exhausted")

    def _planned(self, state):
        """Bind plan settings once and preserve rules discovered during later reads."""
        outcome = state.get("outcome")
        # A delegate can return several readings in one turn. Check the active
        # observations before routing a proposal or resuming a waiting program.
        updates = planning.refresh_requirements(state) if outcome in {"observed", "acquired"} else {}
        requirements = updates.get("requirements") or state.get("requirements") or {}
        if requirements.get("program") and not self.toolbox.allow_code:
            raise ValueError("The question requires a program but Python execution is disabled.")
        if outcome != "planned":
            return updates
        if state.get("execution", {}).get("revision") == state.get("plan_revision"):
            return {}
        with self.budget.reserve_required_calls(self.after_proposal + 1):
            return planning.configure_task(state, self.toolbox)

    def _tool_call_reserve(self, state, *, resume_program=False):
        """Protect the remaining path throughout the reader and any retries."""
        if state.get("pending_context"):
            # Interpreting the new context and proposing a candidate each take a call.
            return self.after_proposal + 2
        # A tool may report an answer to its assignment. The next decision
        # still has to check whether the entire task is satisfied.
        return self.after_proposal + 1 + int(resume_program)

    def _inspection(self, state, key):
        """Try another permitted reader under the same request after a failed inspection."""
        if state.get("outcome") == "inspected":
            return dict(route="planner")
        reserve = self._tool_call_reserve(state)
        try:
            if state.get("outcome") == "stop":
                raise planning.policy.InspectionUnavailable(
                    state.get("reason") or "The required context could not be established.")
            if not self.budget.can_start_operation(calls=0, reserve=reserve):
                raise planning.policy.InspectionUnavailable("Insufficient budget to inspect the requested material.")
            lookup = planning.planning_inspection(
                state, self.toolbox, allow_model_readers=self.budget.can_start_operation(reserve=reserve))
        except planning.policy.InspectionUnavailable as exc:
            if not state.get("plan"):
                raise ValueError(f"Planning blocked. {exc}") from None
            notice = f"Replanning blocked. {exc} Continue with the current plan or change approach."
            if blocker := self._source_blocker(state):
                notice += " " + blocker
            return self._skip(state, notice) | dict(pending_context=None, notice=notice)
        return dict(route="tool_executor", **{key: lookup})

    def next_step(self, state):
        """Resume from the last recorded outcome without rerunning the prior node."""
        self.budget.check_cancelled()
        if boundary := window_boundary(self, state):
            return boundary
        updates = {"continue_window": False} if state.get("continue_window") else {}
        try:
            updates.update(self._planned(state))
        except STOP:
            updates.update(outcome="stop", reason="Insufficient capacity for required planning checks.")
        current = state | updates
        if current.get("outcome") == "source_unresolved":
            updates.update(self._unmet_requirement(current["reason"]))
        elif current.get("outcome") == "revision_rejected":
            updates.update(self._skip(current, current["reason"]))
        elif current.get("pending_context"):
            updates.update(self._inspection(current, self.inspection_key))
        else:
            updates.update(self._direct(current))
        # A citation belongs to this proposal only. Keep the underlying readings
        # available for recovery, but never lend old links to a later answer.
        if not updates.get("answer") and (state.get("source_matches") or updates.get("source_matches")):
            updates["source_matches"] = []
        if state.get("proposal_support"):
            updates["proposal_support"] = None
        return updates

    def _candidate(self, state, text):
        result = planned_answer(text, state["question"], planning.execution_plan(state))
        if result != text.strip():
            self._show("Formatted", f"{text.strip()} → {result}")
        return result

    @staticmethod
    def _prior_review(state, answer):
        return review.prior_review(state, answer)

    def _verified(self, state, answer):
        assessment = self._prior_review(state, answer)
        return bool(assessment and assessment["sufficient"]
                    and assessment.get("semantic_status", "supported") == "supported"
                    and not output_issue(answer, state["question"], planning.execution_plan(state)))

    @staticmethod
    def _pending_format_repair(state):
        if not state.get("format_rejections"):
            return False
        rejection = state["format_rejections"][-1]
        return (rejection["contract_revision"] == state.get("contract_revision", 0)
                and rejection["reviews"] == len(state["attempts"]))

    def _allow_blocked(self, state):
        """Recovery may end with a documented inability to supply the required value."""
        latest = state["attempts"][-1] if state["attempts"] else {}
        return (self._pending_format_repair(state)
                or (latest.get("assessment") or {}).get("semantic_status") == "ambiguous"
                or self._has_reading(state))

    @staticmethod
    def _has_reading(state):
        """A reading can expose a gap. A pointer, preview or intermediate calculation cannot."""
        need = (state.get("requirements") or {}).get("evidence_need")
        for item in state["memory"].get_observations():
            if (item.kind == "hypothesis" or item.coverage.get("complete") is False
                    or not eligible_reading(item.provenance, need)):
                continue
            if item.files or item.urls or item.kind == "gap":
                return True
        return False

    def _recover_non_answer(self, state):
        """Keep feasible checks open without treating a placeholder as a proposal."""
        reason = "Supply a concrete candidate or seek new evidence."
        if self._has_reading(state):
            if (state.get("stalled", 0) + 1 >= self.budget.profile.blocker_threshold
                    or not self.budget.can_start_operation(reserve=self.after_proposal)):
                return self._decide(state, "No concrete value was established from the readings.", blocked=True)
            reason += (" If no permitted check can supply the missing value, use blocked and explain "
                       "what is missing and why.")
        return self._skip(state, reason)

    def _review_guidance(self, state):
        """A blocked action changes the step count, but cannot resolve a review gap."""
        if not state["attempts"]:
            return {}
        latest = state["attempts"][-1]
        assessment = latest.get("assessment")
        if not assessment or assessment["sufficient"]:
            return {}
        if self._prior_review(state, latest["candidate"]) != assessment:
            return {}
        check = (assessment.get("next_check") or assessment.get("gaps")
                 or assessment.get("contradictions") or "Resolve the last review gap or correct the candidate.")
        if assessment.get("semantic_status") == "ambiguous":
            check = ("Compare the plausible readings in the last assessment. Test what changes the requested "
                     "result against the task or a discriminating observation. Do not turn a preference into "
                     "a rule or replace the requested value with an explanation. " + check)
        return {"next_step": check}

    def _stalls_after_tool(self, state, operation, progress_before):
        """A real dependency change can enable a retry without supplying evidence."""
        memory = state["memory"]
        if memory.progress != progress_before:
            return 0
        if (operation.tool == "install_packages" and not operation.failed
                and operation.provenance.get("installed_packages")
                and self._setup_retry_progress != progress_before
                and any((event.failure or {}).get("code") == "module_missing"
                        for event in memory.unresolved_issues())):
            # One recovery opportunity per evidence checkpoint. Repeated setup
            # cannot sustain a loop and the error remains open until a real read.
            self._setup_retry_progress = progress_before
            return 0
        return state.get("stalled", 0) + 1

    def _recovery_feedback(self, state, explanation, *, role):
        """Challenge an untried evidence gap once. Never force a lookup or grant access."""
        if not explanation.strip():
            return "Explain why the unresolved check cannot be completed."
        attempts = state["attempts"]
        if (len(attempts) == self._challenged_attempt or state["memory"].events
                or not self._review_guidance(state)):
            return ""
        assessment = attempts[-1]["assessment"]
        if (assessment.get("objection") not in {"coverage", "input", "comparison", "attribution", "conflict"}
                or not assessment.get("next_check", "").strip()):
            return ""
        available = self.toolbox.capabilities.choices(role)
        can_read = bool(state.get("attachments") or state.get("attachment")) and "read_file" in available
        can_search = "web_search" in available and self.budget.remaining_search_requests() != 0
        if not (can_read or can_search) or not self.budget.can_start_operation(reserve=self.after_proposal):
            return ""
        self._challenged_attempt = len(attempts)
        return ("No evidence operation has been attempted. Try a permitted check relevant to the gap. "
                "If none applies, identify the unavailable prerequisite or restriction in blocked.")

    @staticmethod
    def _computation_settings(state, action, assignment):
        """Only a whole-question strategy can change how a final proposal is admitted."""
        method = getattr(action, "method", None)
        if assignment.scope != "question":
            return dict(assignment_method=method.model_dump() if method else None)
        if method:
            return dict(execution=dict(state.get("execution", {}), method=method.model_dump()))
        return {}

    def _source_blocker(self, state):
        """Check active source records and audited file access independently of prompt size."""
        snapshot = None
        if state.get("computed") and state.get("output") and getattr(self, "programs", []):
            # A later prompt may omit a valid reading. Only its provenance is
            # needed here, while review still checks the evidence actually cited.
            readings = [dict(tool=item.tool, provenance=item.provenance, files=item.files,
                             urls=item.urls, kind=item.kind)
                        for item in state["memory"].get_observations(evidence_only=True)]
            snapshot = dict(code=state["program"].code, facts=state["output"].facts,
                            audit=self.programs[-1].get("review", {}),
                            bound_inputs=state.get("bound_inputs", {}), evidence=readings)
        missing = planning.unresolved_sources(state, snapshot=snapshot)
        if missing:
            return planning.describe_source_gaps(state, missing)
        return ""

    def _decision_feedback(self, state):
        """Give a fresh choice the outstanding obligation without copying the invalid reply."""
        if blocker := self._source_blocker(state):
            return blocker
        if self._bind_sources(state):
            return ("Pair each required source name with its actual reading ID in source_matches. "
                    "Correct the citations using existing readings if sufficient. Inspect only missing material.")
        return "No valid final decision. Choose one available action."

    def _bind_sources(self, state):
        """Without an independent review, only a proposal with its own citations may finish."""
        return self.answer_mode != "review" and bool((state.get("requirements") or {}).get("named_sources"))

    @staticmethod
    def _check_source_bindings(state, matches):
        rows = [state["memory"].context.row(row)
                for row in state["memory"].get_observations(evidence_only=True)]
        links = [match.model_dump() for match in matches]
        proposal = dict(source_matches=links, supporting_evidence=[link["evidence_id"] for link in links])
        missing = unmatched_sources(state["requirements"], rows, proposal)
        if missing:
            described = set(state["requirements"].get("described_sources", ())).intersection(missing)
            if described:
                # Only echo known observation IDs, never free-form content from an invalid proposal.
                known = {row["id"] for row in rows}
                empty = sorted({link["evidence_id"] for link in links if link["source"] in described
                                and link["evidence_id"] in known and not link["identity_quote"].strip()})
                reason = "Empty identity_quote for " + ", ".join(empty) + ". " if empty else ""
                reason += "".join(missing_record_details(state["requirements"], source, rows, links)
                                  for source in sorted(described))
                return (reason + "Correct source_matches. Copy the identifying passage verbatim into "
                        "identity_quote from that evidence ID. Use a separate match per record. "
                        "If an ID or publisher credit is absent, seek a primary reading containing it. "
                        "Do not repeat a rejected binding. Missing: "
                        + ", ".join(missing))
            return ("Correct source_matches using existing readings when possible. Choose a supporting ID "
                    "whose matching_titles includes the required title and any requested edition. "
                    "Rewording a quote cannot change its source. Missing: " + ", ".join(missing))
        return ""

    def _required_program_answers(self, state) -> set[str] | None:
        """None permits an ordinary answer. An empty set means a required audit is missing."""
        if not (state.get("requirements") or {}).get("program"):
            return None
        return self._audited_program_answers(state)

    def _audited_program_results(self, state):
        """Use the same current, whole-task executions for admission and final selection."""
        if state.get("computed") and getattr(self, "programs", []) and self.executions:
            execution, program = self.executions[-1], self.programs[-1]
            target = state.get("program_assignment")
            output = execution.get("result") or {}
            if execution.get("version") == len(self.programs) and not execution.get("error"):
                proof = dict(code=program["code"], audit=program.get("review"),
                             assignment=target.model_dump() if target else dict(scope="question", target=state["question"]),
                             answer=output.get("answer"), inputs=output.get("evidence", []), facts=output.get("facts"),
                             bound_inputs=state.get("bound_inputs"))
                if value := audited_answer(state, proof):
                    yield value, proof, None
        for row in reversed(state["memory"].get_observations(evidence_only=True)):
            if row.provenance.get("scope") != "computation":
                continue
            proof = row.provenance.get("computation") or {}
            if (row.provenance.get("provisional") or row.provenance.get("excerpt_of") or row.subgoal_id
                    or row.provenance.get("assignment", proof.get("assignment")) != proof.get("assignment")):
                continue
            value = audited_answer(state, proof)
            if value and (row.text == proof["answer"] or self._candidate(state, row.text) == value):
                yield value, proof, row.id

    def _audited_program_answers(self, state) -> set[str]:
        return {value for value, _, _ in self._audited_program_results(state)}

    def _program_receipt(self, state, proposal):
        """Bind the host's read receipt and facts to the same current execution."""
        for value, proof, observation_id in self._audited_program_results(state):
            if value == proposal:
                receipt = dict(answer=value, opened_files=sorted(opened_input_ids(proof)),
                               references=proof.get("inputs", []))
                if proof.get("facts"):
                    if observation_id:
                        receipt["facts_reference"] = observation_id
                    else:
                        receipt["facts"] = proof["facts"]
                if concern := proof["audit"].get("concern"):
                    receipt["concern"] = concern
                return receipt
        return None

    def _selected(self, state, candidate, status, reason):
        """Enforce hard obligations before any candidate reaches assembly."""
        if blocker := self._source_blocker(state):
            return self._unmet_requirement(blocker)
        if not candidate:
            context = self.decision_context or {}
            issue = context.get("format_issue", "")
            return self._unresolved(issue or context.get("unresolved") or reason, format_issue=issue)
        permitted = self._required_program_answers(state)
        if permitted is not None and candidate not in permitted:
            return self._unmet_requirement("The proposed answer does not match the required audited computation.")
        if issue := self._explicit_format_issue(state, candidate):
            return self._unresolved(issue, format_issue=issue)
        return dict(route="answer_assembler", answer=candidate, submission_status=status, reason=reason)

    def _unmet_requirement(self, reason):
        """Report an unfulfilled obligation without submitting a guess or losing the run."""
        if not self.force_best_answer:
            raise ValueError(reason)
        return self._unresolved(reason)

    @staticmethod
    def _unresolved(reason, *, format_issue="", semantic_status="unreviewed"):
        """Preserve the reason outside the scored value when no answer can be submitted."""
        return dict(route="answer_assembler", answer="", submission_status="unresolved", reason=reason,
                    semantic_status=semantic_status, format_status="invalid" if format_issue else "missing",
                    output_validation=dict(valid=False, issue=format_issue))

    @staticmethod
    def _explicit_format_issue(state, answer):
        plan = planning.execution_plan(state)
        issue = output_issue(answer, state["question"], plan)
        return issue if issue and has_strict_format(plan, state["question"]) else ""

    def _reject_format(self, state, answer, issue):
        """A shape failure needs a repair before spending an independent review call."""
        rejection = dict(candidate=answer, issue=issue, step=state["steps"], reviews=len(state["attempts"]),
                         contract_revision=state.get("contract_revision", 0))
        history = [*state.get("format_rejections", []), rejection]
        reason = ("The proposed value failed the required output format. " + issue +
                  " Correct the presentation if supported. Otherwise investigate the missing value. "
                  "Never fabricate a value to fit the format.")
        update = self._skip(dict(state, format_rejections=history), reason)
        return dict(update, format_rejections=history)

    def _select_with_audit(self, state, fallback, permitted):
        """A last model call cannot substitute a value the required program never produced."""
        try:
            selected = decide(self.models, self.decision_context, fallback=fallback,
                              retain_conclusion=self.force_best_answer and can_retain_conclusion(
                                  state, self.decision_context))
        except NoConcreteAnswer as error:
            self.decision_context["unresolved"] = str(error)
            return ""
        if not selected:
            return ""
        candidate = self._candidate(state, selected)
        edit = self.decision_context.get("correction") or {}
        if (permitted is None and edit.get("accepted") and edit.get("reference") == "question"
                and edit.get("support") == "quoted_value"
                and edit["original"] in self._audited_program_answers(state)):
            # The caller need not mandate Python for its audited result to
            # deserve the same protection as a completed calculator result.
            edit.pop("support")
            edit.update(accepted=False, blocker="A quoted input alone cannot replace an audited program result.")
            self.decision_context.pop("selection_basis", None)
            return edit["original"]
        if permitted is None or candidate in permitted:
            return candidate
        correction = self.decision_context.setdefault("correction", dict(original=fallback, replacement=candidate))
        correction.update(accepted=False, blocker="Replacement lacks the required audited computation.")
        self.decision_context.pop("selection_basis", None)
        if fallback in permitted:
            return fallback
        self.decision_context["unresolved"] = "No current audited proposal is available for selection."
        return ""

    def _proposal(self, state, answer, *, conclusion: InvestigationConclusion | None = None, **updates):
        """Only the owning director may submit a proposal or spend a selection call."""
        current = state | updates
        if blocker := self._source_blocker(current):
            return self._skip(state, blocker)
        if issue := self._explicit_format_issue(current, answer):
            return self._reject_format(state, answer, issue)
        permitted = self._required_program_answers(current)
        if permitted is not None and answer not in permitted:
            return self._skip(state, "An audited computation of the whole question is required for this answer.")
        if conclusion and (issue := support_issue(current, conclusion)):
            return self._skip(state, issue)
        if self.answer_mode == "review":
            return dict(route="answer_evaluator", **updates)
        if self._bind_sources(current):
            if blocker := self._check_source_bindings(current, current.get("source_matches", [])):
                return self._skip(state, blocker)
        reason = "Answer verification disabled"
        if self.answer_mode == "final":
            reason = "Final answer from the first proposal without review"
            self.decision_context = final_input(current, answer, reason, conclusion=conclusion,
                                                program_receipt=self._program_receipt(current, answer))
            answer = self._select_with_audit(current, answer, permitted)
            if self.decision_context.get("qualified_selection"):
                if failure := self.decision_context.get("selection_failure"):
                    reason = f"Final selection interrupted ({failure}). Retained the supported director conclusion."
                return updates | self._selected(current, answer, "best_effort", reason)
        return updates | self._selected(current, answer, "unreviewed", reason)

    def _finish_from_readings(self, state, reason):
        """A last operation can return after the ordinary proposal budget is spent."""
        self.decision_context = reading_input(state, reason)
        selection = select_reading(self.models, self.decision_context)
        if selection:
            answer = self._candidate(state, selection.answer)
            if not output_issue(answer, state["question"], planning.execution_plan(state)):
                self.decision_context.update(selection_basis=selection.basis,
                                             reference=selection.reference, quote=selection.quote,
                                             source_matches=[match.model_dump() for match in selection.source_matches])
                return self._selected(state, answer, "unreviewed", reason) | dict(
                    source_matches=selection.source_matches)
        names = ", ".join(state["requirements"]["named_sources"])
        return self._unresolved(f"No attributable answer in the inspected material for {names}. {reason}")

    def _decide(self, state, reason="Model or time budget", *, blocked=False):
        """Prefer a current approval. A policy blocker cannot turn into a guess."""
        if not state.get("plan"):
            raise ValueError("Planning ended before required inputs or the task could be established.")
        if blocker := self._source_blocker(state):
            return self._unmet_requirement(blocker)
        for attempt in reversed(state["attempts"]):
            if self._verified(state, attempt["candidate"]):
                return self._selected(state, attempt["candidate"], "supported", reason)
        latest = state["attempts"][-1] if state["attempts"] else {}
        assessment = latest.get("assessment") or {}
        if assessment.get("semantic_status") == "ambiguous":
            gap = assessment.get("gaps") or assessment.get("contradictions") or "Unresolved task interpretations."
            return self._unresolved(gap + " " + reason, semantic_status="ambiguous")
        if self._pending_format_repair(state):
            last = state["format_rejections"][-1]
            if self._explicit_format_issue(state, last["candidate"]):
                return self._unresolved(last["issue"] + " " + reason, format_issue=last["issue"])
        if not self.force_best_answer:
            raise ValueError("No verified candidate within the investigation budget.")
        if blocked and (self._has_reading(state) or not allows_answer_without_reading(state.get("requirements") or {})):
            # A missing prerequisite cannot be supplied by a tool-free fallback.
            return self._unresolved(reason)
        if self._bind_sources(state):
            # Only Final has a reserved selection. Never use it to bypass
            # required computation or retry an invalid proposal.
            if (self.answer_mode == "final" and state.get("outcome") == "observed"
                    and not state["requirements"].get("program")):
                return self._finish_from_readings(state, reason)
            names = ", ".join(state["requirements"]["named_sources"])
            return self._unmet_requirement(f"Required sources lack an attributed proposal: {names}")
        if self.answer_mode == "review" and (state.get("requirements") or {}).get("named_sources"):
            # Related pages alone cannot make an inaccessible mandatory source optional.
            latest = state["attempts"][-1] if state["attempts"] else {}
            assessment = self._prior_review(state, latest["candidate"]) if latest else None
            missing = unmatched_sources(state["requirements"], latest.get("snapshot", {}).get("evidence", []),
                                        assessment or {})
            if missing:
                return self._unmet_requirement("Required source could not be verified: " + ", ".join(missing))
        permitted = self._required_program_answers(state)
        if permitted is not None and not permitted:
            return self._unmet_requirement("Required computation did not produce an audited whole-question result.")
        fallback = next((attempt["candidate"] for attempt in reversed(state["attempts"])
                         if permitted is None or attempt["candidate"] in permitted), "")
        self.decision_context = decision_input(
            state, reason, plans=self.plans[-1:] or [state.get("plan", {})], progress=self._progress(state),
            searches=self.toolbox.searches, calls_used=self.models.calls, call_limit=self.models.max_calls,
            **self._decision_history())
        if label := planning.execution_plan(state).get("count_label"):
            self.decision_context["count_label"] = label
        self._show("Decision", reason)
        answer = self._select_with_audit(state, fallback, permitted)
        return self._selected(state, answer, "best_effort", reason)

    def _decision_history(self):
        return dict(calculations=self.toolbox.calculations)

    def answer_assembler(self, state):
        """Package the selected value and exact supporting records without making a request."""
        if state["submission_status"] == "unresolved":
            return dict(verified=False, explanation=dict(verified=False, stopped=state["reason"],
                                                        gaps=state["reason"], evidence=[], assessment={}))
        assessment = self._prior_review(state, state["answer"]) or {}
        semantic_status = assessment.get("semantic_status") or (
            "supported" if assessment.get("sufficient") else "unsupported" if assessment else "unreviewed")
        verified = bool(state["submission_status"] == "supported" and assessment.get("sufficient")
                        and semantic_status == "supported")
        cited = set(assessment.get("supporting_evidence", []))
        support = next((a["snapshot"] for a in reversed(state["attempts"])
                        if a.get("snapshot") and a["candidate"] == state["answer"]
                        and assessment == a["assessment"]), {})
        observations = [item for item in support.get("evidence", []) if item["id"] in cited]
        explanation = dict(assessment=assessment, support=assessment.get("support", ""),
                           fact_checks=assessment.get("fact_checks", []), evidence=observations,
                           gaps=assessment.get("gaps", ""), contradictions=assessment.get("contradictions", ""),
                           concerns=assessment.get("concerns", []), verified=verified, stopped=state.get("reason", ""),
                           last_computed=next((a["candidate"] for a in reversed(state["attempts"])
                                               if a.get("computed") or a.get("measured")), None))
        if explanation["support"]:
            self._show("Evidence summary", explanation["support"])
        self._show("Answer assembler", state["submission_status"])
        return dict(verified=verified, explanation=explanation, semantic_status=semantic_status)
