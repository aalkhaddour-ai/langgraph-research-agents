"""Both directors enforce the same task-specific checks and preserve independent snapshots."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from gaia_agent.agents import review
from gaia_agent.agents.code.controller import CodeAgentController
from gaia_agent.agents.code.state import Output, Program
from gaia_agent.agents.llm.controller import LLMAgentController
from gaia_agent.agents.planning import execution_plan, record_plan
from gaia_agent.memory.working_memory import WorkingMemory
from tests.test_planning_revisions import task_plan


def task(question, answer="A"):
    state = dict(question=question, attempts=[], steps=1, memory=WorkingMemory(), attachment=None, attachments=[],
                 decision=SimpleNamespace(text=answer, action="finish"), output=Output(answer=answer))
    state.update(record_plan(task_plan(goal="Select from the answer options"), state, []))
    return state


def verdict(**values):
    def respond(role, instructions, payload, schema):
        data = dict(supporting_evidence=[row["id"] for row in payload["evidence"]],
                    sufficient=True, support="The original source supports this answer.",
                    confidence="high", gaps="", concerns=[], contradictions="", grade="proven")
        return schema(**(data | values))
    return respond


class IndependentReview(unittest.TestCase):
    def evaluate(self, agent, state, **values):
        models = Mock()
        models.structured.side_effect = verdict(**values)
        controller = agent(models, Mock(page=None))
        if isinstance(controller, CodeAgentController):
            self.addCleanup(controller.workspace.close)
        update = controller.answer_evaluator(state)
        state.update(update)
        self.last = models.structured.call_args.args[2]
        return update["attempts"][-1]["assessment"]

    def test_implicit_arithmetic_and_comparison_have_distinct_requirements(self):
        for question, arithmetic in (("How much revenue remains less fees?", True),
                                     ("What is nine divided by three?", True),
                                     ("How many items weigh less than ten grams?", False),
                                     ("Which page mentions less traffic?", False)):
            with self.subTest(question=question):
                self.assertEqual(task(question)["requirements"]["arithmetic"], arithmetic)

    def test_explicit_search_requires_an_inspected_and_cited_search_result(self):
        for agent in (LLMAgentController, CodeAgentController):
            with self.subTest(agent=agent):
                state = task("Use web search to find the registry. Which region is first?")
                self.assertFalse(self.evaluate(agent, state)["sufficient"])
                state["memory"].add("retrieve_webpage", "A", urls=["https://example.org/region"])
                self.assertFalse(self.evaluate(agent, state)["sufficient"])
                state["memory"].add("retrieve_webpage", "Region A", urls=["https://example.org/index"],
                                    provenance={"discovered_by": "web_search"})
                self.assertFalse(self.evaluate(agent, state, supporting_evidence=["e1"])["sufficient"])
                self.assertTrue(self.evaluate(agent, state)["sufficient"])
                self.assertIn("sources", self.last["checks"])

    def test_guarantee_does_not_require_a_written_proof(self):
        for agent in (LLMAgentController, CodeAgentController):
            with self.subTest(agent=agent):
                state = task("Which action guarantees success? Return only its code.")
                state["memory"].add("read_document", "A succeeds for every legal reply.")
                result = self.evaluate(agent, state, property_established=True, property_basis="All replies succeed.")
                self.assertTrue(result["sufficient"], result)
                self.assertIn("guarantee", self.last["checks"])
                self.assertNotIn("proof", self.last["checks"])

    def test_a_leading_score_with_a_counterexample_fails_in_both_agents(self):
        for agent in (LLMAgentController, CodeAgentController):
            with self.subTest(agent=agent):
                state = task("Which action guarantees success? Return only its code.")
                state["memory"].add("read_document", "A has the highest score. Reply 4 still leads to a draw.")
                result = self.evaluate(agent, state, property_established=False, property_basis="Reply 4 draws.")
                self.assertFalse(result["sufficient"])
                self.assertIn("draws", result["gaps"])

    def test_written_proof_must_be_present_in_the_answer(self):
        proof = "All legal replies end immediately in success."
        for answer, submitted, valid in (("A", proof, False), ("A", "", False), ("A. " + proof, proof, True)):
            with self.subTest(answer=answer, submitted=submitted):
                state = task("Choose a guaranteed success and provide a proof.", answer)
                state["memory"].add("read_document", "A. " + proof)
                result = self.evaluate(LLMAgentController, state, property_established=True, property_basis=proof,
                                       submitted_proof=submitted)
                self.assertEqual(result["sufficient"], valid, result)

    def test_previous_verdict_and_superseded_data_are_hidden(self):
        state = task("Which action succeeds?")
        source = state["memory"].add("read_document", "Outdated entry")
        self.evaluate(LLMAgentController, state, sufficient=False, gaps="Private old verdict")
        old_snapshot = state["attempts"][0]["snapshot"]
        new = state["memory"].add_observation("read_document", "A succeeds.", supersedes=source.id)
        self.evaluate(LLMAgentController, state)
        self.assertNotIn("Private old verdict", str(self.last))
        self.assertNotIn("Outdated", str(self.last))
        self.assertEqual(old_snapshot["shown"], [source.id])
        snap = state["attempts"][-1]["snapshot"]
        self.assertEqual(snap["shown"], [new.id])
        self.assertEqual(snap["cited"], [new.id])
        self.assertEqual(snap["available"], {new.id: new.revision})

    def test_failed_attempt_does_not_invalidate_review_but_new_support_does(self):
        state = task("Which action succeeds?")
        state["memory"].add("read_document", "A succeeds.")
        result = self.evaluate(LLMAgentController, state)
        state["memory"].record_event("web_search", status="failure", failure=dict(code="timeout"))
        self.assertEqual(review.prior_review(state, "A"), result)
        state["memory"].add("read_file", "Additional support.")
        self.assertIsNone(review.prior_review(state, "A"))

    def test_changed_contract_invalidates_and_does_not_rewrite_old_assessment(self):
        state = task("Which action succeeds?")
        state["memory"].add("read_document", "A succeeds.")
        self.evaluate(LLMAgentController, state)
        state["plan"]["output_contract"]["kind"] = "count"
        self.assertIsNone(review.prior_review(state, "A"))
        frozen = state["attempts"][-1]["snapshot"]["output_contract"]
        self.assertNotEqual(frozen.get("kind"), "count")

    def test_mandatory_source_requires_citing_the_original(self):
        state = task("Using https://example.org/report, find the winning option.")
        state["memory"].add("retrieve_webpage", "A succeeds.", urls=["https://example.org/report"])
        other = state["memory"].add("read_file", "A succeeds.")
        result = self.evaluate(LLMAgentController, state, supporting_evidence=[other.id])
        self.assertFalse(result["sufficient"])
        self.assertIn("https://example.org/report", result["gaps"])

    def test_incomplete_coverage_cannot_justify_an_inventory(self):
        state = task("How many records are eligible?", "3")
        state["memory"].add_observation("read_document", "First page. Three qualify.", coverage={"complete": False})
        result = self.evaluate(LLMAgentController, state)
        self.assertFalse(result["sufficient"])
        self.assertEqual(result["objection"], "coverage")

    def computed(self, *, approved=True, bound=True):
        state = task("Use Python to select the lowest cost.")
        row = state["memory"].add("read_document", "A: 4, B: 12")
        state.update(program=Program(objective="minimum", packages=[], code="recorded source"),
                     output=Output(answer="A", facts=dict(prices=[4, 12]), evidence=[row.id]),
                     bound_inputs=dict(observations=[dict(id=row.id, revision=1)] if bound else [], files={}))
        snapshot = review.make_snapshot(state, "A", program=state["program"], output=state["output"],
                                        inputs=state["bound_inputs"], audit=dict(approved=approved,
                                        explanation="Independent audit note"))
        models = Mock()
        models.structured.side_effect = verdict()
        assessment = review.assess(models, "Check.", snapshot, None, execution_plan(state))
        state["attempts"].append(review.answer_attempt(state, snapshot, assessment))
        self.last = models.structured.call_args.args[2]
        return state, assessment

    def test_program_version_and_inputs_are_bound_to_the_attempt(self):
        for changed in ("code", "facts", "inputs"):
            with self.subTest(changed=changed):
                state, assessment = self.computed()
                self.assertTrue(assessment.sufficient, assessment)
                self.assertIsNotNone(review.prior_review(state, "A"))
                if changed == "code":
                    state["program"].code = "updated source"
                elif changed == "facts":
                    state["output"].facts["prices"].append(24)
                else:
                    state["bound_inputs"]["observations"].clear()
                self.assertIsNone(review.prior_review(state, "A"))

    def test_program_audit_verdict_and_receipts_are_host_only(self):
        state, assessment = self.computed()
        self.assertNotIn("Independent audit note", str(self.last))
        self.assertNotIn("bound_inputs", self.last)
        self.assertIn("Independent audit note", str(state["attempts"][-1]["snapshot"]["audit"]))
        self.assertTrue(assessment.sufficient)

    def test_program_with_rejected_audit_cannot_pass(self):
        _, assessment = self.computed(approved=False)
        self.assertFalse(assessment.sufficient)
        self.assertIn("approved", assessment.gaps)

    def test_program_citing_an_unbound_reference_cannot_pass(self):
        _, assessment = self.computed(bound=False)
        self.assertFalse(assessment.sufficient)
        self.assertEqual(assessment.objection, "attribution")

    def test_equal_source_total_from_wrong_inputs_fails_with_either_method(self):
        for method in ("calculator", "program"):
            for terms, supported in ((["2", "2", "5"], True), (["3", "1", "5"], False), (["4", "5"], False)):
                with self.subTest(method=method, terms=terms):
                    state = task("Sum the measured amounts.", "9")
                    doc = state["memory"].add("read_document", "Amounts: 2, 2, 5")
                    if method == "calculator":
                        state["memory"].add("calculate", "9", provenance=dict(
                            scope="calculation", expression="+".join(terms)))
                    else:
                        receipt = dict(code="recorded sum", inputs=[doc.id], answer="9",
                                       bound_inputs=dict(observations=[dict(id=doc.id, revision=1)]),
                                       facts=dict(source_terms=terms), audit=dict(approved=True))
                        state["memory"].add("execute_python", "9",
                                            provenance=dict(scope="computation", computation=receipt))
                    result = self.evaluate(LLMAgentController, state, source_terms=["2", "5", "2"],
                                           operands_verified=True, calculation_verified=True)
                    self.assertEqual(result["sufficient"], supported, result)
                    self.assertNotIn("expression", self.last["evidence"][-1]["provenance"])
                    self.assertNotIn("source_terms", str(self.last["evidence"]))

    def test_calculation_requires_independent_inputs_and_recomputation_for_givens(self):
        for inputs, calculation in ((True, True), (False, True), (True, False)):
            with self.subTest(inputs=inputs, calculation=calculation):
                state = task("Multiply 3 by 8.", "24")
                result = self.evaluate(LLMAgentController, state, operands_verified=inputs,
                                       calculation_verified=calculation)
                self.assertEqual(result["sufficient"], inputs and calculation, result)

    def test_unrelated_intermediate_calculation_cannot_change_a_direct_lookup(self):
        state = task("What color is the label?", "red")
        state["memory"].add("calculate", "5", provenance=dict(scope="calculation", expression="3+2"))
        doc = state["memory"].add("read_document", "Label color is red.")
        result = self.evaluate(LLMAgentController, state, supporting_evidence=[doc.id])
        self.assertTrue(result["sufficient"], result)
        self.assertNotIn("arithmetic", self.last["checks"])

    def test_ranked_search_does_not_replace_guarantees_or_stability(self):
        for agent in (LLMAgentController, CodeAgentController):
            for aligned, trials, drawn in ((True, 3, False), (False, 3, False), (True, 1, False), (True, 3, True)):
                with self.subTest(agent=agent, aligned=aligned, trials=trials, drawn=drawn):
                    state = task("Which action guarantees a win? Return its code.")
                    doc = state["memory"].add("read_document", "Legal replies are 1, 2 and 3.")
                    report = dict(score_basis="Returns to the acting player. Higher is better.",
                                  comparisons=[dict(budget=n, choice="A", score=3, runner_up=1)
                                               for n in range(1, trials + 1)])
                    result = "draw" if drawn else "win"
                    proof = dict(answer="A", inputs=[doc.id], audit=dict(approved=True),
                                 bound_inputs=dict(observations=[dict(id=doc.id, revision=1)]),
                                 facts=dict(checks=report, replies=["win", "win", result]), code="recorded scan")
                    state["memory"].add("execute_python", "A", provenance=dict(scope="computation", computation=proof))
                    setup = dict(state_matches=True, actor_matches=True, legal_choice=True, scores_aligned=aligned,
                                 explanation="Scores use the indicated perspective.")
                    assessment = self.evaluate(agent, state, ranking_setup=setup, property_established=not drawn,
                                               property_basis="Outcome against reply 3: " + result)
                    self.assertEqual(assessment["sufficient"], aligned and trials == 3 and not drawn, assessment)

    def test_changed_evidence_rechecks_the_same_property_and_output_contract(self):
        for agent in (LLMAgentController, CodeAgentController):
            with self.subTest(agent=agent):
                state = task("Which action guarantees a win? Return its code.")
                source = state["memory"].add("read_document", "Reply 2 may force a draw.")
                first = self.evaluate(agent, state, property_established=False, property_basis="Draw possible.")
                state["memory"].add_observation("read_document", "A wins against all replies.", supersedes=source.id)
                second = self.evaluate(agent, state, property_established=True, property_basis="All replies checked.")
                self.assertFalse(first["sufficient"])
                self.assertTrue(second["sufficient"])
                old, new = (attempt["snapshot"] for attempt in state["attempts"])
                self.assertEqual(old["output_contract"], new["output_contract"])
                self.assertEqual(old["checks"], new["checks"])
                self.assertNotEqual(old["available"], new["available"])

    def test_large_execution_manifest_cannot_hide_a_ranked_comparison(self):
        from gaia_agent.memory.settings import ContextConfig

        for trials in (1, 3):
            with self.subTest(trials=trials):
                state = task("Which route offers the best outcome?")
                memory = state["memory"] = WorkingMemory(context=ContextConfig(default_tokens=800))
                source = memory.add("read_document", "Both routes are open.")
                report = dict(score_basis="Higher is better.",
                              comparisons=[dict(budget=n, choice="A", score=3, runner_up=1)
                                           for n in range(1, trials + 1)])
                proof = dict(answer="A", inputs=[source.id], code="recorded comparison", audit=dict(approved=True),
                             facts=dict(checks=report), bound_inputs=dict(
                                 observations=[dict(id=source.id, revision=1)], private="oversized manifest " * 2000))
                step = memory.add("execute_python", "A", provenance=dict(scope="computation", computation=proof))
                memory.add("read_document", "Large unrelated finding. " * 1000)
                snap = review.make_snapshot(state, "A")
                self.assertIn("ranking", snap["checks"])
                self.assertEqual(snap["shown"], [source.id, step.id])
                self.assertEqual(snap["bound_inputs"], proof["bound_inputs"])
                models = Mock()
                models.structured.return_value = review.SearchSetup(
                    state_matches=True, actor_matches=True, legal_choice=True,
                    scores_aligned=True, explanation="Both routes use a common scale.")
                assessment = review.assess(models, "", snap, None, execution_plan(state))
                self.assertEqual(assessment.sufficient, trials == 3)
                if trials == 1:
                    models.structured.assert_not_called()
                else:
                    self.assertNotIn("oversized manifest", str(models.structured.call_args.args[2]))

    def test_oversized_material_facts_cannot_be_approved_as_a_plain_lookup(self):
        from gaia_agent.memory.settings import ContextConfig

        state = task("Which route offers the best outcome?")
        memory = state["memory"] = WorkingMemory(context=ContextConfig(default_tokens=400))
        proof = dict(answer="A", code="recorded source", audit=dict(approved=True), inputs=[],
                     facts=dict(data="large facts " * 1000))
        result = memory.add("execute_python", "A", provenance=dict(scope="computation", computation=proof))
        snap = review.make_snapshot(state, "A")
        self.assertIn("program", snap["checks"])
        self.assertEqual(snap["shown"], [])
        models = Mock()
        assessment = review.assess(models, "", snap, None, execution_plan(state))
        self.assertFalse(assessment.sufficient)
        self.assertIn(result.id, assessment.gaps)
        models.structured.assert_not_called()

    def test_direct_review_only_sees_current_audited_subgoals_as_supporting_work(self):
        state = task("Which service is fastest?")
        state["plan"]["subgoals"] = [dict(id="duration", target="Measure journey time")]
        memory = state["memory"]
        for target, approved, refs in (("Measure journey time", True, []), ("Other job", True, []),
                                       ("Measure journey time", False, []), ("Measure journey time", True, ["e9"])):
            proof = dict(answer="A", inputs=refs, audit=dict(approved=approved), code="duration()",
                         assignment=dict(scope="subgoal", subgoal_id="duration", target=target))
            memory.add("execute_python", "A", subgoal_id="duration",
                       provenance=dict(scope="computation", computation=proof))
        snapshot = review.make_snapshot(state, "A")
        self.assertEqual(snapshot["shown"], ["e1"])
        self.assertNotIn("program", snapshot["checks"])
        self.assertEqual(snapshot["evidence"][0]["provenance"]["scope"], "prerequisite")
        self.assertNotIn("audit", snapshot)

    def test_only_audited_active_program_dependencies_reach_both_reviewers(self):
        from tests.test_planning_revisions import subgoal

        for delegated in (True, False):
            with self.subTest(delegated=delegated):
                state = task("Use Python to select a route.")
                state.update(record_plan(task_plan(goals=[subgoal("length"), subgoal("weather")]), state, []))
                memory = state["memory"]
                for goal in ("length", "weather"):
                    data = dict(answer="A", inputs=[], facts=dict(shortest="A"), code="compare lengths",
                                bound_inputs=dict(private="sensitive"), audit=dict(approved=True))
                    memory.add_observation("execute_python", "A", subgoal_id=goal, provenance=dict(
                        scope="computation", computation=data, assignment=dict(scope="subgoal", subgoal_id=goal)))
                audit = dict(approved=True)
                facts = dict(chosen="A")
                manifest = dict(observations=[dict(id="e1", revision=1)])
                if delegated:
                    proof = dict(answer="A", inputs=["e1"], code="choose route", facts=facts,
                                 bound_inputs=manifest, audit=audit)
                    memory.add("execute_python", "A", provenance=dict(scope="computation", computation=proof))
                    kwargs = {}
                else:
                    kwargs = dict(program=Program(objective="select", packages=[], code="choose route"),
                                  output=Output(answer="A", evidence=["e1"], facts=facts), inputs=manifest, audit=audit)
                    state.update(program=kwargs["program"], output=kwargs["output"], bound_inputs=manifest)
                snapshot = review.make_snapshot(state, "A", **kwargs)
                self.assertEqual(snapshot["shown"], ["e1", "e3"] if delegated else ["e1"])
                self.assertEqual(snapshot["evidence"][0]["provenance"]["scope"], "prerequisite")
                models = Mock()
                models.structured.side_effect = verdict()
                assessment = review.assess(models, "", snapshot, None, execution_plan(state))
                self.assertTrue(assessment.sufficient, assessment)
                self.assertNotIn("sensitive", str(models.structured.call_args.args[2]))
                state["attempts"].append(review.answer_attempt(state, snapshot, assessment))
                self.assertIsNotNone(review.prior_review(state, "A"))
                state["plan"]["subgoals"] = []
                self.assertIsNone(review.prior_review(state, "A"))
                new = review.make_snapshot(state, "A", **kwargs)
                self.assertEqual(new["unavailable_inputs"], ["e1"])
                self.assertFalse(review.assess(models, "", new, None, execution_plan(state)).sufficient)
