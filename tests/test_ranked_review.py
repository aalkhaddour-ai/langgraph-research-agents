"""Offline checks for dispatch, objective validation and numeric ranking."""

import unittest
from unittest.mock import Mock

from gaia_agent.agents.contracts import Assessment
from gaia_agent.agents.planning import Method, Plan, ProofMethod
from tests.planning_fixture import configured_recording
from gaia_agent.agents.review import SearchSetup, assess, assess_ranked, review_candidate
from gaia_agent.memory.working_memory import WorkingMemory
from gaia_agent.prompts.shared import ANSWER_EVALUATOR, RANKED_REVIEW, SCRIPT_REVIEW


def run_snapshot(delegated=False):
    """Produce the two forms of execution evidence with identical measurements."""
    source = dict(id="e1", text="Amber to act. Routes east and west are open.", provenance={})
    comparisons = [dict(budget=b, choice="west", score=3 + b / 100, runner_up=0.1) for b in (3, 5, 9)]
    facts = dict(checks=dict(score_basis="net return to Amber per unit of risk", comparisons=comparisons))
    snapshot = dict(question="Which route should Amber take?", candidate="west", evidence=[source])
    code = "return choose(routes, actor)"
    if delegated:
        proof = dict(answer="west", code=code, facts=facts, inputs=["e1"])
        snapshot["evidence"].append(dict(id="e2", text="west", provenance=dict(computation=proof)))
    else:
        snapshot.update(code=code, facts=facts, references=["e1"])
    return snapshot


class RankedReviewTests(unittest.TestCase):
    def setUp(self):
        self.plan = dict(method=dict(ranked_search=True), evidence_need="content")
        self.setup = dict(state_matches=True, actor_matches=True, legal_choice=True,
                          scores_aligned=True, explanation="Both routes were scored for Amber.")
        self.model = Mock()
        self.model.structured.return_value = SearchSetup(**self.setup)

    def test_scoped_checklist_and_provenance(self):
        for delegated in (True, False):
            source = run_snapshot(delegated)
            verdict = assess(self.model, ANSWER_EVALUATOR, source, None, self.plan)
            self.assertTrue(verdict.sufficient)
            self.assertEqual(verdict.grade, "strong")
            self.assertTrue(verdict.concerns)
            self.assertEqual(verdict.supporting_evidence, ["e2", "e1"] if delegated else ["e1"])
            self.assertEqual(self.model.structured.call_args.args[1], RANKED_REVIEW)
            self.assertIs(self.model.structured.call_args.args[3], SearchSetup)

    def test_wrong_actor_invalid_state_illegal_action_or_wrong_direction(self):
        for key in ("state_matches", "actor_matches", "legal_choice", "scores_aligned"):
            self.model.structured.return_value = SearchSetup(**dict(self.setup, **{key: False}))
            verdict = assess_ranked(self.model, run_snapshot(), None, self.plan)
            self.assertFalse(verdict.sufficient)
            self.assertTrue(verdict.next_check)
            self.assertEqual(verdict.grade, "weak")

    def test_adapter_and_structured_basis_still_require_setup_validation(self):
        """Packaging does not decide the winning route or the score direction."""
        for delegated in (True, False):
            source = run_snapshot(delegated)
            proof = source["evidence"][-1]["provenance"]["computation"] if delegated else source
            checks = proof["facts"]["checks"]
            if delegated:
                proof["facts"]["checks"] = dict(checks=checks)
            else:
                checks["score_basis"] = dict(direction="maximize return", units="credits", zero="break even")
            for aligned in (True, False):
                self.model.structured.return_value = SearchSetup(**dict(self.setup, scores_aligned=aligned))
                verdict = assess_ranked(self.model, source, None, self.plan)
                self.assertEqual(verdict.sufficient, aligned)
            self.model.structured.reset_mock()
            checks["comparisons"][0].update(score=30, runner_up=25)
            self.assertFalse(assess_ranked(self.model, source, None, self.plan).sufficient)
            self.model.structured.assert_not_called()

    def test_no_cherry_picking_or_merging_incomplete_reports(self):
        source = run_snapshot()
        checks = source["facts"]["checks"]
        for malformed in (dict(checks=checks, **checks), dict(checks=dict(checks=checks)),
                          dict(checks=checks, comparisons=[]), dict(checks, score_basis={}),
                          dict(checks, score_basis={"units": " ", "zero": 0})):
            source["facts"]["checks"] = malformed
            verdict = assess_ranked(self.model, source, None, self.plan)
            self.assertFalse(verdict.sufficient)
            self.assertIn("score_basis", verdict.next_check)
        self.model.structured.assert_not_called()

    def test_reject_bad_scores_and_missing_evidence_before_setup_check(self):
        for change in (dict(budget=3), dict(choice="east"), dict(score=0.19),
                       dict(runner_up=3.0), dict(score=float("inf")), dict(score=True),
                       dict(runner_up=float("nan")), dict(runner_up=False), dict(score="3")):
            source = run_snapshot()
            source["facts"]["checks"]["comparisons"][1].update(change)
            verdict = assess_ranked(self.model, source, None, self.plan)
            self.assertFalse(verdict.sufficient)
            self.assertEqual(verdict.objection, "comparison")
        for delegated in (True, False):
            source = run_snapshot(delegated)
            source["evidence"].pop(0)
            self.assertFalse(assess_ranked(self.model, source, None, self.plan).sufficient)
        self.model.structured.assert_not_called()

    def test_route_comparison_preserves_verdict_across_units(self):
        """Report net returns in whole units and subunits for both execution paths."""
        for delegated in (False, True):
            for best, second, accepted in (
                (0.30, 0.25, False), (30, 25, False),
                (0.30, 0.15, True), (30, 15, True),
                (0.01, -0.02, True), (1, -2, True),
                (0, -5, False), (-1, -5, False),
                (2**60 - 1, 2**59, False),
            ):
                with self.subTest(delegated=delegated, best=best, second=second):
                    source = run_snapshot(delegated)
                    proof = source["evidence"][-1]["provenance"]["computation"] if delegated else source
                    for row in proof["facts"]["checks"]["comparisons"]:
                        row.update(score=best, runner_up=second)
                    verdict = assess_ranked(self.model, source, None, self.plan)
                    self.assertEqual(verdict.sufficient, accepted)
                    self.assertEqual(verdict.grade, "strong" if accepted else "weak")

    def test_ordinary_facts_exact_programs_and_script_scope(self):
        accepted = Assessment(supporting_evidence=[], sufficient=True, support="source",
                              grade="strong", gaps="", concerns=[], contradictions="", confidence="high")
        self.model.structured.return_value = accepted
        snapshot = dict(question="Which route is open?", candidate="west", evidence=[])
        self.assertTrue(assess(self.model, ANSWER_EVALUATOR, snapshot, None, {}).sufficient)
        self.assertNotIn(SCRIPT_REVIEW, self.model.structured.call_args.args[1])
        self.assertNotIn("runner-up", self.model.structured.call_args.args[1])
        assess(self.model, ANSWER_EVALUATOR, snapshot, None, dict(derivation="script_output"))
        self.assertIn(SCRIPT_REVIEW, self.model.structured.call_args.args[1])
        snapshot.update(code="select(routes)", facts=dict(routes=["west"]))
        self.assertTrue(review_candidate(accepted, snapshot, None, dict(method={"ranked_search": False})).sufficient)
        self.assertFalse(review_candidate(accepted, snapshot, None, dict(method={"proof_required": True})).sufficient)

    def test_ablation_and_proof_requests_use_standard_review(self):
        task = dict(domains=["routing"], goal="Choose a route", terms=[], constraints=[], missing=[])
        for disabled, proof, ranked in [((), False, True), (("comparison",), False, False), ((), True, True)]:
            plan = Plan(understanding=task, derivation="formal_solver", approach="compute",
                        objective="Choose route", difficulty="medium", actions=4)
            toolbox = Mock(disabled_features=disabled)
            toolbox.models.available.return_value = False
            toolbox.models.structured.return_value = ProofMethod(
                inputs="routes", algorithm="search", validation="check", capabilities=[],
                ranked_search=True, proof_request="Prove optimality" if proof else None)
            question = "Which route?" + (" Prove optimality." if proof else "")
            state = dict(question=question, memory=WorkingMemory(), attempts=[], steps=0)
            saved = configured_recording(plan, state, toolbox)
            self.assertEqual(saved["method"]["ranked_search"], ranked)
            self.assertEqual(saved["method"]["proof_required"], proof)

    def test_outcome_guarantee_does_not_require_a_submitted_proof(self):
        question = "Which action guarantees a win? Return its code."
        task = dict(domains=["planning"], goal="Choose an action", terms=[], constraints=[], missing=[])
        for kind in ("literal", "word", "integer", "list", "text"):
            plan = Plan(understanding=task, derivation="formal_solver", approach="compute",
                        objective="Choose action", difficulty="medium", actions=4, output_format={"kind": kind})
            toolbox = Mock(disabled_features=())
            toolbox.models.available.return_value = False
            toolbox.models.structured.return_value = ProofMethod(
                inputs="states", algorithm="search", validation="check", capabilities=[],
                ranked_search=False, solver_command="optimizer", proof_request="guarantees a win")
            state = dict(question=question, memory=WorkingMemory(), attempts=[], steps=0)
            saved = configured_recording(plan, state, toolbox)
            schema = toolbox.models.structured.call_args.args[3]
            self.assertIs(schema, ProofMethod if kind == "text" else Method)
            self.assertNotIn("proof_required", schema.model_json_schema()["properties"])
            self.assertTrue(saved["method"]["ranked_search"])
            self.assertFalse(saved["method"]["proof_required"])
