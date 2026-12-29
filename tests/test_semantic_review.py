"""Ground independent reviews in the scoped question, including competing readings."""

import unittest
from unittest.mock import Mock

from openai.lib._pydantic import to_strict_json_schema

from gaia_agent.agents import review
from gaia_agent.agents.contracts import Assessment
from gaia_agent.agents.review.obligations import semantic_schema
from gaia_agent.memory.working_memory import WorkingMemory
from gaia_agent.prompts.shared import ANSWER_EVALUATOR
from tests.test_ranked_review import run_snapshot


QUESTION = "Which route serves the first stop?"
SNAPSHOT = dict(question=QUESTION, candidate="Blue", evidence=[
    dict(id="e1", text="Blue serves the entrance and the first scheduled stop.", provenance={})])


def reason(**changes):
    return dict(requirement="Identify the route at the first stop.", disposition="supports",
                origin="explicit", references=["first stop"], justification="The task asks for that stop.",
                impact="The route is Blue there.") | changes


def verdict(**changes):
    data = dict(supporting_evidence=["e1"], support="The timetable gives Blue.", concerns=[],
                semantic_status="supported", sufficient=True, confidence="high", grade="strong",
                grounds=[reason()], interpretations=[], gaps="", contradictions="", derived_answer="Blue",
                fact_checks=[dict(fact="Blue serves the entrance.", basis="evidence", references=["e1"])])
    return Assessment(**(data | changes))


def readings(other="Green", preferred=False):
    return [dict(reading="Entrance", answer="Blue", preferred=preferred,
                 justification="The question refers to the entrance in the supplied stop list."),
            dict(reading="First scheduled stop", answer=other, preferred=False,
                 justification="The timetable gives scheduled order.")]


class SemanticReview(unittest.TestCase):
    def check(self, **changes):
        return review.review_candidate(verdict(**changes), SNAPSHOT, None, {})

    def test_strict_provider_contract_and_historical_reviews(self):
        for schema in (Assessment, review.SearchSetup, review.GridSetup, review.SelectionAudit,
                       review.CountAudit, semantic_schema(Assessment.for_evidence(["e1"]), {"ranking": True})):
            with self.subTest(schema=schema.__name__):
                strict = to_strict_json_schema(schema)
                self.assertTrue({"grounds", "interpretations", "semantic_status", "next_check"}
                                <= set(strict["required"]))
                self.assertEqual(strict["properties"]["grounds"]["type"], "array")
                self.assertNotIn("default", strict["properties"]["grounds"])
                self.assertEqual(set(strict["properties"]["semantic_status"]["enum"]),
                                 {"supported", "unsupported", "ambiguous", "contradicted"})
                self.assertEqual(set(strict["$defs"]["ReviewGround"]["required"]),
                                 {"requirement", "disposition", "origin", "justification", "impact", "references"})
        old = verdict().model_dump(exclude={"grounds", "interpretations", "semantic_status"})
        accepted = review.review_candidate(Assessment(**old), SNAPSHOT, None, {})
        self.assertEqual(accepted.semantic_status, "supported")
        self.assertEqual(accepted.model_copy(update={"sufficient": False}).semantic_status, "unsupported")
        for raw in (dict(old, semantic_status="supported"), dict(old, grounds=[])):
            self.assertFalse(review.review_candidate(Assessment(**raw), SNAPSHOT, None, {}).sufficient)
        legacy = review.CountAudit(classifications=[], supporting_evidence=[], gaps="")
        replay = review.CountAudit.model_validate(legacy.model_dump())
        self.assertNotIn("semantic_status", replay.verdict_fields())

    def test_both_verdicts_need_an_attributable_material_basis(self):
        for sufficient in (False, True):
            disposition = "supports" if sufficient else "blocks"
            for bad in (dict(origin="preference"), dict(references=["All bus timetables are required."]),
                        dict(origin="evidence", references=["e9"]), dict(origin="logical", impact="  ")):
                with self.subTest(sufficient=sufficient, bad=bad):
                    checked = self.check(grounds=[reason(disposition=disposition, **bad)],
                                         sufficient=sufficient, semantic_status="supported" if sufficient else "unsupported")
                    self.assertFalse(checked.sufficient)
                    self.assertEqual(checked.semantic_status, "unsupported")
                    self.assertIn("Invalid review basis", checked.gaps)
        self.assertTrue(self.check(grounds=[reason(), reason(origin="preference", disposition="qualifies",
                                                              references=[])]).sufficient)

    def test_only_delegated_task_readings_can_supply_a_quoted_rule(self):
        row = dict(id="e1", text="Use the local route.", provenance={})
        for designated in (False, True):
            if designated:
                row["provenance"]["task_instruction_source"] = "file-a"
            raw = verdict(grounds=[reason(references=["e1", "Use the local route."])])
            checked = review.review_candidate(raw, dict(SNAPSHOT, evidence=[row]), None, {})
            self.assertEqual(checked.sufficient, designated)

    def test_resolved_and_unresolved_interpretations(self):
        self.assertTrue(self.check(interpretations=readings("Blue")).sufficient)
        for supplied in (True, False):
            changes = dict(interpretations=readings())
            if supplied:
                changes.update(semantic_status="ambiguous", sufficient=False, contradictions="The orders differ.",
                               grounds=[reason(disposition="blocks", origin="interpretation")])
            disputed = self.check(**changes)
            self.assertFalse(disputed.sufficient)
            self.assertEqual(disputed.semantic_status, "ambiguous")
            self.assertIn("Entrance", disputed.next_check)
            self.assertIn("scheduled stop", disputed.next_check)
        preferred = readings(preferred=True)
        self.assertFalse(self.check(interpretations=preferred).sufficient)
        qualified = self.check(interpretations=preferred, grounds=[reason(origin="interpretation")])
        self.assertTrue(qualified.sufficient)
        self.assertIn("Entrance", qualified.concerns[-1])

    def test_grounded_conflict_cannot_approve_an_answer(self):
        rejection = reason(disposition="blocks", origin="evidence", references=["e1"],
                           impact="The schedule places the proposed route at another stop.")
        rejected = self.check(grounds=[rejection], semantic_status="contradicted")
        self.assertFalse(rejected.sufficient)
        self.assertEqual(rejected.semantic_status, "contradicted")
        self.assertIn("another stop", rejected.contradictions)
        self.assertEqual(self.check(grade="weak").semantic_status, "unsupported")

    def test_one_optional_repair_cannot_turn_a_preference_into_a_rule(self):
        models = Mock()
        invalid = verdict(sufficient=False, semantic_status="unsupported", gaps="Extra proof required.",
                          grounds=[reason(origin="preference", disposition="blocks")])
        models.structured.side_effect = [invalid, verdict()]
        checked = review.assess(models, ANSWER_EVALUATOR, SNAPSHOT, None, {})
        self.assertTrue(checked.sufficient)
        self.assertEqual(models.structured.call_count, 2)
        self.assertNotIn("Extra proof required.", str(models.structured.call_args))
        models.structured.side_effect = [invalid]
        models.available.return_value = False
        self.assertFalse(review.assess(models, ANSWER_EVALUATOR, SNAPSHOT, None, {}).sufficient)

    def test_blind_specialists_cannot_bypass_grounding_or_add_another_required_call(self):
        labels = [dict(item="radish", included=True, basis="A root vegetable.")]
        data = dict(question="How many root vegetables are in [radish]?", candidate="1", evidence=[],
                    code="sum(flags)", facts=dict(classifications=labels), references=[])
        for valid in (True, False):
            with self.subTest(valid=valid):
                origin = "explicit" if valid else "preference"
                models = Mock()
                models.structured.return_value = review.CountAudit(
                    classifications=labels, supporting_evidence=[], gaps="", semantic_status="supported",
                    grounds=[reason(requirement="Classify the item.", references=["root vegetables"],
                                    justification="The task counts roots.", origin=origin,
                                    impact="Radish contributes one.")])
                selection = review.assess(models, "", data, None, dict(selection_inputs=["radish"],
                                          answer_type="count", evidence_need="givens"))
                self.assertEqual(selection.sufficient, valid)
                self.assertNotIn("candidate", models.structured.call_args.args[2])
                models.structured.assert_called_once()

                models.reset_mock()
                models.structured.return_value = review.SearchSetup(
                    actor_matches=True, legal_choice=True, scores_aligned=True, state_matches=True,
                    explanation="Both routes use Amber's scores.", semantic_status="supported",
                    grounds=[reason(requirement="Compare routes for Amber.", references=["Amber"],
                                    justification="The route is requested for Amber.", origin=origin,
                                    impact="West ranks first for that actor.")])
                ranking = review.assess_ranked(models, run_snapshot(), None,
                                               dict(method=dict(ranked_search=True), evidence_need="content"))
                self.assertEqual(ranking.sufficient, valid)
                models.structured.assert_called_once()

    def test_format_and_semantic_status_are_independent(self):
        state = dict(question="Return an integer.", plan=dict(output_contract=dict(kind="integer")),
                     memory=WorkingMemory(), steps=1)
        for candidate, valid in (("twelve", False), ("12", True)):
            snap = review.make_snapshot(state, candidate)
            attempt = review.answer_attempt(state, snap, verdict())
            self.assertEqual(attempt["format_status"], "valid" if valid else "invalid")
            self.assertEqual("format_issue" in attempt, not valid)
            self.assertEqual(attempt["assessment"]["semantic_status"], "supported")
