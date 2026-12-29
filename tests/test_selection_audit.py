"""The host can compare two independent itemizations without citing generated labels."""

import unittest
from unittest.mock import Mock

from gaia_agent.agents.review import SelectionAudit, assess, repeated_objection


class SelectionAuditTests(unittest.TestCase):
    def setUp(self):
        self.plan = dict(selection_inputs=["ash", "oak", "copper"], selection_rule="Is it a tree?",
                         output_format=dict(kind="list"), sort_order="alphabetical", evidence_need="givens")
        self.snapshot = dict(question="List the trees from ash, oak, copper.", candidate="ash, oak",
                             code="program", facts={}, references=[], evidence=[])
        self.rows = [dict(item=item, included=i < 2, basis="program labels")
                     for i, item in enumerate(self.plan["selection_inputs"])]
        self.snapshot["facts"]["classifications"] = self.rows
        self.models = Mock()
        self.models.structured.return_value = SelectionAudit(
            classifications=[dict(row, basis="independent judgment") for row in self.rows],
            derived_answer="oak, ash", gaps="", supporting_evidence=[])

    def evaluate(self):
        return assess(self.models, "generic", self.snapshot, None, self.plan)

    def test_blind_agreement(self):
        for delegated in (False, True):
            if delegated:
                result = dict(code=self.snapshot.pop("code"), inputs=[], facts=self.snapshot.pop("facts"),
                              answer=self.snapshot["candidate"])
                self.snapshot["evidence"].append(dict(id="e1", tool="execute_python", text=result["answer"],
                    provenance=dict(computation=result, scope="computation")))
            review = self.evaluate()
            self.assertTrue(review.sufficient)
            self.assertEqual(review.grade, "strong")
            self.assertEqual(review.supporting_evidence, [])
            context = self.models.structured.call_args.args[2]
            self.assertFalse({"candidate", "code", "facts", "references"} & context.keys())
            self.assertEqual(context["evidence"], [])
            self.assertEqual(context["items"], self.plan["selection_inputs"])

    def test_eligibility_disagreement_and_incomplete_audit(self):
        self.rows[-1]["included"] = True
        result = self.evaluate()
        self.assertFalse(result.sufficient)
        self.assertEqual(result.objection, "conflict")
        self.assertIn("copper", result.next_check)
        self.rows.pop()
        self.assertEqual(self.evaluate().objection, "coverage")

    def test_structured_evidence_can_establish_coverage_without_priming_the_audit(self):
        for data in ({"attributes": ["bark", "leaves"]}, ["bark", "leaves"]):
            self.rows[0]["basis"] = data
            self.assertTrue(self.evaluate().sufficient)
            self.assertIs(self.rows[0]["basis"], data)
            self.assertNotIn("bark", str(self.models.structured.call_args.args[2]))
        for invalid in ({}, [], None, "", False):
            self.rows[0]["basis"] = invalid
            self.assertEqual(self.evaluate().objection, "coverage")

    def test_no_transfer_to_unsubstantiated_answer(self):
        self.snapshot["candidate"] = "ash"
        self.assertFalse(self.evaluate().sufficient)
        self.snapshot["candidate"] = "unlisted"
        self.models.structured.return_value.derived_answer = "unlisted"
        self.assertFalse(self.evaluate().sufficient)
        self.snapshot["candidate"] = "ash, oak"
        self.models.structured.return_value.derived_answer = "ash, oak"
        self.plan["evidence_need"] = "content"
        self.assertFalse(self.evaluate().sufficient)
        self.plan["evidence_need"] = "givens"
        self.models.structured.return_value.gaps = "One item ambiguous."
        self.assertFalse(self.evaluate().sufficient)

    def test_rewrites_are_not_independent_evidence(self):
        attempt = dict(source_ids=["e1"], evidence_ids=["e1", "e2"], candidate="oak",
                       assessment=dict(sufficient=False, objection="conflict", gaps="Missing"))
        rewrite = dict(attempt, evidence_ids=["e1", "e2", "e3"],
                       assessment=dict(sufficient=False, objection="conflict", gaps="Disputed"))
        self.assertTrue(repeated_objection(rewrite, [attempt]))
        rewrite["source_ids"] = ["e1", "e4"]
        self.assertFalse(repeated_objection(rewrite, [attempt]))
