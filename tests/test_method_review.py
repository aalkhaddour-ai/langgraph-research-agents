"""A reviewer can reject a derivation. Approval still requires an actual result."""

import unittest

from gaia_agent.agents.contracts import Assessment
from gaia_agent.agents.review import checked_review


class MethodReviewTests(unittest.TestCase):
    """Exercise shared computations and directly executed programs offline."""

    def setUp(self):
        self.input = dict(id="e1", text="4, 6", provenance={})
        self.result = dict(code="return sum(values)", facts={"values": [4, 6]},
                           inputs=["e1"], answer="10")
        self.run = dict(id="e2", provenance={"scope": "computation", "computation": self.result})
        self.snapshot = dict(evidence=[self.input, self.run], candidate="10")

    def check(self, *ids, required=True, approved=True, need="content", **options):
        review = Assessment(supporting_evidence=list(ids), sufficient=approved,
                            support="", concerns=[], gaps="", contradictions="", confidence="high")
        return checked_review(review, self.snapshot, None, "Total?", self.snapshot["candidate"],
                              method_required=required, evidence_need=need, **options)

    def test_only_cited_proof_can_support_a_required_method(self):
        self.assertTrue(self.check("e1", required=False).sufficient)
        self.assertFalse(self.check("e1").sufficient)
        self.assertTrue(self.check("e2").sufficient)
        self.assertFalse(self.check("e1", "e2", approved=False).sufficient)
        self.assertFalse(self.check("e2", "e3").sufficient)

    def test_incomplete_or_failed_run_is_insufficient(self):
        diagnostics = {"matched_cells": 2, "solver_launch_requested": "/bin/some_tool"}
        for field, value in (("answer", "12"), ("code", " "), ("facts", {}), ("facts", "ok"),
                             ("facts", diagnostics),
                             ("inputs", None), ("inputs", ["e2"]), ("inputs", ["e1", "e3"]),
                             ("error", "failed"), ("provisional", True)):
            with self.subTest(field=field, value=value):
                self.run["provenance"]["computation"] = {**self.result, field: value}
                self.assertFalse(self.check("e1", "e2").sufficient)
        self.run["provenance"]["computation"] = self.result
        self.run["failed"] = True
        self.assertFalse(self.check("e1", "e2").sufficient)

    def test_method_needs_real_inputs_even_if_another_observation_is_cited(self):
        self.snapshot["evidence"].append(dict(id="e3", text="4, 6", provenance={}))
        for scope in ("receipt", "catalog", "search", "computation", "properties"):
            self.input["provenance"] = {"scope": scope}
            self.assertFalse(self.check("e1", "e2", "e3").sufficient)
        self.assertTrue(self.check("e2", need="properties").sufficient)
        self.input["provenance"] = {"provisional": True}
        self.assertFalse(self.check("e2").sufficient)
        self.input.update(provenance={}, failed=True)
        self.assertFalse(self.check("e2").sufficient)

    def test_self_contained_runs_and_normalization_follow_the_output_contract(self):
        self.result.update(inputs=[], answer="10.0")
        self.assertFalse(self.check("e2", need="givens").sufficient)
        self.assertFalse(self.check("e2", answer_type="count").sufficient)
        self.assertTrue(self.check("e2", need="givens", answer_type="count").sufficient)
        self.result["answer"] = "6, 4"
        self.snapshot["candidate"] = "4, 6"
        self.assertTrue(self.check("e2", need="givens", sort_order="numeric").sufficient)

    def test_direct_program_requires_current_execution_and_observed_inputs(self):
        self.snapshot.update(evidence=[self.input], references=["e1"], code=self.result["code"],
                             facts=self.result["facts"])
        self.assertTrue(self.check("e1").sufficient)
        self.snapshot["references"] = ["e3"]
        self.assertFalse(self.check("e1").sufficient)
        self.snapshot["references"] = ["e1"]
        self.input.update(provenance={"scope": "receipt"}, files=["f1"])
        self.snapshot["available_files"] = ["f2"]
        self.assertFalse(self.check("e1").sufficient)
        self.snapshot["available_files"] = ["f1"]
        self.assertTrue(self.check("e1").sufficient)
        self.snapshot.pop("facts")
        self.assertFalse(self.check("e1").sufficient)

    def test_delegated_file_read_needs_the_host_supplied_attachment(self):
        self.snapshot.update(attachment={"id": "f1"})
        self.result.update(inputs=[], available_files=["unrelated"])
        self.assertFalse(self.check("e2").sufficient)
        self.result["available_files"] = ["f1"]
        self.assertTrue(self.check("e2").sufficient)

    def test_older_proof_cannot_mask_a_defective_current_program(self):
        self.snapshot.update(code=self.result["code"], facts={}, references=["e1"])
        self.assertFalse(self.check("e1", "e2").sufficient)
        self.snapshot.update(facts=self.result["facts"], references=[], evidence=[])
        self.assertTrue(self.check(need="givens").sufficient)
        self.assertFalse(self.check().sufficient)
        self.snapshot.update(attachment={"id": "f1"}, available_files=["f1"])
        self.assertTrue(self.check().sufficient)
