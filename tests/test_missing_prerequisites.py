"""A genuine reading can identify an unanswered question without authorizing a guess."""

import json
import unittest
from unittest.mock import Mock

from gaia_agent import LLMAgent
from gaia_agent.agents.director import Director
from gaia_agent.benchmark.course import Task
from gaia_agent.budget import BudgetProfile
from gaia_agent.memory import ArtifactReference, WorkingMemory
from tests import test_final_decision_flow as flow
from tests.test_code_agent import assessment
from tests.test_director_workflows import AGENTS, action, plan, read
from tests.workflow_requests import action_names


class MissingPrerequisiteTests(unittest.TestCase):
    setUp = flow.FinalDecisionFlow.setUp
    deliver = flow.FinalDecisionFlow.deliver

    def run_steps(self, agent_class, task, attachments, steps, **settings):
        self.requests = []
        self.responses = [flow.turn(step) for step in (plan(), *steps)]
        agent = agent_class(self.client, **settings)
        prediction = agent(task, store=self.store, attachments=attachments)
        self.assertFalse(self.responses)
        return prediction

    def test_explicit_missing_value_after_required_reading_does_not_trigger_a_guess(self):
        record = self.store.put("sample.txt", "The sensor failed before the temperature was recorded.")
        reason = "The required sample has no reading. Other sensors cannot establish its temperature."
        task = Task("temperature", "What temperature was recorded in the sample?")
        for cls in AGENTS:
            for mode in ("direct", "review", "final"):
                with self.subTest(agent=cls.__name__, mode=mode):
                    result = self.run_steps(cls, task, [ArtifactReference(record.id, required=True)],
                                            [read(record.id), action("blocked", text=reason)], answer_mode=mode)
                    self.assertNotIn("blocked", action_names(self.requests[1]))
                    self.assertIn("blocked", action_names(self.requests[2]))
                    self.assertIn("read_file", action_names(self.requests[2]))
                    self.assertEqual(len(self.requests), 3)
                    self.assertEqual((result.answer, result.metadata["status"]), ("", "unresolved"))
                    self.assertFalse(result.metadata["verified"])
                    self.assertIn(reason, result.metadata["gaps"])

    def test_non_answer_gets_recovery_guidance_and_another_read_can_resolve_the_gap(self):
        task = Task("port", "Which port did the cargo reach?")
        second = self.store.put("delivery.txt", "The shipment reached Rotterdam.")
        for cls in AGENTS:
            with self.subTest(agent=cls.__name__):
                propose = "finish" if cls is LLMAgent else "evaluate"
                result = self.run_steps(cls, task, [self.other, second], [
                    read(self.other.id), action(propose, text="Unknown"), read(second.id),
                    action(propose, text="Rotterdam")], answer_mode="direct")
                self.assertNotIn("blocked", action_names(self.requests[1]))
                self.assertIn("blocked", action_names(self.requests[3]))
                self.assertIn("blocked", json.loads(self.requests[3]["input"])["notice"])
                self.assertEqual(result.answer, "Rotterdam")

    def test_an_unread_mandatory_input_still_requires_inspection(self):
        task = Task("dock", "Which dock is named in the permit?")
        permit = self.store.put("permit.txt", "Dock 31")
        for cls in AGENTS:
            with self.subTest(agent=cls.__name__):
                result = self.run_steps(cls, task, [self.other, ArtifactReference(permit.id, required=True)],
                                        [read(self.other.id), read(permit.id), action("evaluate", text="31")],
                                        answer_mode="direct")
                self.assertFalse({"blocked", "evaluate", "finish"} & action_names(self.requests[2]))
                self.assertEqual(result.answer, "31")

    def test_repeated_non_answers_respect_recovery_window_without_guessing(self):
        profile = BudgetProfile(stall_threshold=1, blocker_threshold=2)
        task = Task("inventory", "What is the asset tag on this label?")
        for cls in AGENTS:
            with self.subTest(agent=cls.__name__):
                result = self.run_steps(cls, task, [self.other], [
                    read(self.other.id), action("evaluate", text="N/A"), action("evaluate", text="Unknown")],
                    profile=profile)
                self.assertEqual((result.answer, result.metadata["status"]), ("", "unresolved"))
                self.assertIn("value", result.metadata["gaps"])

    def test_no_final_guess_when_only_the_reserved_call_remains_after_a_non_answer(self):
        task = Task("spares", "What size is printed on the old label?")
        for cls in AGENTS:
            with self.subTest(agent=cls.__name__):
                result = self.run_steps(cls, task, [self.other], [
                    read(self.other.id), action("evaluate", text="Not specified")], max_calls=4)
                self.assertEqual((result.answer, result.metadata["status"]), ("", "unresolved"))
                self.assertEqual(len(self.requests), 3)

    def test_rejected_candidate_cannot_be_revived_as_a_guess_after_a_documented_blocker(self):
        task = Task("stage", "Which stage hosts the encore?")
        record = self.store.put("setlist.txt", "The encore location is omitted from this edition.")
        reason = "The only supplied edition omits the location."
        for cls in AGENTS:
            with self.subTest(agent=cls.__name__):
                result = self.run_steps(cls, task, [record], [
                    action("evaluate", text="West"), assessment("Need a location."),
                    read(record.id), action("blocked", text=reason)], answer_mode="review")
                self.assertEqual((result.answer, result.metadata["status"]), ("", "unresolved"))
                self.assertIn(reason, result.metadata["gaps"])

    def test_explicit_blocker_after_required_partial_read_cannot_revive_a_rejected_guess(self):
        task = Task("gate", "Which gate is listed in the attached report?")
        report = self.store.put("shift.txt", "Gate has not been specified. " * 200)
        candidate = action("evaluate", text="South")
        blocker = "This excerpt omits the gate and the remaining portion is unavailable."
        for cls in AGENTS:
            with self.subTest(agent=cls.__name__):
                result = self.run_steps(cls, task, [ArtifactReference(report.id, required=True)], [
                    read(report.id), candidate, assessment("There is no gate name in the excerpt.", ids=["e1"]),
                    candidate, action("blocked", text=blocker)], answer_mode="review")
                self.assertEqual((result.answer, result.metadata["status"]), ("", "unresolved"))
                self.assertIn(blocker, result.metadata["gaps"])
                self.assertEqual(len(self.requests), 6)

    def test_delegate_block_does_not_close_the_parent_question(self):
        task = Task("freight", "On what day was the package delivered?")
        receipt = self.store.put("receipt.txt", "The package arrived on Friday.")
        result = self.run_steps(LLMAgent, task, [self.other, receipt], [
            action("investigate", text="Check the old label for the date.", sources=[]),
            read(self.other.id), action("blocked", text="The label gives only a color."),
            read(receipt.id), action("evaluate", text="Friday")], answer_mode="direct")
        self.assertIn("read_file", action_names(self.requests[4]))
        self.assertEqual(result.answer, "Friday")

    def test_strict_verification_cannot_submit_an_explicit_blocker(self):
        task = Task("seal", "Which inspector signed the label?")
        for cls in AGENTS:
            with self.subTest(agent=cls.__name__):
                with self.assertRaisesRegex(ValueError, "No verified candidate"):
                    self.run_steps(cls, task, [self.other], [
                        read(self.other.id), action("blocked", text="The label is unsigned.")],
                        answer_mode="review", force_best_answer=False)
                self.assertEqual(len(self.requests), 3)

    def test_only_active_findings_can_report_missing_input(self):
        director = Director(Mock(), Mock())
        memory = WorkingMemory()
        state = dict(memory=memory, attempts=[], requirements={"evidence_need": "content"})
        for provenance in (dict(scope="properties"), dict(scope="calculation"), dict(scope="computation"),
                           dict(scope="search"), dict(scope="workspace_output"), dict(provisional=True)):
            memory.add("operation", "Some progress", files=("f1",), provenance=provenance)
        memory.add("read_file", "Partial contents", files=("f1",))
        memory.add("read_document", "Reader failed", failed=True)
        memory.add("acquire_resource", "Downloaded", files=("f1",))
        self.assertFalse(director._allow_blocked(state))
        gap = memory.add_observation("reader", "The entry is blank.", files=("f1",), kind="gap")
        self.assertTrue(director._allow_blocked(state))
        memory.reject_observation(gap.id, "The file index was invalid.")
        self.assertFalse(director._allow_blocked(state))
