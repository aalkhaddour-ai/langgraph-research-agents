"""Citing an artifact's metadata cannot replace a value read from its contents."""

import unittest

from gaia_agent.agents.answer_selection import decision_input
from gaia_agent.benchmark.course import Task
from gaia_agent.memory import ArtifactReference, EvidenceStore, WorkingMemory
from tests import test_director_workflows as workflow
from tests.test_code_agent import assessment
from tests.test_director_workflows import AGENTS, action, plan, read


class ReadingScopeTests(unittest.TestCase):
    setUp = workflow.DirectorTests.setUp
    deliver = workflow.DirectorTests.deliver

    def select(self, cls, question, initial, replacement, reference, quote, *, mode="final", required=True):
        source = EvidenceStore()
        note = source.put("red.txt", "The current color is blue.")
        other = source.put("notes.txt", "The previous shade was purple.")
        self.replies = [plan(), action("inspect_file", source=note.id), read(note.id), read(other.id),
                        action("evaluate", text=initial)]
        if mode == "review":
            self.replies.append(assessment("Check the record again.", ids=["e2"]))
        self.replies.append(dict(decision="correct", answer=replacement, reference=reference, quote=quote,
                                 basis="Use the value in the referenced record."))
        agent = cls(self.client, max_calls=len(self.replies), answer_mode=mode)
        result = agent(Task("record", question), store=source,
                       attachments=[ArtifactReference(note.id, required=required), other])
        self.assertFalse(self.replies)
        context = agent.last_run["decision_context"]
        return result.answer, context

    def test_content_correction_requires_a_reading_of_the_requested_input(self):
        question = "Which color is specified in the text of the attached record?"
        for cls in AGENTS:
            for mode in ("final", "review"):
                for evidence, quote, initial, proposed in (
                        ("e1", "red.txt", "blue", "red"),
                        ("e2", "The current color is blue.", "red", "blue"),
                        ("e3", "The previous shade was purple.", "blue", "purple")):
                    with self.subTest(agent=cls.__name__, mode=mode, evidence=evidence):
                        answer, context = self.select(
                            cls, question, initial, proposed, evidence, quote, mode=mode)
                        self.assertEqual(answer, "blue")
                        self.assertEqual(context["correction_readings"], ["e2"])
                        self.assertEqual(context["correction"]["accepted"], evidence == "e2")

    def test_property_corrections_and_optional_inputs_remain_usable(self):
        for cls in AGENTS:
            with self.subTest(agent=cls.__name__):
                answer, context = self.select(cls, "What is the file name of the required record?",
                                              "blue.txt", "red.txt", "e1", "red.txt")
                self.assertEqual(answer, "red.txt")
                self.assertIn("e1", context["correction_readings"])
                answer, context = self.select(cls, "What was the previous shade?",
                                              "blue", "purple", "e3", "purple", required=False)
                self.assertEqual(answer, "purple")
                self.assertTrue(context["allow_best_effort"])
                self.assertNotIn("correction_readings", context)

    def test_optional_metadata_can_only_correct_a_requested_property(self):
        for cls in AGENTS:
            for question, original, proposed, expected in (
                    ("Which color was recorded?", "blue", "red", "blue"),
                    ('The sample label is "Title". Which color was recorded?', "blue", "red", "blue"),
                    ("What is the file name?", "wrong.txt", "red.txt", "red.txt")):
                with self.subTest(agent=cls.__name__, question=question):
                    answer, context = self.select(
                        cls, question, original, proposed, "e1", "red.txt", required=False)
                    self.assertEqual(answer, expected)
                    self.assertEqual(context["correction"]["accepted"], expected == proposed)
                    self.assertTrue(context["allow_best_effort"])
                    self.assertNotIn("correction_readings", context)

    def test_only_complete_active_readings_are_offered_for_a_source_correction(self):
        memory = WorkingMemory()
        state = dict(question="What is the travel date?", memory=memory, steps=1, attempts=[],
                     requirements=dict(evidence_need="content", required_sources=["file_schedule"]))
        for provenance in (dict(opaque=True), dict(provisional=True), dict(scope="computation"),
                           dict(scope="calculation"), dict(scope="search"), dict(scope="workspace_output")):
            memory.add("reader", "Friday", files=("file_schedule",), provenance=provenance)
        memory.add("read_file", "Friday", files=("file_schedule",))
        memory.add("read_file", "hex: 00ff", files=("file_schedule",))
        old = memory.add("reader", "Friday", files=("file_schedule",))
        revised = memory.add("reader", "Saturday", files=("file_schedule",), supersedes=old.id)
        context = decision_input(state, "Answer selection")
        self.assertEqual(context["correction_readings"], [revised.id])
