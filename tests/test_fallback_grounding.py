"""The final selection applies the same citation rules after failed review and on a first proposal."""

import unittest
from unittest.mock import Mock

from gaia_agent.agents.answer_selection import NoConcreteAnswer, Selection, decide, decision_input
from gaia_agent.memory.working_memory import WorkingMemory


class FallbackGrounding(unittest.TestCase):
    def setUp(self):
        self.model = Mock()
        memory = WorkingMemory()
        memory.add("read_file", "The dye is amber.", files=["file_palette"],
                   provenance=dict(scope="content", whole_file=True))
        self.state = dict(question="Read the palette. Choose amber or cyan.", steps=2,
                          requirements={"required_sources": ["file_palette"]}, memory=memory,
                          attempts=[dict(candidate="amber", assessment={"sufficient": False})])

    def test_substitution_cannot_cite_the_alternatives_in_the_task(self):
        for decision in ("keep", "correct"):
            for extra in ({}, {"proposal": "amber"}):
                with self.subTest(decision=decision, proposal=bool(extra)):
                    self.model.structured.return_value = Selection(decision=decision, reference="question",
                        quote="amber or cyan", answer="cyan", basis="Take the second choice.")
                    context = decision_input(self.state, "No approval", **extra)
                    self.assertEqual(decide(self.model, context, fallback="amber"), "amber")
                    self.assertFalse(context["correction"]["accepted"])
                    self.assertNotIn("selection_basis", context)

    def test_correct_fallback_can_use_the_required_reading(self):
        self.state["attempts"][0]["candidate"] = "cyan"
        context = decision_input(self.state, "No approval")
        self.model.structured.return_value = Selection(decision="correct", reference="e1", quote="The dye is amber.",
                                                       answer="amber", basis="Recorded dye color.")
        self.assertEqual(decide(self.model, context, fallback="cyan"), "amber")
        self.assertTrue(context["correction"]["accepted"])

    def test_no_proposal_does_not_make_an_ungrounded_substitution_valid(self):
        self.state["attempts"].clear()
        for decision in ("correct", "keep"):
            with self.subTest(decision=decision):
                context = decision_input(self.state, "Limit")
                self.model.structured.return_value = Selection(decision=decision, reference="question",
                    quote="amber or cyan", answer="cyan", basis="It is a possible choice.")
                with self.assertRaises(NoConcreteAnswer):
                    decide(self.model, context)
                self.assertFalse(context["correction"]["accepted"])

    def test_keep_may_choose_an_existing_candidate_and_open_tasks_can_still_use_best_effort(self):
        self.state.update(question="Name the harbour.", requirements={},
                          attempts=[dict(candidate="North", assessment=None, step=1),
                                    dict(candidate="West", assessment=None, step=2)])
        for candidates in (self.state["attempts"], []):
            context = decision_input(dict(self.state, attempts=candidates), "Timeout")
            self.model.structured.return_value = Selection(decision="keep", answer="North", basis="Strongest available.")
            self.assertEqual(decide(self.model, context, fallback="West" if candidates else ""), "North")
            self.assertNotIn("correction", context)
