"""Use synthetic lists to check formatting, review and budget-limited decisions."""

import unittest
from unittest.mock import Mock

from gaia_agent.memory.working_memory import WorkingMemory
from gaia_agent.agents.llm.controller import LLMAgentController
from gaia_agent.agents.llm.state import Action
from gaia_agent.agents.answer_selection import Selection
from gaia_agent.agents.contracts import Assessment
from gaia_agent.agents.formatting import format_candidate, sort_list
from gaia_agent.tools.toolbox import Toolbox


QUESTION = "Please alphabetize the items. Place each item in a comma separated list."


class OrderingTests(unittest.TestCase):
    def setUp(self):
        self.models = Mock(max_calls=5, calls=4)
        memory = WorkingMemory()
        self.controller = LLMAgentController(self.models, Toolbox(memory.store, self.models, allow_code=False),
                                             answer_mode="review")
        self.state = dict(question=QUESTION, plan={"sort_order": "alphabetical"}, steps=1,
                          attempts=[], memory=memory, attachment=None)

    def test_sort_is_stable_and_preserves_every_item(self):
        original = "green tea,Fennel, dried figs, fennel, Fennel"
        ordered = sort_list(original, "alphabetical")
        self.assertEqual(ordered, "dried figs, Fennel, fennel, Fennel, green tea")
        self.assertEqual(sort_list(ordered, "alphabetical"), ordered)
        self.assertEqual(sort_list("10, 02, -1.5, 2", "numeric"), "-1.5, 02, 2, 10")

    def test_incidental_keywords_do_not_select_a_sort(self):
        question = "The alphabetical index is incorrect. Give a comma-separated list in birth order."
        self.assertEqual(format_candidate("Zulu, Alpha", question), "Zulu, Alpha")

    def test_repair_precedes_review_and_also_applies_to_forced_choice(self):
        original = "yellow, Blue"
        candidate = self.controller._candidate(self.state, original)
        self.assertEqual(candidate, "Blue, yellow")
        self.models.structured.assert_not_called()
        self.models.structured.return_value = Selection(answer=original)
        self.assertEqual(self.controller._decide(self.state)["answer"], candidate)

    def test_local_checks_override_an_incorrect_approval(self):
        for text in ("yellow, blue", "blue,, yellow", "blue; yellow"):
            with self.subTest(text=text):
                self.models.structured.return_value = Assessment(
                    sufficient=True, supporting_evidence=[], support="OK", gaps="",
                    confidence="high", concerns=[], contradictions="")
                decision = Action(action="finish", text=text, offset=0, source="", video=None)
                result = self.controller.answer_evaluator(dict(self.state, decision=decision))
                assessment = result["attempts"][0]["assessment"]
                self.assertFalse(assessment["sufficient"])
                self.assertTrue(assessment["gaps"])

    def test_ambiguous_values_remain_available_for_review(self):
        for text in ('"Yellow, bright", blue', "z, [a, b]", "a,, b"):
            self.assertEqual(format_candidate(text, QUESTION, sort_order="alphabetical"), text)

    def test_director_decides_membership_and_reviewer_sees_exact_candidate(self):
        """A comma-separated input does not replace the director and review."""
        question = "Which words have four letters?\nred, table, blue, gold\n" + QUESTION
        state = dict(self.state, question=question, steps=0, plan_checkpoint=(0, 0),
                     plan=dict(approach="reason", sort_order="alphabetical", understanding={"missing": []}))
        self.models.structured.side_effect = [
            Action(action="finish", text="gold, blue", source="", offset=0, video=None),
            Assessment(sufficient=True, supporting_evidence=[], support="Both have four letters.",
                       gaps="", confidence="high", concerns=[], contradictions=""),
        ]
        decision = self.controller.next_step(state)
        self.assertEqual(decision["route"], "answer_evaluator")
        self.assertEqual(decision["decision"].text, "blue, gold")
        result = self.controller.answer_evaluator({**state, **decision})
        self.assertTrue(result["attempts"][0]["assessment"]["sufficient"])
        snapshot, = self.controller.snapshots
        self.assertEqual(snapshot["candidate"], "blue, gold")
        self.assertEqual(snapshot["question"], question)
        self.assertEqual(snapshot["evidence"], [])
        self.assertEqual(snapshot["shown"], [])
        self.assertEqual([call.args[0] for call in self.models.structured.call_args_list],
                         ["director", "answer_evaluator"])
