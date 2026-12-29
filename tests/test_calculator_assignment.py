"""Final corrections retain the scope the director gave each calculator call."""

import unittest

from gaia_agent import LLMAgent
from gaia_agent.benchmark.course import Task
from tests import test_director_workflows as workflow
from tests.test_director_workflows import AGENTS, action, plan


TASK = Task("capacity", "Four vans have seven seats each. Another van has nine seats. How many seats in total?")
FLEET = dict(id="fleet", target="Count the seats in the first four vans.", depends_on=[],
             success_criteria="Report the capacity of the first fleet.")
TOTAL = dict(id="total", target="Combine both capacities.", depends_on=["fleet"],
             success_criteria="Include the additional van.")


class CalculatorAssignment(unittest.TestCase):
    setUp = workflow.DirectorTests.setUp
    deliver = workflow.DirectorTests.deliver

    def select(self, cls, steps, proposal, replacement, expected_scope):
        self.replies = [
            plan(output_contract=dict(kind="integer"), subgoals=[FLEET, TOTAL]),
            *steps, action("evaluate", text=proposal),
            dict(decision="correct", answer=replacement, reference="e1", quote=replacement,
                 basis="Use the reported calculation."),
        ]
        agent = cls(self.client, answer_mode="final")
        prediction = agent(TASK)
        self.assertFalse(self.replies)
        context = agent.last_run["decision_context"]
        accepted = expected_scope == "question"
        self.assertEqual(context["correction"]["accepted"], accepted)
        self.assertEqual(prediction.answer, replacement if accepted else proposal)
        provenance = context["evidence"][0]["provenance"]
        self.assertEqual(provenance.get("assignment_scope"), expected_scope)
        self.assertNotIn(TASK.question, str(provenance))

    def test_only_effective_question_assignments_can_correct_the_total(self):
        for cls in AGENTS:
            with self.subTest(agent=cls.__name__, scope="unspecified"):
                self.select(cls, [action("calculate", text="4*7")], "37", "28", "research")
            for scope in ("research", "subgoal", "question"):
                with self.subTest(agent=cls.__name__, scope=scope, target="subtotal"):
                    assignment = dict(scope=scope, target=FLEET["target"])
                    if scope == "subgoal":
                        assignment["subgoal_id"] = FLEET["id"]
                    # A question assignment with a different target is downgraded to research.
                    expected = "subgoal" if scope == "subgoal" else "research"
                    self.select(cls, [action("calculate", text="4*7", assignment=assignment)], "37", "28", expected)
            with self.subTest(agent=cls.__name__, target="whole"):
                # The expression combines both stages, so the open dependency
                # leaves the proposal to the director and the correction to Final.
                assignment = dict(scope="question", target=TASK.question)
                self.select(cls, [action("calculate", text="4*7+9", assignment=assignment)], "36", "37", "question")

    def test_delegated_lookup_cannot_promote_its_own_scope(self):
        assignment = dict(scope="question", target=TASK.question)
        for outer in (assignment, dict(scope="subgoal", target=FLEET["target"], subgoal_id=FLEET["id"])):
            with self.subTest(outer=outer):
                self.select(LLMAgent, [
                    action("investigate", text=outer["target"], assignment=outer),
                    action("calculate", text="4*7", assignment=assignment),
                    action("completed", text="The first fleet has 28 seats."),
                ], "37", "28", "subgoal" if outer["scope"] == "subgoal" else "research")
