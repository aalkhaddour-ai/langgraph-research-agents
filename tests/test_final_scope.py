"""A final correction needs support for the whole answer, even without review."""

import json
import unittest
from unittest.mock import Mock

from gaia_agent.agents.answer_selection import Selection, decide
from gaia_agent.benchmark.course import Task
from tests import test_director_workflows as workflow
from tests.test_code_agent import check, program
from tests.test_director_workflows import AGENTS, action, plan


class FinalScope(unittest.TestCase):
    setUp = workflow.DirectorTests.setUp
    deliver = workflow.DirectorTests.deliver

    def test_scoped_calculation_cannot_displace_the_assembled_answer(self):
        task = Task("stock", "Four rows of three crates plus two loose items. How many in all?")
        target = dict(id="subtotal", target="Count the crates", depends_on=[], success_criteria="Supply the count")
        method = dict(inputs="crates", algorithm="Multiply rows by columns", validation="Count again",
                      capabilities=[], solver_command=None)
        for cls in AGENTS:
            for scope in ("subgoal", "research"):
                with self.subTest(agent=cls.__name__, scope=scope):
                    assignment = dict(scope=scope, target=target["target"],
                                      subgoal_id=target["id"] if scope == "subgoal" else None)
                    self.workspace.run.return_value = json.dumps(dict(answer="12", facts={"crates": 12}))
                    self.replies = [
                        plan(subgoals=[target]), action("compute", text=target["target"],
                                                      method=method, assignment=assignment),
                        program("return answer(4 * 3)"), check(), action("evaluate", text="14"),
                        Selection(answer="12", reference="e1", quote="12",
                                  basis="The computation reports twelve.").model_dump(),
                    ]
                    agent = cls(self.client, answer_mode="final")
                    result = agent(task)
                    self.assertFalse(self.replies)
                    self.assertEqual(self.requests[-1][1]["evidence"][0]["text"], "12")
                    self.assertEqual(result.answer, "14")
                    self.assertFalse(result.metadata["verified"])
                    self.assertNotIn("selection_basis", result.metadata)
                    self.assertEqual(agent.last_run["calls_by_role"]["final_decision"], 1)
                    self.assertFalse(agent.last_run["decision_context"]["correction"]["accepted"])

    def test_guard_follows_the_cited_assignment_and_keeps_real_corrections(self):
        question = "What was the final temperature?"
        assigned = dict(scope="question", target=question)
        subtotal = dict(scope="subgoal", subgoal_id="earlier", target="Read the first temperature")
        models = Mock()
        models.structured.return_value = Selection(answer="17", reference="e2", quote="17", basis="Use this value.")
        for provenance, expected in (
            (dict(scope="computation", computation=dict(assignment=subtotal)), "19"),
            (dict(scope="computation", assignment=assigned, computation=dict(assignment=subtotal)), "19"),
            (dict(scope="computation", assignment=dict(scope="question", target="A different task")), "19"),
            (dict(scope="prerequisite"), "19"),
            (dict(scope="computation", computation=dict(assignment=assigned)), "17"),
            (dict(scope="content"), "17"),
        ):
            with self.subTest(provenance=provenance):
                row = dict(id="e2", text="17", provenance=provenance)
                context = dict(question=question, proposal="19", evidence=[row])
                self.assertEqual(decide(models, context), expected)
                self.assertEqual(context["correction"]["accepted"], expected == "17")

    def test_invalid_format_does_not_authorize_an_intermediate_calculation(self):
        context = dict(question="How many minutes elapsed in total?", proposal="46 minutes",
                       plans=[dict(output_contract=dict(kind="count"))],
                       evidence=[dict(id="e1", text="23", subgoal_id="first",
                                      provenance=dict(scope="calculation", expression="10 + 13"))])
        models = Mock()
        models.structured.return_value = Selection(answer="23", reference="e1", quote="23",
                                                    basis="This is the first leg.")
        with self.assertRaisesRegex(ValueError, "No concrete answer"):
            decide(models, context)
        self.assertFalse(context["correction"]["accepted"])
