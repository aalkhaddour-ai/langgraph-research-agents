"""An audited intermediate result cannot suppress or replace a required full computation."""

import json
import unittest

from gaia_agent import LLMAgent
from gaia_agent.benchmark.course import Task
from tests import test_director_workflows as workflow
from tests.test_code_agent import check, program
from tests.test_director_workflows import action, plan


class RequiredScope(unittest.TestCase):
    setUp = workflow.DirectorTests.setUp
    deliver = workflow.DirectorTests.deliver

    def prepare(self):
        self.requests.clear()
        target = dict(id="net", target="Compute net revenue", depends_on=[], success_criteria="Exclude tax")
        subtask = dict(scope="subgoal", target=target["target"], subgoal_id=target["id"])
        self.workspace.run.side_effect = [
            json.dumps(dict(answer="30", facts={"net": 30})),
            json.dumps(dict(answer="33", facts={"gross": 33}))]
        self.replies = [
            plan(subgoals=[target]), action("compute", text=target["target"], assignment=subtask),
            program("return answer(5 * 6, facts={'net': 5 * 6})"), check()]
        return Task("invoice", "Use Python. Five packs cost six each, plus three in tax. What is the gross amount?")

    def test_scoped_audit_cannot_suppress_a_different_whole_task_assignment(self):
        for mode in ("direct", "final"):
            with self.subTest(mode=mode):
                task = self.prepare()
                self.replies.extend([action("evaluate", text="30"),
                                     program("return answer(5 * 6 + 3, facts={'gross': 5 * 6 + 3})"), check(),
                                     action("evaluate", text="33")])
                if mode == "final":
                    self.replies.append(dict(decision="keep", answer="33", basis="Complete invoice."))
                # Both modes protect a fallback slot. A successful Direct run leaves it unused.
                agent = LLMAgent(self.client, max_calls=9, answer_mode=mode)
                result = agent(task)
                self.assertEqual(result.answer, "33")
                self.assertEqual(self.requests[2][1]["assignment"]["scope"], "subgoal")
                self.assertEqual(self.requests[5][1]["assignment"]["scope"], "question")
                self.assertEqual(agent.last_run["calls"], 8 + int(mode == "final"))
                self.assertFalse(self.replies)

    def test_insufficient_calls_return_a_specific_gap_instead_of_a_subtotal(self):
        task = self.prepare()
        self.replies.append(action("evaluate", text="30"))
        agent = LLMAgent(self.client, max_calls=6, answer_mode="final")
        result = agent(task)
        self.assertEqual((result.answer, result.metadata["status"]), ("", "unresolved"))
        self.assertIn("whole-question", result.metadata["gaps"])
        self.assertFalse(self.replies)
        self.assertEqual(agent.last_run["calls"], 5)
