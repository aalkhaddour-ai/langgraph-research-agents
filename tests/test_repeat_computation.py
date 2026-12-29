"""A repeated delegated proof must not manufacture progress in persistent mode."""

import json
import unittest
from threading import Event

from gaia_agent import LLMAgent
from gaia_agent.benchmark.course import Task
from gaia_agent.budget import BudgetProfile, RunCancelled
from tests import test_director_workflows as workflow
from tests.test_code_agent import assessment, check, program


class RepeatComputation(unittest.TestCase):
    setUp = workflow.DirectorTests.setUp
    deliver = workflow.DirectorTests.deliver

    profile = BudgetProfile(max_calls=None, timeout=None, window_steps=10, reassess_at=6)
    task = Task("letters", "Which letter occurs twice in the word LILY?")
    next_check = "Check the letter frequencies."

    def run_delegation(self, *, change_code):
        cancellation = Event()
        self.workspace.run.return_value = json.dumps(dict(answer="L", facts={"letter": "L"}))

        def respond():
            schema, request = self.requests[-1]
            if schema == "Plan":
                return workflow.plan()
            if schema in {"Action", "EvidenceAction"}:
                if request.get("last_operation", {}).get("result") == "L":
                    return workflow.action("evaluate", text="L")
                # Bound even the broken graph, without giving it a finite run budget.
                if self.workspace.run.call_count > self.profile.blocker_threshold + 1:
                    cancellation.set()
                return workflow.action("compute", text=self.task.question,
                                       assignment=dict(scope="question", target=self.task.question))
            if schema == "Program":
                if change_code and self.workspace.run.call_count:
                    return program("return answer(next(c for c in 'LILY' if 'LILY'.count(c) == 2))")
                return program("return answer('LILY'[0])")
            if schema == "ExecutionAudit":
                return check()
            if schema == "Assessment":
                if change_code and self.workspace.run.call_count > 1:
                    return assessment(ids=["e2"])
                return dict(assessment("Position alone proves nothing."), objection="coverage",
                            next_check=self.next_check)
            if schema == "Selection":
                return dict(answer="L", basis="Unconfirmed guess")
            self.fail(f"Unexpected model request for {schema}")

        self.replies = [respond] * 40
        agent = LLMAgent(self.client, answer_mode="review", profile=self.profile, cancellation=cancellation)
        try:
            result = agent(self.task)
        except RunCancelled:
            self.fail("Identical rejected proofs kept cycling across persistent windows.")
        self.assertGreater(agent.last_run["windows"], 0)
        return result, agent.last_run

    def test_identical_rejected_program_gives_recovery_then_stops(self):
        result, run = self.run_delegation(change_code=False)
        self.assertFalse(result.metadata["verified"])
        self.assertEqual(len(run["attempts"]), 1)
        self.assertEqual(sum(name == "Assessment" for name, _ in self.requests), 1)
        recovery = [request for name, request in self.requests if name in {"Action", "EvidenceAction"}
                    and request["progress"]["blocked_repeats"]]
        self.assertTrue(recovery)
        self.assertIn(self.next_check, recovery[0]["next_step"])
        self.assertLessEqual(self.workspace.run.call_count, self.profile.blocker_threshold + 1)

    def test_new_calculation_supporting_same_answer_gets_independent_review(self):
        result, run = self.run_delegation(change_code=True)
        self.assertTrue(result.metadata["verified"])
        self.assertEqual(result.answer, "L")
        self.assertEqual(len(run["attempts"]), 2)
        self.assertEqual(self.workspace.run.call_count, 2)
        reviews = [request for name, request in self.requests if name == "Assessment"]
        self.assertEqual(len(reviews), 2)
        self.assertNotIn(self.next_check, str(reviews[1]))
