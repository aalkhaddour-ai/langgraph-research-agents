"""A program audit permits a fallback but cannot supply independent answer verification."""

import json
import unittest

from gaia_agent import LLMAgent
from gaia_agent.benchmark.course import Task
from tests import test_director_workflows as workflow
from tests.test_code_agent import assessment, check
from tests.test_output_paths import propose
from tests.test_planning_revisions import task_plan


class AuditedFallback(unittest.TestCase):
    deliver = workflow.DirectorTests.deliver

    def setUp(self):
        workflow.DirectorTests.setUp(self)
        self.task = Task("area", "Use Python to calculate the area of a 2 by 3 rectangle.")
        self.workspace.run.return_value = json.dumps(dict(answer="6", facts=dict(sides=[2, 3])))

    def prepare(self, agent):
        """Stop after the program passes audit but the answer reviewer remains uncertain."""
        self.requests.clear()
        self.replies = [dict(outcome=dict(kind="plan_ready", plan=task_plan("Calculate area").model_dump()))]
        if agent is LLMAgent:
            # The proposed value cannot skip the mandatory computation.
            self.replies.append(propose(agent, "99"))
        program = dict(objective="Compute area", packages=[],
                       code="def solve(inputs): return answer(2 * 3, facts={'sides': [2, 3]})")
        review = assessment("Confirm the dimensions.", ids=["e1"] if agent is LLMAgent else [])
        review.update(grade="proven", operands_verified=True, calculation_verified=True)
        self.replies.extend([program, check(), propose(agent, "6"), review])

    def test_reserved_selection_cannot_displace_the_audited_candidate(self):
        for agent in workflow.AGENTS:
            for selection in ("6", "2"):
                with self.subTest(agent=agent.__name__, selection=selection):
                    self.prepare(agent)
                    self.replies.append(dict(answer=selection, basis=f"Select {selection} as the area."))
                    limit = len(self.replies)
                    solver = agent(self.client, answer_mode="review", max_calls=limit)
                    result = solver(self.task)
                    self.assertFalse(self.replies)
                    self.assertEqual(result.answer, "6")
                    self.assertEqual(result.metadata["status"], "best_effort")
                    self.assertFalse(result.metadata["verified"])
                    self.assertEqual(solver.last_run["calls"], limit)
                    self.assertEqual(solver.last_run["calls_by_role"]["final_decision"], 1)
                    self.assertEqual([a["candidate"] for a in solver.last_run["attempts"]], ["6"])
                    if selection != "6":
                        self.assertNotIn("Select 2", result.metadata.get("selection_basis", ""))

    def test_mandatory_verification_blocks_fallback_even_after_program_audit(self):
        for agent in workflow.AGENTS:
            with self.subTest(agent=agent.__name__):
                self.prepare(agent)
                solver = agent(self.client, max_calls=len(self.replies), force_best_answer=False)
                with self.assertRaisesRegex(ValueError, "No verified candidate"):
                    solver(self.task)
                self.assertFalse(self.replies)
                self.assertNotIn("Selection", [name for name, _ in self.requests])
